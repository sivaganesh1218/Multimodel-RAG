import hashlib
import logging
import time
from collections import Counter
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.exceptions import DocumentNotFoundError
from app.ingestion import extract_elements
from app.vision import caption_image

logger = logging.getLogger(__name__)

embeddings = HuggingFaceEmbeddings(model_name=settings.embed_model)

vectorstore = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory=settings.chroma_dir,
    collection_metadata={"hnsw:space": "cosine"},   # distance = 1 - cosine similarity
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
)

BATCH_SIZE = 100   # chunks written to Chroma per call


# ------------------------------------------------------------------ helpers
def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def build_filter(doc_id: str | None = None, doc_type: str | None = None) -> dict | None:
    """Translate optional filters into Chroma's `where` syntax."""
    conditions = []
    if doc_id:
        conditions.append({"doc_id": doc_id})
    if doc_type:
        conditions.append({"type": doc_type})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def document_exists(doc_id: str) -> bool:
    res = vectorstore.get(where={"doc_id": doc_id}, limit=1, include=[])
    return bool(res["ids"])


def find_document_by_hash(file_hash: str) -> str | None:
    res = vectorstore.get(where={"file_hash": file_hash}, limit=1, include=["metadatas"])
    return res["metadatas"][0]["doc_id"] if res["ids"] else None


# ------------------------------------------------------------------ ingest
def ingest_pdf(pdf_path: str, doc_id: str, filename: str = "", file_hash: str = "") -> dict:
    elements = extract_elements(pdf_path, doc_id, filename)

    chunks: list[Document] = []
    ids: list[str] = []
    counters: Counter = Counter()          # numbering per (page, type)

    for el in elements:
        kind = el.metadata["type"]

        if kind == "text":
            pieces = splitter.split_documents([el])
        elif kind == "table":
            pieces = [el]
        else:  # image
            caption = caption_image(el.metadata["image_path"])
            if not caption:
                logger.warning("image_skipped doc_id=%s page=%s",
                               doc_id, el.metadata["page"])
                continue
            el.page_content = caption
            pieces = [el]

        for piece in pieces:
            page = piece.metadata["page"]
            idx = counters[(page, kind)]
            counters[(page, kind)] += 1
            chunk_id = f"{doc_id}-p{page}-{kind}-{idx}"
            piece.metadata.update({
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "file_hash": file_hash,
            })
            chunks.append(piece)
            ids.append(chunk_id)

    try:
        for i in range(0, len(chunks), BATCH_SIZE):
            vectorstore.add_documents(chunks[i:i + BATCH_SIZE], ids=ids[i:i + BATCH_SIZE])
    except Exception:
        logger.exception("index_write_failed doc_id=%s; rolling back", doc_id)
        delete_document(doc_id, missing_ok=True)
        raise

    stats = {t: sum(c.metadata["type"] == t for c in chunks)
             for t in ("text", "table", "image")}
    logger.info("indexed doc_id=%s chunks=%d %s", doc_id, len(chunks), stats)
    return {"doc_id": doc_id, "chunks": len(chunks), **stats}


# ------------------------------------------------------------------ delete
def delete_document(doc_id: str, missing_ok: bool = False) -> int:
    """Remove chunks, extracted images and the stored PDF. Returns chunks deleted."""
    res = vectorstore.get(where={"doc_id": doc_id}, include=[])
    ids = res["ids"]
    if not ids and not missing_ok:
        raise DocumentNotFoundError(f"No document with id {doc_id}")
    if ids:
        vectorstore.delete(ids=ids)

    for img in Path(settings.image_dir).glob(f"{doc_id}_*"):
        img.unlink(missing_ok=True)
    Path(f"{settings.upload_dir}/{doc_id}.pdf").unlink(missing_ok=True)

    logger.info("deleted doc_id=%s chunks=%d", doc_id, len(ids))
    return len(ids)


# ------------------------------------------------------------------ query
def search(query: str, k: int, doc_id: str | None = None,
           doc_type: str | None = None,
           timings: dict | None = None) -> list[tuple[Document, float]]:
    """Top-k similarity search with minimum similarity filtering.

    Returns relevant (chunk, cosine similarity) pairs.
    """

    t0 = time.perf_counter()

    query_vector = embeddings.embed_query(query)

    t1 = time.perf_counter()

    results = vectorstore.similarity_search_by_vector_with_relevance_scores(
        query_vector,
        k=k,
        filter=build_filter(doc_id, doc_type)
    )

    t2 = time.perf_counter()

    if timings is not None:
        timings["embedding_ms"] = round((t1 - t0) * 1000, 1)
        timings["retrieval_ms"] = round((t2 - t1) * 1000, 1)

    # Convert cosine distance into cosine similarity
    scored_results = [
        (doc, 1 - distance)
        for doc, distance in results
    ]
    logger.info(
        "DEBUG raw_scores=%s",
        [round(score, 4) for _, score in results]
    )

    logger.info(
        "DEBUG similarity_scores=%s",
        [round(score, 4) for _, score in scored_results]
    )

    logger.info(
        "DEBUG configured_threshold=%s",
        settings.min_similarity
    )

    

    # Remove chunks below the similarity threshold
    filtered_results = [
        (doc, round(score, 4))
        for doc, score in scored_results
        if score >= settings.min_similarity
    ]

    logger.info(
        "retrieval_filter retrieved=%d retained=%d discarded=%d threshold=%.2f",
        len(scored_results),
        len(filtered_results),
        len(scored_results) - len(filtered_results),
        settings.min_similarity
    )

    return filtered_results

def list_documents() -> list[dict]:
    res = vectorstore.get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for m in res["metadatas"]:
        d = docs.setdefault(m["doc_id"], {
            "doc_id": m["doc_id"], "filename": m.get("filename", ""),
            "pages": 0, "chunks": 0})
        d["chunks"] += 1
        d["pages"] = max(d["pages"], m["page"])
    return list(docs.values())