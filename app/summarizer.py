import logging

from langchain_openai import ChatOpenAI

from app.config import settings
from app.exceptions import DocumentNotFoundError, LLMError
from app.vectorstore import vectorstore

logger = logging.getLogger(__name__)

llm = ChatOpenAI(model=settings.llm_model, temperature=0.2, max_retries=3, timeout=120)
BATCH_CHARS = 8000


def summarize_document(doc_id: str) -> str:
    data = vectorstore.get(where={"doc_id": doc_id})
    items = sorted(
        zip(data["documents"], data["metadatas"]),
        key=lambda x: (x[1]["page"], x[1]["type"], x[1].get("chunk_index", 0)),
    )
    if not items:
        raise DocumentNotFoundError(f"No document with id {doc_id}")

    # build batches
    batches, current = [], ""
    for text, meta in items:
        piece = f"[p.{meta['page']} {meta['type']}] {text}\n"
        if current and len(current) + len(piece) > BATCH_CHARS:
            batches.append(current)
            current = ""
        current += piece
    batches.append(current)

    try:
        partials = [
            llm.invoke("Summarize the key points of this part of a document, "
                       f"including any charts/tables:\n\n{b}").content
            for b in batches
        ]
        logger.info("summary_map_done doc_id=%s batches=%d", doc_id, len(batches))
        return llm.invoke(
            "Combine these partial summaries into one coherent summary with an "
            "overview, key points as bullets, and any important figures:\n\n"
            + "\n\n".join(partials)
        ).content
    except Exception as exc:
        logger.exception("summary_failed doc_id=%s", doc_id)
        raise LLMError("Summarization failed. Please retry.") from exc