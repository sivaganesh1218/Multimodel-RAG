
import logging
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.config import settings
from app.exceptions import DocumentNotFoundError, LLMError
from app.vectorstore import document_exists, search

logger = logging.getLogger(__name__)

llm = ChatOllama(
    model=settings.ollama_model,
    base_url=settings.ollama_base_url,
    temperature=0,
    num_ctx=4096,
    num_predict=256
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a document question-answering assistant.

Follow these rules:

1. Answer using only the provided document context.
2. Do not use external knowledge or invent information.
3. Cite the supporting page number for every factual answer.
4. Use the citation format (p.3) or (p.5).
5. Preserve exact names, numbers, dates and table values.
6. Keep the answer clear, concise and relevant.
7. If the context is insufficient, say:
   "I could not find the answer in the provided document."
8. Image captions may contain errors. Do not invent
   additional visual details.

Example:

Context:
[p.2 | table]
Monday: Read a chapter.

Question:
What is Monday's activity?

Answer:
Monday's activity is to read a chapter (p.2).
"""
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    ),
])

def answer_question(question: str, doc_id: str | None = None,
                    k: int | None = None, doc_type: str | None = None) -> dict:
    start = time.perf_counter()
    timings: dict = {}
    k = min(k or settings.default_top_k, settings.max_top_k)

    if doc_id and not document_exists(doc_id):
        raise DocumentNotFoundError(f"No document with id {doc_id}")

    results = search(
        question,
        k=k,
        doc_id=doc_id,
        doc_type=doc_type,
        timings=timings
    )

    if not results:
        timings["llm_ms"] = 0.0
        
        timings["total_ms"] = round(
            (time.perf_counter() - start) * 1000, 1
        )
        return {
            "answer": (
                "I could not find sufficiently relevant "
                "information in the indexed documents "
                "to answer your question."
            ),
            "sources": [],
            "timings_ms": timings
        }

    context = "\n\n".join(
        f"[p.{d.metadata['page']} | {d.metadata['type']}]\n{d.page_content}"
        for d, _ in results
    )

    t0 = time.perf_counter()

    try:
        response = (prompt | llm).invoke({
            "context": context,
            "question": question
        })

    except Exception as exc:
        logger.exception("llm_call_failed")
        raise LLMError(
            "The language model request failed. Please retry."
        ) from exc

    timings["llm_ms"] = round(
        (time.perf_counter() - t0) * 1000, 1
    )

    timings["total_ms"] = round(
        (time.perf_counter() - start) * 1000, 1
    )

    logger.info(
        "ask_done k=%d docs=%d timings=%s",
        k, len(results), timings
    )

    return {
        "answer": response.content,
        "sources": [
            {
                "chunk_id": d.metadata["chunk_id"],
                "filename": d.metadata.get("filename", ""),
                "page": d.metadata["page"],
                "type": d.metadata["type"],
                "similarity": score,
                "image_path": d.metadata.get("image_path"),
                "snippet": d.page_content[:200]
            }
            for d, score in results
        ],
        "timings_ms": timings,
    }
