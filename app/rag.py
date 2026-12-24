import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import settings
from app.exceptions import DocumentNotFoundError, LLMError
from app.vectorstore import document_exists, search

logger = logging.getLogger(__name__)

llm = ChatOpenAI(model=settings.llm_model, temperature=0, max_retries=3, timeout=60)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a document assistant. Answer ONLY from the context below. "
     "Context items are labeled with page number and type (text/table/image). "
     "Cite pages like (p.3). If the answer is not in the context, say you "
     "could not find it in the document."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def answer_question(question: str, doc_id: str | None = None,
                    k: int | None = None, doc_type: str | None = None) -> dict:
    k = min(k or settings.default_top_k, settings.max_top_k)

    if doc_id and not document_exists(doc_id):
        raise DocumentNotFoundError(f"No document with id {doc_id}")

    results = search(question, k=k, doc_id=doc_id, doc_type=doc_type)
    if not results:
        return {"answer": "No matching content has been indexed yet.", "sources": []}

    context = "\n\n".join(
        f"[p.{d.metadata['page']} | {d.metadata['type']}]\n{d.page_content}"
        for d, _ in results
    )

    try:
        response = (prompt | llm).invoke({"context": context, "question": question})
    except Exception as exc:
        logger.exception("llm_call_failed")
        raise LLMError("The language model request failed. Please retry.") from exc

    return {
        "answer": response.content,
        "sources": [
            {"chunk_id": d.metadata["chunk_id"],
             "filename": d.metadata.get("filename", ""),
             "page": d.metadata["page"],
             "type": d.metadata["type"],
             "similarity": score,
             "image_path": d.metadata.get("image_path"),
             "snippet": d.page_content[:200]}
            for d, score in results
        ],
    }