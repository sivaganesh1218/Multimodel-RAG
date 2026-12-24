import logging
import os
import time
import uuid

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app.config import IMAGE_DIR, UPLOAD_DIR, settings
from app.exceptions import (
    AppError, DocumentNotFoundError, FileTooLargeError,
    IngestionError, InvalidFileError,
)
from app.logging_config import setup_logging
from app.rag import answer_question
from app.summarizer import summarize_document
from app.vectorstore import delete_document, ingest_pdf

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Multimodal RAG Document Assistant")


# ---------- Error handlers ----------
@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    logger.warning("app_error path=%s status=%s msg=%s",
                   request.url.path, exc.status_code, exc.message)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled_error path=%s", request.url.path)  # logs full traceback
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------- Models ----------
class AskRequest(BaseModel):
    question: str
    doc_id: str | None = None
    top_k: int = 5


# ---------- Helpers ----------
def _save_upload(file: UploadFile, path: str) -> int:
    """Stream the upload to disk in 1 MB pieces, enforcing the size limit."""
    size = 0
    with open(path, "wb") as out:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > settings.max_upload_bytes:
                raise FileTooLargeError(
                    f"File exceeds the {settings.max_upload_mb} MB limit")
            out.write(chunk)
    return size


def _looks_like_pdf(path: str) -> bool:
    with open(path, "rb") as f:
        return f.read(5).startswith(b"%PDF")


# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise InvalidFileError("Only PDF files are supported")

    doc_id = uuid.uuid4().hex[:12]
    path = f"{UPLOAD_DIR}/{doc_id}.pdf"

    try:
        size = _save_upload(file, path)
        if not _looks_like_pdf(path):
            raise InvalidFileError("File content is not a valid PDF")
    except AppError:
        if os.path.exists(path):
            os.remove(path)          # don't leave rejected files on disk
        raise

    logger.info("upload_saved doc_id=%s filename=%s size_bytes=%d",
                doc_id, file.filename, size)

    start = time.perf_counter()
    try:
        stats = ingest_pdf(path, doc_id)
    except Exception as exc:
        logger.exception("ingest_failed doc_id=%s", doc_id)
        raise IngestionError("Failed to process the PDF") from exc

    logger.info("ingest_complete doc_id=%s chunks=%s duration_s=%.1f",
                doc_id, stats["chunks"], time.perf_counter() - start)
    return {"filename": file.filename, **stats}


@app.post("/ask")
def ask(req: AskRequest):
    return answer_question(req.question, req.doc_id, req.top_k)


@app.get("/summarize/{doc_id}")
def summarize(doc_id: str):
    summary = summarize_document(doc_id)
    if summary == "Document not found.":     # temporary; replaced in Stage 2
        raise DocumentNotFoundError(f"No document with id {doc_id}")
    return {"doc_id": doc_id, "summary": summary}


@app.get("/image")
def get_image(path: str):
    full = os.path.abspath(path)
    if not full.startswith(os.path.abspath(IMAGE_DIR)) or not os.path.exists(full):
        raise DocumentNotFoundError("Image not found")
    return FileResponse(full)


@app.delete("/documents/{doc_id}")
def delete(doc_id: str):
    delete_document(doc_id)
    logger.info("document_deleted doc_id=%s", doc_id)
    return {"deleted": doc_id}