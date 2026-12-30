import logging
import os
import time
import uuid

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.config import IMAGE_DIR, UPLOAD_DIR, settings
from app.exceptions import (
    AppError, DocumentNotFoundError, FileTooLargeError,
    IngestionError, InvalidFileError,
)
from app.logging_config import setup_logging
from app.metrics import metrics
from app.rag import answer_question
from app.schemas import (
    AskRequest, AskResponse, DeleteResponse, DocumentsResponse, HealthResponse,
    SearchRequest, SearchResponse, SummaryResponse, UpdateResponse, UploadResponse,
)
from app.summarizer import summarize_document
from app.vectorstore import (
    delete_document, document_exists, file_sha256, find_document_by_hash,
    ingest_pdf, list_documents, search,
)

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Multimodal RAG Document Assistant")

UNTRACKED_PATHS = {"/metrics", "/metrics/reset", "/health"}


# ---------- Middleware: end-to-end latency for every request ----------
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    if request.url.path in UNTRACKED_PATHS:
        return await call_next(request)

    start = time.perf_counter()
    status = 500                       # assumed unless a response comes back
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.0f}"
        return response
    finally:                           # runs on success AND on crashes
        latency_ms = (time.perf_counter() - start) * 1000
        route = request.scope.get("route")
        path = route.path if route else "unmatched"       # "/documents/{doc_id}"
        metrics.record_request(f"{request.method} {path}", latency_ms, status)
        logger.info("request method=%s path=%s status=%d latency_ms=%.0f",
                    request.method, request.url.path, status, latency_ms)


# ---------- Error handlers ----------
@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    logger.warning("app_error path=%s status=%s msg=%s",
                   request.url.path, exc.status_code, exc.message)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled_error path=%s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------- Helpers (unchanged from Stage 2) ----------
def _receive_pdf(file: UploadFile) -> tuple[str, str, int]:
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise InvalidFileError("Only PDF files are supported")

    tmp_path = f"{UPLOAD_DIR}/tmp_{uuid.uuid4().hex}.pdf"
    size = 0
    try:
        with open(tmp_path, "wb") as out:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise FileTooLargeError(
                        f"File exceeds the {settings.max_upload_mb} MB limit")
                out.write(chunk)
        with open(tmp_path, "rb") as f:
            if not f.read(5).startswith(b"%PDF"):
                raise InvalidFileError("File content is not a valid PDF")
    except AppError:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return tmp_path, filename, size


def _index_file(tmp_path: str, doc_id: str, filename: str, file_hash: str) -> dict:
    final_path = f"{UPLOAD_DIR}/{doc_id}.pdf"
    os.replace(tmp_path, final_path)
    start = time.perf_counter()
    try:
        stats = ingest_pdf(final_path, doc_id, filename, file_hash)
    except AppError:
        if os.path.exists(final_path):
            os.remove(final_path)
        raise
    except Exception as exc:
        logger.exception("ingest_failed doc_id=%s", doc_id)
        if os.path.exists(final_path):
            os.remove(final_path)
        raise IngestionError("Failed to process the PDF") from exc
    logger.info("ingest_complete doc_id=%s chunks=%s duration_s=%.1f",
                doc_id, stats["chunks"], time.perf_counter() - start)
    return stats


# ---------- Endpoints ----------
@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics():
    return metrics.snapshot()


@app.post("/metrics/reset")
def reset_metrics():
    metrics.reset()
    return {"status": "reset"}


@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...)):
    tmp_path, filename, size = _receive_pdf(file)
    file_hash = file_sha256(tmp_path)

    existing = find_document_by_hash(file_hash)
    if existing:
        os.remove(tmp_path)
        logger.info("duplicate_upload doc_id=%s filename=%s", existing, filename)
        return {"filename": filename, "doc_id": existing, "duplicate": True,
                "message": "This exact file is already indexed."}

    doc_id = uuid.uuid4().hex[:12]
    logger.info("upload_saved doc_id=%s filename=%s size_bytes=%d", doc_id, filename, size)
    stats = _index_file(tmp_path, doc_id, filename, file_hash)
    return {"filename": filename, "duplicate": False, **stats}


@app.put("/documents/{doc_id}", response_model=UpdateResponse)
def update_document(doc_id: str, file: UploadFile = File(...)):
    if not document_exists(doc_id):
        raise DocumentNotFoundError(f"No document with id {doc_id}")

    tmp_path, filename, _ = _receive_pdf(file)
    file_hash = file_sha256(tmp_path)

    other = find_document_by_hash(file_hash)
    if other == doc_id:
        os.remove(tmp_path)
        return {"doc_id": doc_id, "updated": False, "message": "File is unchanged."}
    if other:
        os.remove(tmp_path)
        raise InvalidFileError(f"This file is already indexed as document {other}")

    delete_document(doc_id)
    stats = _index_file(tmp_path, doc_id, filename, file_hash)
    return {"filename": filename, "updated": True, **stats}


@app.get("/documents", response_model=DocumentsResponse)
def documents():
    return {"documents": list_documents()}


@app.delete("/documents/{doc_id}", response_model=DeleteResponse)
def delete(doc_id: str):
    removed = delete_document(doc_id)
    return {"deleted": doc_id, "chunks_removed": removed}


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest):
    if req.doc_id and not document_exists(req.doc_id):
        raise DocumentNotFoundError(f"No document with id {req.doc_id}")
    timings: dict = {}
    results = search(req.query, req.top_k, req.doc_id, req.type, timings=timings)
    metrics.record_stages(timings)
    return {
        "results": [
            {"chunk_id": d.metadata["chunk_id"],
             "filename": d.metadata.get("filename", ""),
             "page": d.metadata["page"], "type": d.metadata["type"],
             "similarity": score, "text": d.page_content}
            for d, score in results],
        "timings_ms": timings,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    result = answer_question(req.question, req.doc_id, req.top_k, req.type)
    metrics.record_stages(result["timings_ms"])
    return result


@app.get("/summarize/{doc_id}", response_model=SummaryResponse)
def summarize(doc_id: str):
    return {"doc_id": doc_id, "summary": summarize_document(doc_id)}


@app.get("/image")
def get_image(path: str):
    full = os.path.abspath(path)
    if not full.startswith(os.path.abspath(IMAGE_DIR)) or not os.path.exists(full):
        raise DocumentNotFoundError("Image not found")
    return FileResponse(full)