import logging

import fitz  # PyMuPDF
from langchain_core.documents import Document

from app.config import settings
from app.exceptions import InvalidFileError

logger = logging.getLogger(__name__)

MIN_IMG_SIZE = 150  # skip icons, bullets


def extract_elements(pdf_path: str, doc_id: str, filename: str = "") -> list[Document]:
    try:
        pdf = fitz.open(pdf_path)
    except Exception as exc:
        raise InvalidFileError("PDF is corrupt or unreadable") from exc

    if pdf.needs_pass:
        pdf.close()
        raise InvalidFileError("Password-protected PDFs are not supported")

    elements: list[Document] = []
    seen_xrefs: set[int] = set()   # image ids already extracted from this PDF

    for page_num, page in enumerate(pdf, start=1):
        base = {"doc_id": doc_id, "filename": filename, "page": page_num}

        # 1. Text
        text = page.get_text("text").strip()
        if text:
            elements.append(Document(page_content=text,
                                     metadata={**base, "type": "text"}))

        # 2. Tables -> markdown
        try:
            for t_idx, table in enumerate(page.find_tables().tables):
                md = table.to_markdown()
                if md.strip():
                    elements.append(Document(
                        page_content=md,
                        metadata={**base, "type": "table", "table_index": t_idx}))
        except Exception:
            logger.warning("table_detection_failed doc_id=%s page=%d", doc_id, page_num)

        # 3. Images -> saved to disk, captioned later
        for img_idx, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            pix = fitz.Pixmap(pdf, xref)
            if pix.n - pix.alpha >= 4:                 # CMYK -> RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            if pix.width < MIN_IMG_SIZE or pix.height < MIN_IMG_SIZE:
                continue
            path = f"{settings.image_dir}/{doc_id}_p{page_num}_{img_idx}.png"
            pix.save(path)
            elements.append(Document(
                page_content="",
                metadata={**base, "type": "image", "image_path": path}))

    pages = len(pdf)
    pdf.close()

    if not elements:
        raise InvalidFileError(
            "No extractable content found (scanned PDF? OCR is not enabled)")

    logger.info("extract_done doc_id=%s pages=%d elements=%d", doc_id, pages, len(elements))
    return elements