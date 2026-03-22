"""Load text from common document formats; OCR for standalone and embedded images."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from .image_extractor import extract_pdf_slide_images

from docx import Document
from PIL import Image
import pytesseract
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pypdf import PdfReader


def _ocr_bytes(data: bytes) -> str:
    try:
        img = Image.open(BytesIO(data))
        return pytesseract.image_to_string(img)
    except Exception:
        return ""


def load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text:
            parts.append(page_text)
        try:
            imgs = getattr(page, "images", None)
            if imgs is None:
                continue
            for img in imgs:
                ocr = _ocr_bytes(img.data)
                if ocr.strip():
                    parts.append(ocr)
        except Exception:
            continue
    return "\n".join(parts)


def load_docx(path: Path) -> str:
    doc = Document(path)
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)
    for shape in doc.inline_shapes:
        try:
            ocr = _ocr_bytes(shape.image.blob)
            if ocr.strip():
                parts.append(ocr)
        except Exception:
            continue
    return "\n".join(parts)


def _iter_pptx_shapes(shapes):
    for shape in shapes:
        yield shape
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_pptx_shapes(shape.shapes)


def _pptx_slide_text(slide) -> str:
    parts: list[str] = []
    for shape in _iter_pptx_shapes(slide.shapes):
        if getattr(shape, "has_text_frame", False) and shape.text:
            parts.append(shape.text)
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text)
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            try:
                ocr = _ocr_bytes(shape.image.blob)
                if ocr.strip():
                    parts.append(ocr)
            except Exception:
                continue
    return "\n".join(parts).strip()


def load_pptx_slides(path: Path) -> list[str]:
    """One string per slide (may be empty if slide has no extractable content)."""
    prs = Presentation(path)
    return [_pptx_slide_text(slide) for slide in prs.slides]


def render_pdf_slides_to_disk(
    pdf_path: Path,
    stem: str | None = None,
) -> tuple[list[str | None], list[str]]:
    """
    Render each PDF page as PNG under `config.SLIDE_IMAGES_DIR`.
    Returns project-relative paths and extracted page text (parallel lists).
    """
    from . import config

    return extract_pdf_slide_images(pdf_path, config.SLIDE_IMAGES_DIR, stem)


def load_pptx(path: Path) -> str:
    return "\n\n".join(s for s in load_pptx_slides(path) if s)


def load_image(path: Path) -> str:
    return _ocr_bytes(path.read_bytes())


def load_document(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return load_txt(path)
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".docx":
        return load_docx(path)
    if suffix == ".pptx":
        return load_pptx(path)
    if suffix in {".png", ".jpg", ".jpeg"}:
        return load_image(path)
    return None
