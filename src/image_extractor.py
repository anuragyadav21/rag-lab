"""
Full-page slide rendering with PyMuPDF (PDF and PDF-exported decks).

- PDF: each page → {stem}_slide{N}.png (exact layout, diagrams, equations on page).
- PPTX: optional LibreOffice headless → temp PDF → same rendering (install `soffice` on PATH).
- Fallback PPTX: stacked embedded pictures only (no full slide) if LibreOffice unavailable.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from . import config


def sanitize_stem(name: str) -> str:
    base = Path(name).stem
    s = re.sub(r"[^\w\-.]+", "_", base, flags=re.UNICODE)
    return (s or "doc")[:100]


def extract_pdf_slide_images(
    pdf_path: str | Path,
    out_dir: str | Path,
    stem: str | None = None,
) -> tuple[list[str | None], list[str]]:
    """
    Render each PDF page as a PNG (full page: diagrams, layout, on-page math).

    Filenames: {stem}_slide{page}.png under out_dir.

    Returns:
        (relative_paths_from_project_root, page_texts) — parallel lists.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return [], []

    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if stem is None:
        stem = sanitize_stem(pdf_path.name)

    doc = fitz.open(str(pdf_path))
    paths: list[str | None] = []
    texts: list[str] = []
    mat = fitz.Matrix(2, 2)

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = (page.get_text() or "").strip()
        texts.append(text)
        fname = f"{stem}_slide{page_num + 1}.png"
        fpath = out_dir / fname
        try:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(fpath))
            paths.append(str(fpath.relative_to(config.PROJECT_ROOT)))
        except Exception:
            paths.append(None)

    doc.close()
    return paths, texts


# Backward-compatible name used in older code paths
def extract_pdf_page_images(
    pdf_path: Path,
    out_dir: Path,
    stem: str,
) -> tuple[list[str | None], list[str]]:
    return extract_pdf_slide_images(pdf_path, out_dir, stem)


def _iter_pptx_shapes(shapes):
    for shape in shapes:
        yield shape
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_pptx_shapes(shape.shapes)


def _collect_picture_blobs(slide) -> list[bytes]:
    blobs: list[bytes] = []
    for shape in _iter_pptx_shapes(slide.shapes):
        if shape.shape_type != MSO_SHAPE_TYPE.PICTURE:
            continue
        try:
            blobs.append(shape.image.blob)
        except Exception:
            continue
    return blobs


def _stack_slide_pictures(blobs: list[bytes], max_width: int = 1400) -> Image.Image | None:
    imgs: list[Image.Image] = []
    for b in blobs:
        try:
            im = Image.open(BytesIO(b)).convert("RGBA")
            w, h = im.size
            if w > max_width:
                nh = max(1, int(h * max_width / w))
                im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
            imgs.append(im)
        except Exception:
            continue
    if not imgs:
        return None
    w = max(im.width for im in imgs)
    pad = 12
    total_h = sum(im.height for im in imgs) + pad * (len(imgs) - 1)
    canvas = Image.new("RGB", (w, total_h), (255, 255, 255))
    y = 0
    for im in imgs:
        x = (w - im.width) // 2
        canvas.paste(im.convert("RGB"), (x, y))
        y += im.height + pad
    return canvas


def extract_pptx_slide_images(
    pptx_path: Path,
    out_dir: Path,
    stem: str,
) -> list[str | None]:
    """Fallback: stacked embedded pictures per slide → project-relative paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(pptx_path))
    rel_paths: list[str | None] = []

    for slide_idx, slide in enumerate(prs.slides):
        blobs = _collect_picture_blobs(slide)
        fname = f"{stem}_slide{slide_idx + 1}.png"
        fpath = out_dir / fname

        if not blobs:
            rel_paths.append(None)
            continue

        stacked = _stack_slide_pictures(blobs)
        try:
            if stacked is not None:
                stacked.save(fpath, "PNG")
            else:
                Image.open(BytesIO(blobs[0])).convert("RGB").save(fpath, "PNG")
            rel_paths.append(str(fpath.relative_to(config.PROJECT_ROOT)))
        except Exception:
            rel_paths.append(None)

    return rel_paths


def extract_pptx_full_slide_images(
    pptx_path: Path,
    out_dir: Path,
    stem: str,
) -> list[str | None] | None:
    """
    Full slide renders via LibreOffice → PDF → PyMuPDF.
    Returns one project-relative path per slide, or None to use picture-stacking fallback.
    """
    soffice = shutil.which("soffice")
    if not soffice:
        return None

    tmp = Path(tempfile.mkdtemp(prefix="rag_pptx_pdf_"))
    try:
        r = subprocess.run(
            [
                soffice,
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(tmp),
                str(pptx_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if r.returncode != 0:
            return None
        pdfs = sorted(tmp.glob("*.pdf"))
        if not pdfs:
            return None
        pdf_file = pdfs[0]
        paths, _texts = extract_pdf_slide_images(pdf_file, out_dir, stem)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    n_slides = len(Presentation(str(pptx_path)).slides)
    out: list[str | None] = [None] * n_slides
    for i in range(min(n_slides, len(paths))):
        out[i] = paths[i]
    return out


def extract_slide_images(pptx_path: str | Path, out_dir: str | Path) -> list[tuple[int, str]]:
    """Public helper: (slide_num, absolute path) for stacked-picture extraction only."""
    pptx_path = Path(pptx_path)
    out_dir = Path(out_dir)
    stem = sanitize_stem(pptx_path.name)
    rels = extract_pptx_slide_images(pptx_path, out_dir, stem)
    out: list[tuple[int, str]] = []
    for i, rel in enumerate(rels):
        if rel:
            p = (config.PROJECT_ROOT / rel).resolve()
            if p.is_file():
                out.append((i + 1, str(p)))
    return out


def clear_stored_images_for_stem(out_dir: Path, stem: str) -> None:
    if not out_dir.is_dir():
        return
    for pattern in (f"{stem}_slide*.png", f"{stem}_page*.png"):
        for p in out_dir.glob(pattern):
            try:
                p.unlink()
            except OSError:
                pass
