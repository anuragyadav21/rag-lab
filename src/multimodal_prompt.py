"""Prompts, paths, and message building for text + slide/diagram images."""

from __future__ import annotations

import base64
import re
from pathlib import Path

from . import config

VISION_SYSTEM = (
    "You are a teaching assistant. Use the provided slide text and any slide images. "
    "For diagrams or figures, explain what they show and how they relate to the lecture topic. "
    "If an equation appears in text (LaTeX or plain), explain it clearly. "
    "If context is insufficient, say what is missing."
)

EXPLAIN_DIAGRAM_SYSTEM = (
    "You explain lecture slide diagrams and charts for students. "
    "Use the slide text and the attached image. Describe axes, arrows, boxes, and how parts "
    "relate to the topic. If the image is unclear, say so."
)


def text_has_equation_markers(text: str) -> bool:
    if not text:
        return False
    # Ignore plain currency such as "$30" unless richer math markers are present.
    rich_math_markers = (
        "\\begin{",
        "\\frac",
        "\\sum",
        "\\int",
        "\\alpha",
        "\\beta",
        "\\gamma",
        "\\theta",
        "\\lambda",
        "\\mu",
        "\\sigma",
        "\\pi",
    )
    if any(tok in text for tok in rich_math_markers):
        return True
    if re.search(r"\$[^$\n]{1,500}\$", text):
        return True
    if re.search(r"\$\$[\s\S]{1,1200}?\$\$", text):
        return True
    if re.search(r"\\\([^)]+\\\)", text):
        return True
    if re.search(r"\\\[[\s\S]{1,1200}?\\\]", text):
        return True
    if re.search(r"[A-Za-z0-9\)\]]\s*=\s*[A-Za-z0-9\(\[]", text):
        return True
    if "\\begin{" in text or "\\frac" in text or "\\sum" in text or "\\int" in text:
        return True
    return False


def extract_inline_latex_spans(text: str, max_spans: int = 5) -> list[str]:
    """Pull likely equation spans for Streamlit rendering."""
    if not text:
        return []
    out: list[str] = []
    seen: set[str] = set()

    patterns = [
        (r"\$\$([\s\S]{1,800}?)\$\$", True),
        (r"\$([^$\n]{1,500})\$", True),
        (r"\\\(([^)]+)\\\)", True),
        (r"\\\[([\s\S]{1,800}?)\\\]", True),
    ]
    for pat, _ in patterns:
        for m in re.finditer(pat, text):
            span = " ".join(m.group(1).split()).strip()
            if not span:
                continue
            # Skip common currency-like captures such as "$30".
            if re.fullmatch(r"\d+([.,]\d+)?", span):
                continue
            if span not in seen:
                out.append(span)
                seen.add(span)
            if len(out) >= max_spans:
                return out

    # Last-resort heuristic: simple equation-like lines.
    for line in text.splitlines():
        s = " ".join(line.split())
        if len(s) < 5 or len(s) > 180:
            continue
        if "=" not in s:
            continue
        if s.startswith(("-", "*", "•")):
            continue
        if re.search(r"[A-Za-z].*=.*[A-Za-z0-9]", s):
            if s not in seen:
                out.append(s)
                seen.add(s)
            if len(out) >= max_spans:
                return out
    return out


def normalize_meta_image_path(raw: str | None) -> str:
    """Strip and normalize path string from Chroma / metadata."""
    if raw is None:
        return ""
    s = str(raw).strip().replace("\\", "/")
    return s


def resolve_stored_image_path(meta_or_path: dict | str | None) -> Path | None:
    """Resolve project-relative image_path from metadata dict or string."""
    if isinstance(meta_or_path, dict):
        s = normalize_meta_image_path(meta_or_path.get("image_path"))
    else:
        s = normalize_meta_image_path(meta_or_path)
    if not s:
        return None
    p = (config.PROJECT_ROOT / s).resolve()
    return p if p.is_file() else None


def image_file_to_data_url(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
        b64 = base64.standard_b64encode(raw).decode("ascii")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{b64}"
    except OSError:
        return None


def _resolve_image_path(meta_image_path: str | None) -> Path | None:
    return resolve_stored_image_path(meta_image_path)


def build_vision_messages(
    question: str,
    hits: list[tuple[str, dict]],
    *,
    max_images: int = 4,
) -> list[dict]:
    text_blocks: list[str] = []
    image_paths: list[Path] = []

    for i, (doc, meta) in enumerate(hits, start=1):
        src = meta.get("source", "?")
        slide = meta.get("slide")
        hdr = f"[{i}] source={src}"
        if slide is not None:
            hdr += f" slide={slide}"
        text_blocks.append(f"{hdr}\n{doc}")

        p = resolve_stored_image_path(meta)
        if p and len(image_paths) < max_images and p not in image_paths:
            image_paths.append(p)

    user_content: list[dict] = [
        {
            "type": "text",
            "text": "Context from lecture materials:\n\n"
            + "\n\n---\n\n".join(text_blocks)
            + f"\n\n---\n\nQuestion: {question}",
        }
    ]

    for p in image_paths:
        url = image_file_to_data_url(p)
        if url:
            user_content.append({"type": "image_url", "image_url": {"url": url}})

    return [
        {"role": "system", "content": VISION_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def build_groq_vision_messages(
    question: str,
    hits: list[tuple[str, dict]],
    *,
    max_images: int = 4,
) -> list[dict]:
    """Alias for build_vision_messages (Groq and OpenAI share the same message shape)."""
    return build_vision_messages(question, hits, max_images=max_images)


def build_explain_diagram_messages(slide_text: str, image_path: Path) -> list[dict]:
    url = image_file_to_data_url(image_path)
    parts: list[dict] = [
        {
            "type": "text",
            "text": (
                "Slide text (extracted):\n"
                + slide_text
                + "\n\nExplain the diagram or figure in this slide image. "
                "How does it relate to the lecture topic?"
            ),
        }
    ]
    if url:
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return [
        {"role": "system", "content": EXPLAIN_DIAGRAM_SYSTEM},
        {"role": "user", "content": parts},
    ]
