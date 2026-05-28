"""Retrieve ranked chunks with resolved multimodal fields for UI / LLM."""

from __future__ import annotations

from pathlib import Path

from . import config
from .multimodal_prompt import (
    extract_inline_latex_spans,
    resolve_stored_image_path,
    text_has_equation_markers,
)
from .memory_graph import expand_hits_with_graph
from .store import retrieve as chroma_retrieve


def _coerce_slide(val) -> int | None:
    if val is None:
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def retrieve_hits(query: str, k: int = 5) -> list[dict]:
    """
    Each hit: text, meta (raw Chroma metadata), image_path (absolute Path | None),
    has_equation (bool), latex_spans (for Streamlit st.latex), slide_int.
    """
    raw = chroma_retrieve(query, k=k)
    # Keep graph expansion conservative to avoid noisy context drift.
    raw = expand_hits_with_graph(raw, max_extra=2)
    out: list[dict] = []
    for doc, meta in raw:
        m = dict(meta or {})
        img_path = resolve_stored_image_path(m)

        he = m.get("has_equation")
        if isinstance(he, str):
            has_eq = he.lower() in ("true", "1", "yes")
        else:
            has_eq = bool(he) if he is not None else text_has_equation_markers(doc)

        slide_int = _coerce_slide(m.get("slide"))

        out.append(
            {
                "text": doc,
                "meta": m,
                "image_path": img_path,
                "has_equation": has_eq,
                "latex_spans": extract_inline_latex_spans(doc),
                "slide_int": slide_int,
            }
        )
    return out


def pack_context_for_dashboard(hits: list[dict], max_chars: int = 28000) -> str:
    """Concatenate hit texts for preset dashboard actions."""
    parts: list[str] = []
    n = 0
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        src = m.get("source", "?")
        slide = h.get("slide_int")
        slide_s = f"slide {slide}" if slide is not None else "chunk"
        block = f"[{i}] {src} ({slide_s})\n{h['text']}"
        if n + len(block) > max_chars:
            break
        parts.append(block)
        n += len(block)
    return "\n\n---\n\n".join(parts)
