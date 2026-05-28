"""
Token-efficient context: top chunks → dedupe → key concepts → compact JSON (≤ ~300 tokens).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

def _fingerprint(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip().lower())[:400]
    return hashlib.sha256(t.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _extract_concepts_heuristic(text: str, max_items: int = 12) -> list[str]:
    """Cheap concept extraction without an LLM call."""
    if not text:
        return []
    # Title-case runs and long-ish tokens
    candidates: set[str] = set()
    for m in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b", text):
        w = m.group(0).strip()
        if len(w) > 2:
            candidates.add(w)
    for m in re.finditer(r"\b[a-z]{4,}\b", text.lower()):
        w = m.group(0)
        if w not in {"this", "that", "with", "from", "have", "been", "were", "will", "slide"}:
            candidates.add(w)
    out = sorted(candidates, key=len, reverse=True)[:max_items]
    return out


def dedupe_chunks(chunks: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in chunks:
        fp = _fingerprint(c)
        if fp in seen:
            continue
        seen.add(fp)
        out.append(c)
    return out


def compress_chunks_to_json(
    chunks: list[str],
    *,
    topic_hint: str = "",
) -> dict[str, Any]:
    """
    Build a compact JSON-serializable dict from raw chunk texts.
    Enforces approximate max size by trimming list fields.
    """
    clean = dedupe_chunks([c for c in chunks if c and str(c).strip()])
    joined = "\n".join(clean[:3])
    concepts = _extract_concepts_heuristic(joined)

    topic = topic_hint.strip() or "lecture_content"
    if concepts:
        topic = re.sub(r"[^\w]+", "_", concepts[0].lower())[:40] or topic

    methods = concepts[:4]
    tail = concepts[4:8]
    output_phrase = (
        ", ".join(tail[:3])
        if tail
        else (joined.split("\n")[0][:120] if joined else "")
    )

    blob: dict[str, Any] = {
        "topic": topic,
        "methods": methods,
        "output": output_phrase,
        "key_concepts": concepts[:8],
        "snippet": joined[:600],
    }

    def shrink() -> None:
        nonlocal blob
        blob["snippet"] = blob.get("snippet", "")[:400]
        for k in ("methods", "key_concepts"):
            if isinstance(blob.get(k), list) and len(blob[k]) > 4:
                blob[k] = blob[k][:4]
        if isinstance(blob.get("output"), str) and len(blob["output"]) > 120:
            blob["output"] = blob["output"][:120]

    def approx_tokens(s: str) -> int:
        return max(1, len(s) // 4)

    while approx_tokens(json.dumps(blob, ensure_ascii=False)) > 300:
        shrink()
        if approx_tokens(json.dumps(blob, ensure_ascii=False)) <= 300:
            break
        blob["snippet"] = ""
        break

    return blob
