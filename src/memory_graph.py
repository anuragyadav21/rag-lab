"""Lightweight concept memory graph for retrieval expansion."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from . import config

GRAPH_PATH = config.PROJECT_ROOT / "data" / "memory_graph.json"

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "about",
    "your",
    "have",
    "has",
    "are",
    "was",
    "were",
    "will",
    "can",
    "not",
    "but",
    "you",
    "our",
    "their",
    "its",
    "they",
    "them",
    "also",
    "only",
    "using",
    "used",
    "use",
    "slide",
    "page",
    "lecture",
}


def _tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", (text or "").lower())
    return [t for t in toks if t not in _STOPWORDS]


def extract_concepts(text: str, max_terms: int = 10) -> list[str]:
    counts: dict[str, int] = {}
    for t in _tokenize(text):
        counts[t] = counts.get(t, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:max_terms]]


def _chunk_key(meta: dict) -> str:
    src = str(meta.get("source", "?"))
    slide = meta.get("slide")
    idx = meta.get("chunk_index")
    if slide is not None:
        return f"{src}::slide::{slide}"
    return f"{src}::chunk::{idx}"


def build_from_rows(rows: list[dict]) -> dict:
    concept_to_chunks: dict[str, set[str]] = defaultdict(set)
    edges: dict[str, int] = defaultdict(int)
    chunks: dict[str, dict] = {}

    for row in rows:
        text = row.get("text", "") or ""
        meta = dict(row.get("meta") or {})
        key = _chunk_key(meta)
        concepts = extract_concepts(text)
        if not concepts:
            continue
        chunks[key] = {"text": text, "meta": meta}
        for c in concepts:
            concept_to_chunks[c].add(key)
        for i, c1 in enumerate(concepts):
            for c2 in concepts[i + 1 :]:
                a, b = sorted((c1, c2))
                edges[f"{a}|{b}"] += 1

    return {
        "concept_to_chunks": {k: sorted(v) for k, v in concept_to_chunks.items()},
        "edges": edges,
        "chunks": chunks,
    }


def save_graph(graph: dict, path: Path = GRAPH_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "concept_to_chunks": graph.get("concept_to_chunks", {}),
        "edges": dict(graph.get("edges", {})),
        "chunks": graph.get("chunks", {}),
    }
    path.write_text(json.dumps(data, ensure_ascii=True), encoding="utf-8")


def load_graph(path: Path = GRAPH_PATH) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_and_save_graph_from_collection_rows(rows: list[dict]) -> dict:
    graph = build_from_rows(rows)
    save_graph(graph)
    return graph


def expand_hits_with_graph(
    hits: list[tuple[str, dict]],
    *,
    max_extra: int = 3,
) -> list[tuple[str, dict]]:
    """Expand top-k retrieval with graph-neighbor chunks."""
    graph = load_graph()
    if not graph or not hits:
        return hits

    chunks = graph.get("chunks") or {}
    concept_to_chunks = graph.get("concept_to_chunks") or {}

    existing_keys: set[str] = {_chunk_key(dict(m or {})) for _, m in hits}
    concepts: list[str] = []
    for doc, _meta in hits:
        concepts.extend(extract_concepts(doc, max_terms=6))
    if not concepts:
        return hits

    candidate_scores: dict[str, int] = defaultdict(int)
    for c in concepts:
        for ck in concept_to_chunks.get(c, [])[:40]:
            if ck in existing_keys:
                continue
            candidate_scores[ck] += 1

    ranked = sorted(candidate_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_extra]
    out = list(hits)
    for ck, _score in ranked:
        row = chunks.get(ck) or {}
        txt = row.get("text")
        meta = row.get("meta")
        if txt and isinstance(meta, dict):
            out.append((txt, meta))
    return out
