"""
Tool implementations for the agent orchestrator (Chroma-safe; read-only on stores).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import config
from .context_compressor import compress_chunks_to_json, dedupe_chunks
from .image_index import first_slide_path, get_slide_entries
from .knowledge_graph import build_concept_graph_from_concepts, graph_to_json


def search_documents(query: str, k: int = 3) -> dict[str, Any]:
    try:
        from .retrieval import retrieve_hits

        hits = retrieve_hits(query, k=k)
        return {"ok": True, "hits": hits, "error": None}
    except Exception as e:
        return {"ok": False, "hits": [], "error": str(e)}


def compress_context(chunks: list[str], topic_hint: str = "") -> dict[str, Any]:
    try:
        top = dedupe_chunks(chunks)[:3]
        data = compress_chunks_to_json(top, topic_hint=topic_hint)
        return {"ok": True, "compressed": data, "error": None}
    except Exception as e:
        return {
            "ok": False,
            "compressed": {"topic": "unknown", "key_concepts": [], "snippet": ""},
            "error": str(e),
        }


def get_slide_image(slide_number: int) -> dict[str, Any]:
    try:
        n = int(slide_number)
        entries = get_slide_entries(n)
        path = first_slide_path(n)
        return {
            "ok": True,
            "slide": n,
            "entries": entries,
            "path": str(path) if path else None,
            "error": None if path else "no_image_for_slide",
        }
    except Exception as e:
        return {
            "ok": False,
            "slide": slide_number,
            "entries": [],
            "path": None,
            "error": str(e),
        }


def explain_diagram(image_path: str, slide_text: str = "") -> dict[str, Any]:
    try:
        from .answer import explain_diagram_answer

        p = Path(image_path)
        if not p.is_file():
            return {"ok": False, "explanation": "", "error": "file_not_found"}
        text = explain_diagram_answer(slide_text or "[No slide text]", p)
        return {"ok": True, "explanation": text, "error": None}
    except Exception as e:
        return {"ok": False, "explanation": "", "error": str(e)}


def build_concept_graph(context: dict[str, Any] | str, query: str = "") -> dict[str, Any]:
    try:
        if isinstance(context, str):
            concepts = [w for w in context.split() if len(w) > 3][:12]
        else:
            concepts = list(context.get("key_concepts") or context.get("methods") or [])
            if isinstance(context.get("output"), str):
                concepts.append(context["output"])
        G = build_concept_graph_from_concepts(concepts, query=query)
        return {"ok": True, "graph": graph_to_json(G), "error": None}
    except Exception as e:
        return {
            "ok": False,
            "graph": {"nodes": [], "edges": []},
            "error": str(e),
        }


def generate_flashcards(topic: str, context_snippet: str = "") -> dict[str, Any]:
    try:
        from .answer import dashboard_generate

        if not config.LLM_CONFIGURED:
            return {"ok": False, "content": "", "error": "no_api_key"}
        sys = (
            "Create exactly 5 flashcards. Format each as:\n"
            "1. Q: ...\n   A: ...\n"
            "Use only the provided context."
        )
        user = f"Topic: {topic}\n\nContext:\n{context_snippet[:2000]}"
        content = dashboard_generate(sys, user, temperature=0.35)
        return {"ok": True, "content": content, "error": None}
    except Exception as e:
        return {"ok": False, "content": "", "error": str(e)}


def generate_exam_questions(topic: str, context_snippet: str = "") -> dict[str, Any]:
    try:
        from .answer import dashboard_generate

        if not config.LLM_CONFIGURED:
            return {"ok": False, "content": "", "error": "no_api_key"}
        sys = (
            "Create exactly 5 short exam-style questions with brief model answers. "
            "Use only the provided context."
        )
        user = f"Topic: {topic}\n\nContext:\n{context_snippet[:2000]}"
        content = dashboard_generate(sys, user, temperature=0.35)
        return {"ok": True, "content": content, "error": None}
    except Exception as e:
        return {"ok": False, "content": "", "error": str(e)}


def tool_result_json(obj: dict[str, Any]) -> dict[str, Any]:
    """Ensure tool outputs are JSON-serializable dicts."""
    try:
        json.dumps(obj, default=str)
        return obj
    except Exception:
        return {"ok": False, "error": "non_serializable", "raw": str(obj)}
