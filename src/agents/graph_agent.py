from __future__ import annotations

from typing import Any

from ..knowledge_graph import build_concept_graph_from_concepts, graph_to_json


def run_graph_agent(compressed: dict[str, Any], query: str) -> dict[str, Any]:
    try:
        concepts = list(compressed.get("key_concepts") or [])
        methods = compressed.get("methods")
        if isinstance(methods, list):
            concepts.extend(methods)
        out = compressed.get("output")
        if isinstance(out, str) and out.strip():
            concepts.append(out.strip())
        G = build_concept_graph_from_concepts(concepts[:20], query=query)
        return {"ok": True, "graph": graph_to_json(G), "error": None}
    except Exception as e:
        return {"ok": False, "graph": {"nodes": [], "edges": []}, "error": str(e)}
