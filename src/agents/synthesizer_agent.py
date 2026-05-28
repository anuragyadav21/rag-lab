from __future__ import annotations

import json
from typing import Any

from .. import config
from ..answer import chat_client


def empty_response() -> dict[str, Any]:
    return {
        "summary": "",
        "key_concepts": [],
        "relationships": [],
        "equations": [],
        "insights": [],
        "images": [],
        "graph": {"nodes": [], "edges": []},
        "flashcards": "",
        "exam_questions": "",
        "metadata": {},
    }


def synthesize(
    query: str,
    compressed: dict[str, Any],
    vision: dict[str, Any],
    graph: dict[str, Any],
    learning: dict[str, Any],
    image_manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    base = empty_response()
    base["graph"] = graph or {"nodes": [], "edges": []}
    base["images"] = image_manifest
    base["key_concepts"] = list(compressed.get("key_concepts") or [])
    out_val = compressed.get("output")
    if isinstance(out_val, str) and out_val.strip():
        base["key_concepts"].append(out_val.strip())
    base["relationships"] = list(vision.get("architecture_relationships") or [])
    base["equations"] = list(vision.get("equations") or [])
    base["insights"] = []
    if vision.get("diagram_components"):
        base["insights"].extend(
            f"Diagram: {c}" for c in vision["diagram_components"][:5]
        )
    if vision.get("raw_summary"):
        base["insights"].append(vision["raw_summary"][:500])

    fc = learning.get("flashcards") or {}
    if isinstance(fc, dict) and fc.get("content"):
        base["flashcards"] = fc["content"]
    eq = learning.get("exam_questions") or {}
    if isinstance(eq, dict) and eq.get("content"):
        base["exam_questions"] = eq["content"]

    if not config.LLM_CONFIGURED:
        base["summary"] = compressed.get("snippet", "")[:1200] or "No API key."
        base["metadata"] = {"mode": "no_llm_synthesis"}
        return base

    try:
        client = chat_client()
        payload = {
            "query": query[:500],
            "compressed": compressed,
            "vision_summary": {
                "diagram_components": vision.get("diagram_components", [])[:8],
                "equations": vision.get("equations", [])[:8],
                "relationships": vision.get("architecture_relationships", [])[:8],
                "raw_summary": (vision.get("raw_summary") or "")[:400],
            },
            "graph_edge_count": len((graph or {}).get("edges", [])),
        }
        user = (
            "Synthesize a helpful answer. Return ONLY valid JSON with keys: "
            "summary (string), key_concepts (array), relationships (array), "
            "equations (array), insights (array). "
            "Ground everything in the compressed context; do not invent citations.\n\n"
            + json.dumps(payload, ensure_ascii=False)[:3500]
        )
        r = client.chat.completions.create(
            model=config.chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": "You output only compact JSON for a teaching assistant.",
                },
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            max_tokens=700,
        )
        raw = (r.choices[0].message.content or "").strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            raw = raw[start : end + 1]
        data = json.loads(raw)
        base["summary"] = str(data.get("summary") or base["summary"])
        for k in ("key_concepts", "relationships", "equations", "insights"):
            v = data.get(k)
            if isinstance(v, list) and v:
                base[k] = [str(x) for x in v][:20]
        base["metadata"]["mode"] = f"{config.active_provider()}_synthesis"
    except Exception as e:
        base["summary"] = (
            compressed.get("snippet", "")[:1200]
            or f"Synthesis fallback ({e})"
        )
        base["metadata"]["synthesis_error"] = str(e)

    return base
