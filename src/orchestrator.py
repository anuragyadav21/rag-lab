"""
Multi-agent orchestrator: Chroma retrieval → compress → graph / vision / learning → synthesis.
All steps are wrapped; final payload is always a structured dict (JSON-serializable).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import config
from .agents import graph_agent, learning_agent, retrieval_agent
from .agents import synthesizer_agent, vision_agent
from .agents.planner_agent import _DEFAULT_PLAN
from . import tools
from .agents import planner_agent


def _unique_image_manifest(hits: list[dict], slide_hint: int | None) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for h in hits:
        p = h.get("image_path")
        if p is None:
            continue
        pp = Path(p)
        if not pp.is_file():
            continue
        s = str(pp.resolve())
        if s in seen:
            continue
        seen.add(s)
        out.append(
            {
                "path": s,
                "slide": h.get("slide_int"),
                "source": (h.get("meta") or {}).get("source"),
            }
        )
    if slide_hint is not None:
        gi = tools.get_slide_image(slide_hint)
        p = gi.get("path")
        if p and p not in seen:
            pp = Path(p)
            if pp.is_file():
                seen.add(p)
                out.append(
                    {
                        "path": str(pp.resolve()),
                        "slide": slide_hint,
                        "source": None,
                    }
                )
    return out


def run_pipeline(user_query: str, k: int = 3) -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    tool_outputs: dict[str, Any] = {}

    try:
        plan = planner_agent.plan_tools(user_query)
        trace.append({"agent": "planner_agent", "result": plan})
        tool_outputs["planner"] = plan

        planned_tools = plan.get("tools") or _DEFAULT_PLAN
        slide_hint = plan.get("slide_hint")

        hits: list[dict] = []
        if "search_documents" in planned_tools:
            r = retrieval_agent.retrieve(user_query, k=k)
            trace.append({"agent": "retrieval_agent", "ok": r.get("ok")})
            hits = r.get("hits") or []
            tool_outputs["search_documents"] = {
                "ok": r.get("ok"),
                "n_hits": len(hits),
                "error": r.get("error"),
            }
        else:
            r = retrieval_agent.retrieve(user_query, k=k)
            hits = r.get("hits") or []

        chunks = [h.get("text") or "" for h in hits]
        compressed: dict[str, Any] = {}
        if "compress_context" in planned_tools:
            cr = tools.compress_context(chunks, topic_hint=user_query[:120])
            compressed = cr.get("compressed") or {}
            trace.append({"agent": "context_compressor", "ok": cr.get("ok")})
            tool_outputs["compress_context"] = cr
        else:
            cr = tools.compress_context(chunks, topic_hint=user_query[:120])
            compressed = cr.get("compressed") or {}

        image_manifest = _unique_image_manifest(hits, slide_hint)
        tool_outputs["images_resolved"] = image_manifest

        vision: dict[str, Any] = {
            "diagram_components": [],
            "equations": [],
            "architecture_relationships": [],
            "raw_summary": "",
            "error": None,
        }
        if image_manifest and config.LLM_CONFIGURED:
            first = image_manifest[0]
            slide_text = ""
            for h in hits:
                pth = h.get("image_path")
                if pth and str(Path(pth).resolve()) == first["path"]:
                    slide_text = h.get("text") or ""
                    break
            if not slide_text and hits:
                slide_text = hits[0].get("text") or ""
            vision = vision_agent.analyze_slide_image(first["path"], slide_text)
            trace.append({"agent": "vision_agent", "error": vision.get("error")})
            tool_outputs["vision_agent"] = vision
            if "explain_diagram" in planned_tools:
                ex = tools.explain_diagram(first["path"], slide_text)
                tool_outputs["explain_diagram"] = ex
                if ex.get("explanation"):
                    rs = (vision.get("raw_summary") or "").strip()
                    vision["raw_summary"] = (
                        rs + "\n\n" + ex["explanation"]
                    ).strip()[:2000]

        graph_json: dict[str, Any] = {"nodes": [], "edges": []}
        if "build_concept_graph" in planned_tools:
            gr = graph_agent.run_graph_agent(compressed, user_query)
            graph_json = gr.get("graph") or graph_json
            trace.append({"agent": "graph_agent", "ok": gr.get("ok")})
            tool_outputs["build_concept_graph"] = gr

        learning: dict[str, Any] = {}
        if (
            "generate_flashcards" in planned_tools
            or "generate_exam_questions" in planned_tools
        ):
            topic = str(compressed.get("topic") or user_query[:80])
            snip = str(compressed.get("snippet") or "\n".join(chunks))[:2000]
            learning = learning_agent.run_learning(
                topic,
                snip,
                "generate_flashcards" in planned_tools,
                "generate_exam_questions" in planned_tools,
            )
            trace.append({"agent": "learning_agent", "ok": True})
            tool_outputs["learning_agent"] = learning

        final = synthesizer_agent.synthesize(
            user_query,
            compressed,
            vision,
            graph_json,
            learning,
            image_manifest,
        )
        final.setdefault("metadata", {})
        final["metadata"]["trace"] = trace
        final["metadata"]["tool_outputs"] = tool_outputs
        final["metadata"]["compressed_context"] = compressed
        final["metadata"]["retrieval_hits"] = hits
        return final

    except Exception as e:
        safe = synthesizer_agent.empty_response()
        safe["summary"] = f"Safe fallback after error: {e}"
        safe["metadata"] = {
            "error": str(e),
            "trace": trace,
            "tool_outputs": tool_outputs,
        }
        return safe


def pipeline_to_json(result: dict[str, Any]) -> str:
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception:
        return "{}"
