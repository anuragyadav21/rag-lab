from __future__ import annotations

import json
import re
from typing import Any

from groq import Groq

from .. import config

ALLOWED_TOOLS = [
    "search_documents",
    "compress_context",
    "get_slide_image",
    "explain_diagram",
    "build_concept_graph",
    "generate_flashcards",
    "generate_exam_questions",
]

_DEFAULT_PLAN = [
    "search_documents",
    "compress_context",
    "build_concept_graph",
    "generate_flashcards",
    "generate_exam_questions",
]


def plan_tools(user_query: str) -> dict[str, Any]:
    """
    Returns JSON: {"tools": [...], "slide_hint": int | null, "notes": str}
    Never raises.
    """
    out: dict[str, Any] = {
        "tools": list(_DEFAULT_PLAN),
        "slide_hint": None,
        "notes": "",
    }
    m = re.search(r"\bslide\s*(\d+)|\bpage\s*(\d+)", user_query, re.I)
    if m:
        out["slide_hint"] = int(m.group(1) or m.group(2))

    if not config.GROQ_API_KEY:
        out["notes"] = "no_groq_key_planner_default"
        return out

    try:
        client = Groq(api_key=config.GROQ_API_KEY)
        prompt = (
            "Given the user query, choose which tools to run in order.\n"
            f"Allowed tools: {ALLOWED_TOOLS}.\n"
            'Reply with ONLY valid JSON: {"tools":["..."],"slide_hint":null or integer}.\n'
            "Always include search_documents and compress_context if retrieval matters.\n"
            f"Query: {user_query[:500]}"
        )
        r = client.chat.completions.create(
            model=config.GROQ_CHAT_MODEL,
            messages=[
                {"role": "system", "content": "You output only compact JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=200,
        )
        raw = (r.choices[0].message.content or "").strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            raw = raw[start : end + 1]
        data = json.loads(raw)
        tools = data.get("tools") or []
        if isinstance(tools, list):
            tools = [t for t in tools if t in ALLOWED_TOOLS]
            if "search_documents" not in tools:
                tools.insert(0, "search_documents")
            if "compress_context" not in tools:
                tools.insert(1, "compress_context")
            out["tools"] = tools
        sh = data.get("slide_hint")
        if sh is not None:
            try:
                out["slide_hint"] = int(sh)
            except (TypeError, ValueError):
                pass
    except Exception as e:
        out["notes"] = f"planner_fallback:{e}"

    return out
