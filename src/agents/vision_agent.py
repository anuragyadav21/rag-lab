from __future__ import annotations

import json
from pathlib import Path

from groq import Groq

from .. import config
from ..multimodal_prompt import build_explain_diagram_messages, image_file_to_data_url


def analyze_slide_image(image_path: str, slide_text: str = "") -> dict[str, Any]:
    """
    Structured vision analysis. Returns JSON-serializable dict; never raises.
    """
    empty = {
        "diagram_components": [],
        "equations": [],
        "architecture_relationships": [],
        "raw_summary": "",
        "error": None,
    }
    if not config.GROQ_API_KEY:
        empty["error"] = "no_api_key"
        return empty
    p = Path(image_path)
    if not p.is_file():
        empty["error"] = "file_not_found"
        return empty
    try:
        client = Groq(api_key=config.GROQ_API_KEY)
        messages = build_explain_diagram_messages(slide_text, p)
        # Replace user message tail with JSON instruction
        sys = (
            "You analyze lecture slides. Return ONLY valid JSON with keys: "
            "diagram_components (array of strings), equations (array of strings), "
            "architecture_relationships (array of short strings describing links), "
            "raw_summary (one short paragraph)."
        )
        url = image_file_to_data_url(p)
        user_parts: list[dict] = [
            {
                "type": "text",
                "text": (
                    "Slide text:\n"
                    + (slide_text or "")[:2000]
                    + "\n\nDescribe the image in the required JSON shape."
                ),
            }
        ]
        if url:
            user_parts.append({"type": "image_url", "image_url": {"url": url}})
        r = client.chat.completions.create(
            model=config.GROQ_VISION_MODEL,
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user_parts},
            ],
            temperature=0.2,
            max_tokens=500,
        )
        raw = (r.choices[0].message.content or "").strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            raw = raw[start : end + 1]
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            empty["error"] = "invalid_json_from_model"
            empty["raw_summary"] = raw[:800]
            return empty
        return {
            "diagram_components": list(data.get("diagram_components") or []),
            "equations": list(data.get("equations") or []),
            "architecture_relationships": list(
                data.get("architecture_relationships") or []
            ),
            "raw_summary": str(data.get("raw_summary") or ""),
            "error": None,
        }
    except Exception as e:
        empty["error"] = str(e)
        empty["raw_summary"] = "Vision analysis failed; using text context only."
        return empty
