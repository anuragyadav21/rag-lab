from __future__ import annotations

from typing import Any

from .. import tools


def run_learning(
    topic: str,
    snippet: str,
    want_flashcards: bool,
    want_exam: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "flashcards": {"ok": False, "content": "", "error": "skipped"},
        "exam_questions": {"ok": False, "content": "", "error": "skipped"},
    }
    if want_flashcards:
        out["flashcards"] = tools.generate_flashcards(topic, snippet)
    if want_exam:
        out["exam_questions"] = tools.generate_exam_questions(topic, snippet)
    return out
