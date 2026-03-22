"""Preset LLM actions for the Streamlit dashboard (grounded in retrieved context)."""

from __future__ import annotations

from .answer import dashboard_generate
from .retrieval import pack_context_for_dashboard

SYS_STUDY = (
    "You write study notes from the provided lecture excerpts only. "
    "Use clear headings and bullet points. Do not invent content not in the excerpts."
)
SYS_SUMMARY = (
    "Summarize the main themes of this lecture using only the provided excerpts. "
    "Keep it concise (a few short paragraphs)."
)
SYS_FLASH = (
    "Create exactly 5 flashcards from the context. Format each as:\n"
    "1. Q: ...\n   A: ...\n"
    "Use only information present in the excerpts."
)
SYS_QUIZ = (
    "Create exactly 5 short exam-style questions with brief model answers, "
    "using only the provided lecture excerpts."
)
SYS_EXPLAIN_SLIDE = (
    "You explain a specific lecture slide using only the slide text given. "
    "If the text is a placeholder about a figure, say the slide is mainly visual "
    "and what topic it likely relates to based on surrounding context in the excerpt."
)


def run_study_notes(hits: list[dict]) -> str:
    return dashboard_generate(
        SYS_STUDY,
        "Lecture excerpts:\n\n" + pack_context_for_dashboard(hits),
    )


def run_summarize_lecture(hits: list[dict]) -> str:
    return dashboard_generate(
        SYS_SUMMARY,
        "Lecture excerpts:\n\n" + pack_context_for_dashboard(hits),
    )


def run_flashcards_5(hits: list[dict]) -> str:
    return dashboard_generate(
        SYS_FLASH,
        "Lecture excerpts:\n\n" + pack_context_for_dashboard(hits),
        temperature=0.35,
    )


def run_quiz_5(hits: list[dict]) -> str:
    return dashboard_generate(
        SYS_QUIZ,
        "Lecture excerpts:\n\n" + pack_context_for_dashboard(hits),
        temperature=0.35,
    )


def run_explain_slide_text(hits: list[dict], slide_num: int) -> str:
    chunks = [
        h["text"]
        for h in hits
        if h.get("slide_int") is not None and h["slide_int"] == slide_num
    ]
    if not chunks:
        return f"No retrieved chunk matched slide/page **{slide_num}**. Try another question or slide number."
    body = "\n\n".join(chunks[:5])
    return dashboard_generate(
        SYS_EXPLAIN_SLIDE,
        f"Slide / page number: {slide_num}\n\nSlide text:\n{body}",
    )
