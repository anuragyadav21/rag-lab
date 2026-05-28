from pathlib import Path

from groq import Groq
from openai import OpenAI

from . import config

RICH_SYSTEM = (
    "You are an expert teaching assistant for systems engineering lectures. "
    "Use only the supplied context and images. "
    "Write a rich but concise answer with sections: "
    "1) Direct Answer, 2) Key Concepts, 3) Equations/Math (if present), "
    "4) Diagram/Figure Interpretation (if present), 5) Practical Takeaways. "
    "Keep each section short: 2-4 bullets max. Avoid long paragraphs. "
    "When equations exist, render them in LaTeX using $...$ inline and $$...$$ blocks. "
    "If evidence is missing, explicitly say what is missing."
)


def _chat_client():
    if config.OPENAI_API_KEY:
        return OpenAI(api_key=config.OPENAI_API_KEY)
    if config.OPENAI_REQUIRED:
        raise RuntimeError("OPENAI_REQUIRED=1 but OPENAI_API_KEY is missing in `.env`.")
    if config.GROQ_API_KEY:
        return Groq(api_key=config.GROQ_API_KEY)
    raise RuntimeError("Set OPENAI_API_KEY in `.env` for LLM features.")


def _require_llm() -> None:
    if not config.LLM_CONFIGURED:
        if config.OPENAI_REQUIRED:
            raise RuntimeError("Set OPENAI_API_KEY in `.env` for LLM features.")
        raise RuntimeError("Set OPENAI_API_KEY or GROQ_API_KEY in `.env` for LLM features.")


def _any_image_files(hits: list[tuple[str, dict]]) -> bool:
    from .multimodal_prompt import resolve_stored_image_path

    for _, meta in hits:
        if resolve_stored_image_path(meta or {}):
            return True
    return False


def _vision_fallback_error(exc: Exception) -> bool:
    """Vision route failed in a way where text-only retry may help."""
    msg = str(exc).lower()
    if "decommissioned" in msg or "model_decommissioned" in msg:
        return True
    if config.uses_openai():
        return any(
            s in msg
            for s in (
                "model_not_found",
                "does not exist",
                "invalid_model",
                "unsupported",
                "does not support",
            )
        )
    return False


def synthesize_answer(question: str, contexts: list[str]) -> str:
    _require_llm()
    ctx = "\n\n---\n\n".join(contexts)
    client = _chat_client()
    resp = client.chat.completions.create(
        model=config.chat_model(),
        messages=[
            {
                "role": "system",
                "content": RICH_SYSTEM,
            },
            {
                "role": "user",
                "content": f"Context:\n{ctx}\n\nQuestion: {question}",
            },
        ],
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()


def synthesize_multimodal_answer(
    question: str,
    hits: list[tuple[str, dict]],
    *,
    max_images: int = 4,
) -> str:
    """Use vision model when stored slide/page images exist for retrieved chunks."""
    _require_llm()
    from .multimodal_prompt import build_vision_messages

    client = _chat_client()
    text_only_messages = [
        {
            "role": "system",
            "content": RICH_SYSTEM,
        },
        {
            "role": "user",
            "content": "Context:\n"
            + "\n\n---\n\n".join(d for d, _ in hits)
            + f"\n\nQuestion: {question}",
        },
    ]

    use_vision = _any_image_files(hits)
    if use_vision:
        messages = build_vision_messages(question, hits, max_images=max_images)
        model = config.vision_model()
    else:
        messages = text_only_messages
        model = config.chat_model()

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        if use_vision and _vision_fallback_error(e):
            resp = client.chat.completions.create(
                model=config.chat_model(),
                messages=text_only_messages,
                temperature=0.2,
            )
            return (resp.choices[0].message.content or "").strip()
        raise


def explain_diagram_answer(chunk_text: str, image_path: Path) -> str:
    """Vision call focused on one slide diagram."""
    _require_llm()
    from .multimodal_prompt import build_explain_diagram_messages

    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"No image at {p}")
    client = _chat_client()
    messages = build_explain_diagram_messages(chunk_text, p)
    try:
        resp = client.chat.completions.create(
            model=config.vision_model(),
            messages=messages,
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        if _vision_fallback_error(e):
            fallback = client.chat.completions.create(
                model=config.chat_model(),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You explain lecture diagrams using provided slide text only. "
                            "State that image analysis is unavailable and still provide a rich "
                            "explanation with assumptions, key relationships, and takeaways."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Vision model is unavailable. Explain this diagram from slide text:\n\n"
                            + chunk_text
                        ),
                    },
                ],
                temperature=0.2,
            )
            return (fallback.choices[0].message.content or "").strip()
        raise


def dashboard_generate(system: str, user: str, *, temperature: float = 0.4) -> str:
    """Plain text completion for study notes, quiz, flashcards, etc."""
    _require_llm()
    client = _chat_client()
    resp = client.chat.completions.create(
        model=config.chat_model(),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()
