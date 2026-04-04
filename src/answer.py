from pathlib import Path

from groq import Groq

from . import config


def _any_image_files(hits: list[tuple[str, dict]]) -> bool:
    from .multimodal_prompt import resolve_stored_image_path

    for _, meta in hits:
        if resolve_stored_image_path(meta or {}):
            return True
    return False


def _is_model_decommissioned_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "model_decommissioned" in msg or "decommissioned" in msg


def synthesize_answer(question: str, contexts: list[str]) -> str:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    ctx = "\n\n---\n\n".join(contexts)
    client = Groq(api_key=config.GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=config.GROQ_CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful assistant. Answer only using the provided context. "
                    "If the context is insufficient, say what is missing."
                ),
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
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    from .multimodal_prompt import build_groq_vision_messages

    client = Groq(api_key=config.GROQ_API_KEY)
    text_only_messages = [
        {
            "role": "system",
            "content": (
                "You are a careful assistant. Answer only using the provided context. "
                "If the context is insufficient, say what is missing."
            ),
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
        messages = build_groq_vision_messages(question, hits, max_images=max_images)
        model = config.GROQ_VISION_MODEL
    else:
        messages = text_only_messages
        model = config.GROQ_CHAT_MODEL

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        if use_vision and _is_model_decommissioned_error(e):
            resp = client.chat.completions.create(
                model=config.GROQ_CHAT_MODEL,
                messages=text_only_messages,
                temperature=0.2,
            )
            return (resp.choices[0].message.content or "").strip()
        raise


def explain_diagram_answer(chunk_text: str, image_path: Path) -> str:
    """Vision call focused on one slide diagram."""
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    from .multimodal_prompt import build_explain_diagram_messages

    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"No image at {p}")
    client = Groq(api_key=config.GROQ_API_KEY)
    messages = build_explain_diagram_messages(chunk_text, p)
    try:
        resp = client.chat.completions.create(
            model=config.GROQ_VISION_MODEL,
            messages=messages,
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        if _is_model_decommissioned_error(e):
            fallback = client.chat.completions.create(
                model=config.GROQ_CHAT_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You explain lecture diagrams using provided slide text only. "
                            "State that image analysis is unavailable and give the best "
                            "possible explanation from text."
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
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    client = Groq(api_key=config.GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=config.GROQ_CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()
