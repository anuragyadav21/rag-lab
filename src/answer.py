from pathlib import Path

from openai import OpenAI

from . import config


def _any_image_files(hits: list[tuple[str, dict]]) -> bool:
    from .multimodal_prompt import resolve_stored_image_path

    for _, meta in hits:
        if resolve_stored_image_path(meta or {}):
            return True
    return False


def synthesize_answer(question: str, contexts: list[str]) -> str:
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")
    ctx = "\n\n---\n\n".join(contexts)
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=config.OPENAI_CHAT_MODEL,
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
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")
    from .multimodal_prompt import build_openai_vision_messages

    client = OpenAI(api_key=config.OPENAI_API_KEY)
    if _any_image_files(hits):
        messages = build_openai_vision_messages(question, hits, max_images=max_images)
        model = config.OPENAI_VISION_MODEL
    else:
        messages = [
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
        model = config.OPENAI_CHAT_MODEL

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()


def explain_diagram_answer(chunk_text: str, image_path: Path) -> str:
    """Vision call focused on one slide diagram."""
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")
    from .multimodal_prompt import build_explain_diagram_messages

    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"No image at {p}")
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    messages = build_explain_diagram_messages(chunk_text, p)
    resp = client.chat.completions.create(
        model=config.OPENAI_VISION_MODEL,
        messages=messages,
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()


def dashboard_generate(system: str, user: str, *, temperature: float = 0.4) -> str:
    """Plain text completion for study notes, quiz, flashcards, etc."""
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=config.OPENAI_CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()
