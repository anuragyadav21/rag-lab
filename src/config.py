import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()
DOCS_DIR = PROJECT_ROOT / "data" / "documents"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
SLIDE_IMAGES_DIR = PROJECT_ROOT / "data" / "slide_images"
COLLECTION_NAME = "rag_documents"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

_openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
OPENAI_API_KEY = _openai_key if _openai_key else None
OPENAI_CHAT_MODEL = (os.getenv("OPENAI_CHAT_MODEL") or "gpt-4o-mini").strip()
OPENAI_VISION_MODEL = (os.getenv("OPENAI_VISION_MODEL") or "gpt-4o").strip()
OPENAI_REQUIRED = (os.getenv("OPENAI_REQUIRED") or "1").strip().lower() not in {
    "0",
    "false",
    "no",
}

_groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_API_KEY = _groq_key if _groq_key else None
GROQ_CHAT_MODEL = (os.getenv("GROQ_CHAT_MODEL") or "llama-3.3-70b-versatile").strip()
# Vision-capable model when slide images are attached.
GROQ_VISION_MODEL = (
    os.getenv("GROQ_VISION_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct"
).strip()

# Prefer (and by default require) OpenAI; Groq stays as optional fallback.
LLM_CONFIGURED = bool(OPENAI_API_KEY) if OPENAI_REQUIRED else bool(OPENAI_API_KEY or GROQ_API_KEY)


def uses_openai() -> bool:
    return bool(OPENAI_API_KEY)


def chat_model() -> str:
    if OPENAI_API_KEY or OPENAI_REQUIRED:
        return OPENAI_CHAT_MODEL
    return GROQ_CHAT_MODEL


def vision_model() -> str:
    if OPENAI_API_KEY or OPENAI_REQUIRED:
        return OPENAI_VISION_MODEL
    return GROQ_VISION_MODEL


def active_provider() -> str:
    if OPENAI_API_KEY:
        return "openai"
    if not OPENAI_REQUIRED and GROQ_API_KEY:
        return "groq"
    return "none"
