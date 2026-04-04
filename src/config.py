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

_groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_API_KEY = _groq_key if _groq_key else None
GROQ_CHAT_MODEL = (os.getenv("GROQ_CHAT_MODEL") or "llama-3.3-70b-versatile").strip()
# Vision-capable model when slide images are attached.
GROQ_VISION_MODEL = (
    os.getenv("GROQ_VISION_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct"
).strip()
