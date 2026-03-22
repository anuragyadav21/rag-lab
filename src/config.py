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
# Vision-capable model when slide images are attached (override if your default has no vision).
OPENAI_VISION_MODEL = (os.getenv("OPENAI_VISION_MODEL") or "gpt-4o-mini").strip()
