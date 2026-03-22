#!/usr/bin/env python3
"""Index all documents under data/documents into Chroma."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.store import ingest_folder  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest documents into the vector store")
    p.add_argument(
        "--docs",
        type=Path,
        default=config.DOCS_DIR,
        help="Folder containing documents (.txt, .md, .pdf, .docx, .pptx, images)",
    )
    p.add_argument(
        "--reset",
        action="store_true",
        help="Drop existing collection before ingesting",
    )
    args = p.parse_args()
    if not args.docs.is_dir():
        print(f"Not a directory: {args.docs}", file=sys.stderr)
        sys.exit(1)
    n = ingest_folder(docs_dir=args.docs, reset=args.reset)
    print(f"Ingested {n} chunks from {args.docs}")


if __name__ == "__main__":
    main()
