#!/usr/bin/env python3
"""Ask a question: retrieve relevant chunks and optionally call the LLM (OpenAI or Groq)."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.answer import synthesize_multimodal_answer  # noqa: E402
from src.store import retrieve  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Query the RAG index")
    p.add_argument("question", nargs="?", help="Question (omit to read stdin)")
    p.add_argument("-k", type=int, default=5, help="Number of chunks to retrieve")
    p.add_argument(
        "--no-llm",
        action="store_true",
        help="Only print retrieved passages (no LLM)",
    )
    args = p.parse_args()
    q = args.question
    if not q:
        q = sys.stdin.read().strip()
    if not q:
        print("Provide a question as an argument or via stdin.", file=sys.stderr)
        sys.exit(1)

    hits = retrieve(q, k=args.k)
    if not hits:
        print("No results — run ingest.py first.")
        sys.exit(1)

    print("--- Retrieved context ---")
    for i, (doc, meta) in enumerate(hits, 1):
        src = meta.get("source", "?")
        header = f"\n[{i}] source={src}"
        if meta.get("slide") is not None:
            header += f" slide={meta['slide']}"
        ip = meta.get("image_path")
        if ip:
            header += f" image={ip}"
        print(f"{header}\n{doc}\n")

    if args.no_llm or not config.LLM_CONFIGURED:
        if not args.no_llm and not config.LLM_CONFIGURED:
            if config.OPENAI_REQUIRED:
                print(
                    "--- No LLM key: set OPENAI_API_KEY in the project root `.env`, "
                    "then retry. Use --no-llm to silence this. ---"
                )
            else:
                print(
                    "--- No LLM key: set OPENAI_API_KEY or GROQ_API_KEY in the project root `.env`, "
                    "then retry. Use --no-llm to silence this. ---"
                )
        return

    print("--- Answer ---")
    try:
        answer = synthesize_multimodal_answer(q, hits)
    except Exception as e:
        print(f"LLM request failed (retrieved context is above): {e}", file=sys.stderr)
        return
    if not (answer or "").strip():
        print("(Empty response from the model.)", file=sys.stderr)
        return
    print(answer)


if __name__ == "__main__":
    main()
