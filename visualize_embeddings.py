#!/usr/bin/env python3
"""2D PCA scatter of Chroma chunk embeddings, colored by source."""

from __future__ import annotations

import sys
from pathlib import Path

import chromadb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

_ROOT = Path(__file__).resolve().parent
_CHROMA_PATH = str(_ROOT / "data" / "chroma_db")


def _safe_source(meta: dict | None) -> str:
    if not meta:
        return "unknown"
    src = meta.get("source")
    if src is None or src == "":
        return "unknown"
    return str(src)


def main() -> None:
    client = chromadb.PersistentClient(path=_CHROMA_PATH)
    collections = client.list_collections()
    if not collections:
        print("No collections found.", file=sys.stderr)
        sys.exit(1)

    collection = collections[0]
    name = getattr(collection, "name", None) or "?"
    print(f"Using collection: {name}")

    raw = collection.get(include=["embeddings", "documents", "metadatas"])
    embeddings = raw.get("embeddings")
    metadatas = raw.get("metadatas") or []
    if not embeddings:
        print("No embeddings returned.", file=sys.stderr)
        sys.exit(1)

    rows: list[np.ndarray] = []
    sources: list[str] = []
    for i, e in enumerate(embeddings):
        if e is None:
            continue
        rows.append(np.asarray(e, dtype=np.float64))
        m = metadatas[i] if i < len(metadatas) else None
        sources.append(_safe_source(m))

    if len(rows) < 2:
        print("Need at least 2 embedded chunks.", file=sys.stderr)
        sys.exit(1)

    X = np.vstack(rows)
    print(f"Total chunks: {X.shape[0]}, dim: {X.shape[1]}, sources: {len(set(sources))}")

    xy = PCA(n_components=2, random_state=42).fit_transform(X)
    plt.figure(figsize=(10, 8))
    for src in sorted(set(sources)):
        mask = np.array([s == src for s in sources], dtype=bool)
        label = src if len(src) <= 48 else src[:45] + "..."
        plt.scatter(xy[mask, 0], xy[mask, 1], s=28, alpha=0.75, label=label)

    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("RAG Embedding Visualization")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    backend = matplotlib.get_backend().lower()
    if backend == "agg":
        outp = _ROOT / "embedding_visualization.png"
        plt.savefig(outp, dpi=150, bbox_inches="tight")
        print(f"Saved {outp}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
