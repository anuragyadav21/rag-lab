from __future__ import annotations

from typing import Any


def retrieve(query: str, k: int = 3) -> dict[str, Any]:
    try:
        from ..retrieval import retrieve_hits

        kk = max(1, min(int(k), 12))
        hits = retrieve_hits(query, k=kk)
        return {"ok": True, "hits": hits, "error": None}
    except Exception as e:
        return {"ok": False, "hits": [], "error": str(e)}
