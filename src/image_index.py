"""
Index slide/page PNGs under data/slide_images for lookup by slide number and source stem.
Does not modify Chroma; complements vector metadata.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import config


_SLIDE_RE = re.compile(r"^(.+)_slide(\d+)\.png$", re.IGNORECASE)


def build_image_index() -> dict[int, list[dict[str, str]]]:
    """
    Map 1-based slide/page number -> list of {path, stem, relpath}.
    Multiple sources may share a slide number; return all matches.
    """
    out: dict[int, list[dict[str, str]]] = {}
    root = config.SLIDE_IMAGES_DIR
    if not root.is_dir():
        return out
    for p in sorted(root.glob("*.png")):
        m = _SLIDE_RE.match(p.name)
        if not m:
            continue
        stem, num_s = m.group(1), m.group(2)
        try:
            n = int(num_s)
        except ValueError:
            continue
        rel = str(p.relative_to(config.PROJECT_ROOT))
        entry = {"path": str(p.resolve()), "stem": stem, "relpath": rel}
        out.setdefault(n, []).append(entry)
    return out


def get_slide_entries(slide_number: int) -> list[dict[str, str]]:
    return build_image_index().get(int(slide_number), [])


def first_slide_path(slide_number: int) -> Path | None:
    entries = get_slide_entries(slide_number)
    if not entries:
        return None
    p = Path(entries[0]["path"])
    return p if p.is_file() else None
