#!/usr/bin/env python3
"""
Compile docs/RAG_LAB_MANUAL.tex to PDF.

Tries (in order):
  1. tectonic  -- single pass, self-contained if network allowed
  2. pdflatex  -- two passes (TOC, references)

Requires a LaTeX engine installed (MacTeX, TeX Live, or Tectonic).
Python does not bundle pdflatex.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
TEX_FILE = DOCS_DIR / "RAG_LAB_MANUAL.tex"
PDF_FILE = DOCS_DIR / "RAG_LAB_MANUAL.pdf"


def run(cmd: list[str], cwd: Path) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=cwd)


def try_tectonic() -> bool:
    exe = shutil.which("tectonic")
    if not exe:
        return False
    code = run([exe, str(TEX_FILE.name)], cwd=DOCS_DIR)
    return code == 0 and PDF_FILE.is_file()


def try_pdflatex() -> bool:
    exe = shutil.which("pdflatex")
    if not exe:
        return False
    for _ in range(2):
        code = run(
            [
                exe,
                "-interaction=nonstopmode",
                "-halt-on-error",
                str(TEX_FILE.name),
            ],
            cwd=DOCS_DIR,
        )
        if code != 0:
            return False
    return PDF_FILE.is_file()


def clean_aux() -> None:
    for suffix in (".aux", ".log", ".out", ".toc", ".synctex.gz"):
        p = DOCS_DIR / (TEX_FILE.stem + suffix)
        try:
            p.unlink()
        except OSError:
            pass


def main() -> int:
    p = argparse.ArgumentParser(description="Build RAG_LAB_MANUAL.pdf from LaTeX")
    p.add_argument(
        "--clean",
        action="store_true",
        help="Remove auxiliary files (.aux, .log, etc.) after success",
    )
    args = p.parse_args()

    if not TEX_FILE.is_file():
        print(f"Missing {TEX_FILE}", file=sys.stderr)
        return 1

    if try_tectonic():
        print(f"OK: {PDF_FILE}")
        if args.clean:
            clean_aux()
        return 0

    if try_pdflatex():
        print(f"OK: {PDF_FILE}")
        if args.clean:
            clean_aux()
        return 0

    print(
        "No working LaTeX engine found. Install one of:\n"
        "  - Tectonic: https://tectonic-typesetting.github.io/\n"
        "  - TeX Live / MacTeX (provides pdflatex)\n"
        "Then re-run: python docs/build_manual_pdf.py",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
