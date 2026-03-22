#!/usr/bin/env python3
"""
Streamlit dashboard: chat RAG, slide/diagram images, LaTeX, and preset study actions.
Run from project root: streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from src import config  # noqa: E402
from src.answer import (  # noqa: E402
    explain_diagram_answer,
    synthesize_multimodal_answer,
)
from src.dashboard_actions import (  # noqa: E402
    run_flashcards_5,
    run_quiz_5,
    run_study_notes,
    run_summarize_lecture,
    run_explain_slide_text,
)
from src.multimodal_prompt import resolve_stored_image_path  # noqa: E402
from src.retrieval import retrieve_hits  # noqa: E402

st.set_page_config(page_title="RAG Lab", layout="wide")
st.title("RAG Lab — lecture dashboard")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_hits" not in st.session_state:
    st.session_state.last_hits = []
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "turn" not in st.session_state:
    st.session_state.turn = 0
if "dashboard_panel" not in st.session_state:
    st.session_state.dashboard_panel = None
if "expl_cache" not in st.session_state:
    st.session_state.expl_cache = {}

k = st.sidebar.slider("Chunks (k)", 1, 12, 5)
show_latex = st.sidebar.checkbox("Show inline LaTeX ($...$)", value=True)
slide_explain_n = st.sidebar.number_input("Explain slide / page #", min_value=1, value=1, step=1)

st.sidebar.markdown("### Actions (uses last retrieval)")
st.sidebar.caption("Ask a question in chat first so context loads.")

if not config.OPENAI_API_KEY:
    st.sidebar.warning("Set `OPENAI_API_KEY` in `.env` for LLM features.")

def _run_sidebar(key: str, label: str, fn) -> None:
    if st.sidebar.button(label, use_container_width=True, key=key):
        if not st.session_state.last_hits:
            st.session_state.dashboard_panel = (
                label,
                "_Ask a question in chat first — nothing retrieved yet._",
            )
        elif not config.OPENAI_API_KEY:
            st.session_state.dashboard_panel = (label, "_Missing OPENAI_API_KEY._")
        else:
            try:
                with st.spinner("Working…"):
                    out = fn(st.session_state.last_hits)
                st.session_state.dashboard_panel = (label, out)
            except Exception as e:
                st.session_state.dashboard_panel = (label, f"**Error:** {e}")

_run_sidebar("dash_notes", "Generate study notes", run_study_notes)
_run_sidebar("dash_sum", "Summarize this lecture", run_summarize_lecture)
_run_sidebar("dash_flash", "Create 5 flashcards", run_flashcards_5)
_run_sidebar("dash_quiz", "Generate 5 exam questions", run_quiz_5)

if st.sidebar.button("Explain slide (number above)", use_container_width=True):
    if not st.session_state.last_hits:
        st.session_state.dashboard_panel = (
            "Explain slide",
            "_Ask a question in chat first._",
        )
    elif not config.OPENAI_API_KEY:
        st.session_state.dashboard_panel = ("Explain slide", "_Missing OPENAI_API_KEY._")
    else:
        try:
            n = int(slide_explain_n)
            with st.spinner("Explaining slide…"):
                out = run_explain_slide_text(st.session_state.last_hits, n)
            st.session_state.dashboard_panel = (f"Explain slide {n}", out)
        except Exception as e:
            st.session_state.dashboard_panel = ("Explain slide", f"**Error:** {e}")


def _display_image_for_hit(h: dict) -> bool:
    """Show slide/page image; return True if an image was shown."""
    p = h.get("image_path")
    if p is not None and Path(p).is_file():
        cap = h["meta"].get("source", "")
        s = h.get("slide_int")
        if s is not None:
            cap = f"{cap} · slide {s}"
        st.image(str(Path(p).resolve()), caption=cap or None, use_container_width=True)
        return True
    alt = resolve_stored_image_path(h["meta"])
    if alt and alt.is_file():
        cap = h["meta"].get("source", "")
        s = h.get("slide_int")
        if s is not None:
            cap = f"{cap} · slide {s}"
        st.image(str(alt.resolve()), caption=cap or None, use_container_width=True)
        return True
    ip = (h["meta"].get("image_path") or "").strip()
    if ip:
        st.caption(f"No image file at `{ip}` — re-run `python ingest.py --reset` after upgrading.")
    return False


if st.session_state.dashboard_panel:
    title, body = st.session_state.dashboard_panel
    with st.expander(f"Output: {title}", expanded=True):
        st.markdown(body)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("images"):
            cols = st.columns(min(3, len(msg["images"])))
            for i, p in enumerate(msg["images"]):
                with cols[i % len(cols)]:
                    st.caption(Path(p).name)
                    st.image(str(Path(p).resolve()), use_container_width=True)
        if show_latex and msg.get("latex"):
            for tex in msg["latex"]:
                try:
                    st.latex(tex)
                except Exception:
                    st.code(tex)

if prompt := st.chat_input("Ask about your lecture materials…"):
    st.session_state.turn += 1
    st.session_state.expl_cache = {}
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    hits = retrieve_hits(prompt, k=k)
    st.session_state.last_hits = hits
    st.session_state.last_query = prompt

    if not hits:
        with st.chat_message("assistant"):
            st.warning("No results — add files under `data/documents/` and run `python ingest.py`.")
        st.session_state.messages.append(
            {"role": "assistant", "content": "No retrieval results.", "images": [], "latex": []}
        )
        st.stop()

    seen_img: list[Path] = []
    latex_all: list[str] = []

    with st.chat_message("assistant"):
        st.subheader("Answer")
        if config.OPENAI_API_KEY:
            try:
                raw_hits = [(h["text"], h["meta"]) for h in hits]
                with st.spinner("Generating answer (uses slide images when available)…"):
                    answer_body = synthesize_multimodal_answer(prompt, raw_hits)
            except Exception as e:
                answer_body = f"_(LLM error: {e})_"
        else:
            answer_body = "_Set `OPENAI_API_KEY` in `.env` for answers._"
        st.markdown(answer_body or "_(empty)_")

        st.subheader("Sources · text + diagrams")
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            src = m.get("source", "?")
            s = h.get("slide_int")
            hdr = f"**[{i}]** `{src}`"
            if s is not None:
                hdr += f" · slide **{s}**"
            if m.get("has_equation"):
                hdr += " · equations"
            st.markdown(hdr)
            preview = h["text"][:4000] + ("…" if len(h["text"]) > 4000 else "")
            st.text(preview)

            ipath = h.get("image_path") or resolve_stored_image_path(h["meta"])
            c1, c2 = st.columns([1, 1])
            with c1:
                shown = _display_image_for_hit(h)
                if shown and ipath and ipath not in seen_img:
                    seen_img.append(Path(ipath))
            with c2:
                if shown and config.OPENAI_API_KEY and ipath and Path(ipath).is_file():
                    cache_key = f"{st.session_state.turn}_{i}"
                    btn_lbl = (
                        f"Explain diagram — slide {s}"
                        if s is not None
                        else "Explain diagram"
                    )
                    if st.button(btn_lbl, key=f"btn_ex_{cache_key}"):
                        try:
                            with st.spinner("Analyzing diagram…"):
                                st.session_state.expl_cache[cache_key] = explain_diagram_answer(
                                    h["text"],
                                    Path(ipath),
                                )
                        except Exception as e:
                            st.session_state.expl_cache[cache_key] = f"Error: {e}"
                    if cache_key in st.session_state.expl_cache:
                        st.markdown(st.session_state.expl_cache[cache_key])

            for tex in h.get("latex_spans") or []:
                if tex not in latex_all:
                    latex_all.append(tex)
                    if show_latex:
                        try:
                            st.latex(tex)
                        except Exception:
                            st.code(tex)

        src_summary = "\n".join(
            f"- `{h['meta'].get('source', '?')}`"
            + (f" · slide {h['slide_int']}" if h.get("slide_int") is not None else "")
            for h in hits
        )
        answer_text = f"**Sources**\n{src_summary}\n\n---\n\n{answer_body}"

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "images": seen_img,
            "latex": latex_all,
        }
    )

if st.session_state.last_hits and not st.session_state.messages:
    st.info("Ask a question below. After that, use sidebar actions or “Explain this diagram” on each slide.")
