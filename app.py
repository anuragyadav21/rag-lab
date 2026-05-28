#!/usr/bin/env python3
"""
Streamlit dashboard: chat RAG, slide/diagram images, LaTeX, and preset study actions.
Run from project root: streamlit run app.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__" and os.environ.get("RAG_LAB_STREAMLIT_CHILD") != "1":
    streamlit_bin = ROOT / ".venv" / "bin" / "streamlit"
    if streamlit_bin.is_file():
        env = dict(os.environ)
        env["RAG_LAB_STREAMLIT_CHILD"] = "1"
        subprocess.run([str(streamlit_bin), "run", str(Path(__file__).resolve())], env=env)
        raise SystemExit(0)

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
st.title("SYSEN 5400 RAG Assistance Dashboard")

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
st.sidebar.markdown(f"**Active LLM:** `{config.active_provider()}`")
st.sidebar.caption(
    f"chat: `{config.chat_model()}`  |  vision: `{config.vision_model()}`"
)

if not config.LLM_CONFIGURED:
    if config.OPENAI_REQUIRED:
        st.sidebar.warning("Set `OPENAI_API_KEY` in `.env` (OpenAI is required).")
    else:
        st.sidebar.warning("Set `OPENAI_API_KEY` or `GROQ_API_KEY` in `.env` for LLM features.")

def _run_sidebar(key: str, label: str, fn) -> None:
    if st.sidebar.button(label, use_container_width=True, key=key):
        if not st.session_state.last_hits:
            st.session_state.dashboard_panel = (
                label,
                "_Ask a question in chat first — nothing retrieved yet._",
            )
        elif not config.LLM_CONFIGURED:
            msg = "_Missing OPENAI_API_KEY._" if config.OPENAI_REQUIRED else "_Missing OPENAI_API_KEY or GROQ_API_KEY._"
            st.session_state.dashboard_panel = (label, msg)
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
    elif not config.LLM_CONFIGURED:
        msg = "_Missing OPENAI_API_KEY._" if config.OPENAI_REQUIRED else "_Missing OPENAI_API_KEY or GROQ_API_KEY._"
        st.session_state.dashboard_panel = ("Explain slide", msg)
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


def _render_reference_link(ref_idx: int, h: dict, turn: int, scope: str = "ref") -> None:
    """Compact clickable reference that reveals full chunk on click."""
    src = h["meta"].get("source", "?")
    s = h.get("slide_int")
    label = f"[{ref_idx}]"
    if s is not None:
        label += f" slide {s}"
    with st.popover(label):
        st.caption(src)
        if h.get("has_equation"):
            st.caption("Contains equations")
        st.text(h["text"][:12000])
        shown = _display_image_for_hit(h)
        ipath = h.get("image_path") or resolve_stored_image_path(h["meta"])
        if shown and config.LLM_CONFIGURED and ipath and Path(ipath).is_file():
            cache_key = f"{scope}_{turn}_{ref_idx}"
            if st.button("Explain diagram", key=f"btn_ex_{cache_key}"):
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
        if show_latex and h.get("latex_spans"):
            st.caption("Equations")
            for tex in h.get("latex_spans") or []:
                try:
                    st.latex(tex)
                except Exception:
                    st.code(tex)


def _split_answer_sections(answer: str) -> tuple[str, list[tuple[str, str]]]:
    """
    Split markdown-ish answer into (lead, sections).
    Sections are detected from headings like '#', '##', '1)', '1.'.
    """
    if not answer.strip():
        return "", []
    lines = answer.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_title = "Answer"
    cur_lines: list[str] = []

    def push_section() -> None:
        nonlocal cur_lines, cur_title
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((cur_title, [body]))
        cur_lines = []

    for ln in lines:
        s = ln.strip()
        hdr = None
        if s.startswith("#"):
            hdr = s.lstrip("#").strip() or "Section"
        elif re.match(r"^\d+[\.\)]\s+\S+", s):
            hdr = re.sub(r"^\d+[\.\)]\s*", "", s).strip()
        if hdr is not None:
            push_section()
            cur_title = hdr
        else:
            cur_lines.append(ln)
    push_section()

    if not sections:
        return answer.strip(), []
    lead = sections[0][1][0] if sections and sections[0][0].lower() == "answer" else ""
    normalized: list[tuple[str, str]] = []
    for title, body_parts in sections:
        normalized.append((title, body_parts[0]))
    return lead, normalized


if st.session_state.dashboard_panel:
    title, body = st.session_state.dashboard_panel
    with st.expander(f"Output: {title}", expanded=True):
        st.markdown(body)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        refs = msg.get("references") or []
        if refs:
            with st.expander("References", expanded=False):
                ref_cols = st.columns(min(8, len(refs)))
                for i, h in enumerate(refs, 1):
                    with ref_cols[(i - 1) % len(ref_cols)]:
                        _render_reference_link(i, h, msg.get("turn", 0), scope="hist")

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
        if config.LLM_CONFIGURED:
            try:
                raw_hits = [(h["text"], h["meta"]) for h in hits]
                with st.spinner("Generating answer (uses slide images when available)…"):
                    answer_body = synthesize_multimodal_answer(prompt, raw_hits)
            except Exception as e:
                answer_body = f"_(LLM error: {e})_"
        else:
            if config.OPENAI_REQUIRED:
                answer_body = "_Set `OPENAI_API_KEY` in `.env` for answers._"
            else:
                answer_body = "_Set `OPENAI_API_KEY` or `GROQ_API_KEY` in `.env` for answers._"
        lead, sections = _split_answer_sections(answer_body or "")

        tab_answer, tab_diagrams, tab_equations, tab_refs = st.tabs(
            ["Answer", "Diagrams", "Equations", "References"]
        )
        with tab_answer:
            if lead:
                st.markdown(lead)
            rendered_any = False
            for title, body in sections:
                if body.strip():
                    st.markdown(f"### {title}")
                    st.markdown(body)
                    rendered_any = True
            if not rendered_any and not lead:
                st.markdown(answer_body or "_(empty)_")

        with tab_diagrams:
            image_hits = []
            for h in hits:
                ipath = h.get("image_path") or resolve_stored_image_path(h["meta"])
                if ipath and Path(ipath).is_file():
                    image_hits.append(h)
                    if ipath not in seen_img:
                        seen_img.append(Path(ipath))
            if not image_hits:
                st.caption("No diagram/image available in current retrieval.")
            else:
                cols = st.columns(2)
                for i, h in enumerate(image_hits, 1):
                    with cols[(i - 1) % len(cols)]:
                        _render_reference_link(i, h, st.session_state.turn, scope="diag")

        with tab_equations:
            for h in hits:
                for tex in h.get("latex_spans") or []:
                    if tex not in latex_all:
                        latex_all.append(tex)
            if not latex_all:
                st.caption("No equations detected in current retrieval.")
            elif show_latex:
                for tex in latex_all:
                    try:
                        st.latex(tex)
                    except Exception:
                        st.code(tex)
            else:
                st.caption("Enable 'Show inline LaTeX' in sidebar.")

        with tab_refs:
            ref_cols = st.columns(min(8, len(hits)))
            for i, h in enumerate(hits, 1):
                with ref_cols[(i - 1) % len(ref_cols)]:
                    _render_reference_link(i, h, st.session_state.turn, scope="refs")

        compact_refs = " ".join(f"[{i}]" for i in range(1, len(hits) + 1))
        answer_text = f"Response generated. Open `References` to inspect chunks. **Refs:** {compact_refs}"

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "images": seen_img,
            "latex": latex_all,
            "references": hits,
            "turn": st.session_state.turn,
        }
    )

if st.session_state.last_hits and not st.session_state.messages:
    st.info("Ask a question below. After that, use sidebar actions or “Explain this diagram” on each slide.")
