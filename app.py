#!/usr/bin/env python3
"""
Streamlit dashboard: chat RAG, slide/diagram images, LaTeX, and preset study actions.
Run from project root: streamlit run app.py
"""

from __future__ import annotations

import os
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
from src.answer import explain_diagram_answer  # noqa: E402
from src.dashboard_actions import (  # noqa: E402
    run_flashcards_5,
    run_quiz_5,
    run_study_notes,
    run_summarize_lecture,
    run_explain_slide_text,
)
from src.orchestrator import run_pipeline  # noqa: E402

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

if not config.GROQ_API_KEY:
    st.sidebar.warning("Set `GROQ_API_KEY` in `.env` for LLM features.")

def _run_sidebar(key: str, label: str, fn) -> None:
    if st.sidebar.button(label, use_container_width=True, key=key):
        if not st.session_state.last_hits:
            st.session_state.dashboard_panel = (
                label,
                "_Ask a question in chat first — nothing retrieved yet._",
            )
        elif not config.GROQ_API_KEY:
            st.session_state.dashboard_panel = (label, "_Missing GROQ_API_KEY._")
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
    elif not config.GROQ_API_KEY:
        st.session_state.dashboard_panel = ("Explain slide", "_Missing GROQ_API_KEY._")
    else:
        try:
            n = int(slide_explain_n)
            with st.spinner("Explaining slide…"):
                out = run_explain_slide_text(st.session_state.last_hits, n)
            st.session_state.dashboard_panel = (f"Explain slide {n}", out)
        except Exception as e:
            st.session_state.dashboard_panel = ("Explain slide", f"**Error:** {e}")


def _render_structured_dashboard(
    structured: dict,
    *,
    show_latex: bool,
    turn: int,
    hits_for_explain: list | None = None,
    hits_for_sources: list | None = None,
) -> None:
    """Rich multi-agent output: summary, concepts, graph, images, learning artifacts."""
    st.subheader("Summary")
    st.markdown(structured.get("summary") or "—")

    kc = structured.get("key_concepts") or []
    if kc:
        st.subheader("Key concepts")
        for c in kc:
            st.markdown(f"- {c}")

    rel = structured.get("relationships") or []
    if rel:
        st.subheader("Relationships")
        for r in rel:
            st.markdown(f"- {r}")

    eqs = structured.get("equations") or []
    if eqs and show_latex:
        st.subheader("Equations")
        for tex in eqs:
            try:
                st.latex(tex)
            except Exception:
                st.code(tex)

    ins = structured.get("insights") or []
    if ins:
        st.subheader("Insights")
        for x in ins:
            st.markdown(f"- {x}")

    graph = structured.get("graph") or {}
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    if nodes:
        st.subheader("Concept graph")
        try:
            import matplotlib.pyplot as plt
            import networkx as nx

            G = nx.DiGraph()
            for n in nodes:
                nid = n.get("id") or n.get("label")
                if nid is None:
                    continue
                G.add_node(nid, label=n.get("label", nid))
            for e in edges:
                s, t = e.get("source"), e.get("target")
                if s is not None and t is not None:
                    G.add_edge(s, t)
            fig, ax = plt.subplots(figsize=(8, 5))
            pos = nx.spring_layout(G, seed=42, k=0.9)
            labels = {n: str(G.nodes[n].get("label", n))[:22] for n in G.nodes()}
            nx.draw(
                G,
                pos,
                ax=ax,
                labels=labels,
                node_size=700,
                font_size=7,
                arrows=True,
                alpha=0.9,
            )
            st.pyplot(fig)
            plt.close(fig)
        except Exception as ex:
            st.caption(f"Graph render skipped: {ex}")
            st.json(graph)

    images = structured.get("images") or []
    if images:
        st.subheader("Slide images")
        hits_for_explain = hits_for_explain or []
        for j, im in enumerate(images):
            p = im.get("path")
            if not p or not Path(p).is_file():
                continue
            cap_parts = [im.get("source") or "", im.get("slide")]
            cap = " · ".join(str(x) for x in cap_parts if x not in (None, "")) or None
            st.image(p, caption=cap, use_container_width=True)
            if config.GROQ_API_KEY:
                chunk_txt = ""
                for h in hits_for_explain:
                    hp = h.get("image_path")
                    if hp and str(Path(hp).resolve()) == str(Path(p).resolve()):
                        chunk_txt = h.get("text") or ""
                        break
                if not chunk_txt and hits_for_explain:
                    chunk_txt = hits_for_explain[0].get("text") or ""
                ck = f"{turn}_img_{j}"
                if st.button("Explain diagram", key=f"btn_ex_{ck}"):
                    try:
                        with st.spinner("Analyzing diagram…"):
                            st.session_state.expl_cache[ck] = explain_diagram_answer(
                                chunk_txt,
                                Path(p),
                            )
                    except Exception as e:
                        st.session_state.expl_cache[ck] = f"Error: {e}"
                if ck in st.session_state.expl_cache:
                    st.markdown(st.session_state.expl_cache[ck])

    fc = structured.get("flashcards") or ""
    if str(fc).strip():
        with st.expander("Flashcards", expanded=False):
            st.markdown(fc)

    exm = structured.get("exam_questions") or ""
    if str(exm).strip():
        with st.expander("Exam-style questions", expanded=False):
            st.markdown(exm)

    src_hits = hits_for_sources if hits_for_sources is not None else hits_for_explain
    if src_hits:
        st.subheader("Sources · retrieved chunks")
        for i, h in enumerate(src_hits, 1):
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

    with st.expander("Structured JSON", expanded=False):
        safe = dict(structured)
        meta = dict(structured.get("metadata") or {})
        meta.pop("retrieval_hits", None)
        safe["metadata"] = meta
        st.json(safe)


if st.session_state.dashboard_panel:
    title, body = st.session_state.dashboard_panel
    with st.expander(f"Output: {title}", expanded=True):
        st.markdown(body)

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("structured"):
            st.markdown(msg["content"] or msg["structured"].get("summary") or "—")
            is_latest = i == len(st.session_state.messages) - 1
            if is_latest:
                _render_structured_dashboard(
                    msg["structured"],
                    show_latex=show_latex,
                    turn=msg.get("turn", 0),
                    hits_for_explain=msg.get("hits_snapshot"),
                    hits_for_sources=msg.get("hits_snapshot"),
                )
            else:
                with st.expander("Earlier turn · rich output (graph, images, cards)", expanded=False):
                    _render_structured_dashboard(
                        msg["structured"],
                        show_latex=show_latex,
                        turn=msg.get("turn", 0),
                        hits_for_explain=msg.get("hits_snapshot"),
                        hits_for_sources=msg.get("hits_snapshot"),
                    )
        else:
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

    with st.spinner("Running agent pipeline (retrieve → compress → graph / vision → synthesize)…"):
        structured = run_pipeline(prompt, k=k)
    hits = structured.get("metadata", {}).get("retrieval_hits") or []
    st.session_state.last_hits = hits
    st.session_state.last_query = prompt

    if not hits:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "No retrieval results — add files under `data/documents/` and run `python ingest.py`.",
                "structured": None,
                "images": [],
                "latex": [],
                "turn": st.session_state.turn,
                "hits_snapshot": [],
            }
        )
        st.rerun()

    seen_img: list[Path] = []
    for im in structured.get("images") or []:
        p = im.get("path")
        if p and Path(p).is_file():
            seen_img.append(Path(p))

    latex_all = list(structured.get("equations") or [])

    answer_text = structured.get("summary") or ""

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "structured": structured,
            "images": seen_img,
            "latex": latex_all,
            "turn": st.session_state.turn,
            "hits_snapshot": hits,
        }
    )

    st.rerun()

if st.session_state.last_hits and not st.session_state.messages:
    st.info("Ask a question below. After that, use sidebar actions or “Explain this diagram” on each slide.")
