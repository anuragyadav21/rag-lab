#!/usr/bin/env python3
"""
Streamlit dashboard: multi-agent RAG pipeline or direct retrieval + LLM.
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
    run_explain_slide_text,
    run_flashcards_5,
    run_quiz_5,
    run_study_notes,
    run_summarize_lecture,
)
from src.multimodal_prompt import resolve_stored_image_path  # noqa: E402
from src.orchestrator import run_pipeline  # noqa: E402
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
use_multi_agent = st.sidebar.checkbox("Multi-agent pipeline", value=True)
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
            msg = (
                "_Missing OPENAI_API_KEY._"
                if config.OPENAI_REQUIRED
                else "_Missing OPENAI_API_KEY or GROQ_API_KEY._"
            )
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
        msg = (
            "_Missing OPENAI_API_KEY._"
            if config.OPENAI_REQUIRED
            else "_Missing OPENAI_API_KEY or GROQ_API_KEY._"
        )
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
        st.caption(
            f"No image file at `{ip}` — re-run `python ingest.py --reset` after upgrading."
        )
    return False


def _render_reference_link(ref_idx: int, h: dict, turn: int, scope: str = "ref") -> None:
    """Compact clickable reference that reveals full chunk on click."""
    s = h.get("slide_int")
    label = f"[{ref_idx}]"
    if s is not None:
        label += f" slide {s}"
    with st.popover(label):
        st.caption(h["meta"].get("source", "?"))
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


def _render_structured_dashboard(
    structured: dict,
    *,
    show_latex: bool,
    turn: int,
    hits_for_explain: list | None = None,
    hits_for_sources: list | None = None,
) -> None:
    """Multi-agent output: summary, concepts, graph, images, learning artifacts."""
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
            if config.LLM_CONFIGURED:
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
        st.subheader("References")
        ref_cols = st.columns(min(8, len(src_hits)))
        for i, h in enumerate(src_hits, 1):
            with ref_cols[(i - 1) % len(ref_cols)]:
                _render_reference_link(i, h, turn, scope="struct")

    with st.expander("Structured JSON", expanded=False):
        safe = dict(structured)
        meta = dict(structured.get("metadata") or {})
        meta.pop("retrieval_hits", None)
        safe["metadata"] = meta
        st.json(safe)


def _render_simple_answer_tabs(prompt: str, hits: list[dict], turn: int) -> tuple[str, list[Path], list[str]]:
    seen_img: list[Path] = []
    latex_all: list[str] = []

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
                    _render_reference_link(i, h, turn, scope="diag")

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
                _render_reference_link(i, h, turn, scope="refs")

    compact_refs = " ".join(f"[{i}]" for i in range(1, len(hits) + 1))
    answer_text = (
        f"Response generated. Open `References` to inspect chunks. **Refs:** {compact_refs}"
    )
    return answer_text, seen_img, latex_all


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
                with st.expander("Earlier turn · rich output", expanded=False):
                    _render_structured_dashboard(
                        msg["structured"],
                        show_latex=show_latex,
                        turn=msg.get("turn", 0),
                        hits_for_explain=msg.get("hits_snapshot"),
                        hits_for_sources=msg.get("hits_snapshot"),
                    )
        else:
            st.markdown(msg["content"])
            refs = msg.get("references") or []
            if refs:
                with st.expander("References", expanded=False):
                    ref_cols = st.columns(min(8, len(refs)))
                    for j, h in enumerate(refs, 1):
                        with ref_cols[(j - 1) % len(ref_cols)]:
                            _render_reference_link(j, h, msg.get("turn", 0), scope="hist")

if prompt := st.chat_input("Ask about your lecture materials…"):
    st.session_state.turn += 1
    st.session_state.expl_cache = {}
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if use_multi_agent:
        with st.spinner(
            "Running agent pipeline (plan → retrieve → compress → graph / vision → synthesize)…"
        ):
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

    hits = retrieve_hits(prompt, k=k)
    st.session_state.last_hits = hits
    st.session_state.last_query = prompt

    if not hits:
        with st.chat_message("assistant"):
            st.warning(
                "No results — add files under `data/documents/` and run `python ingest.py`."
            )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "No retrieval results.",
                "images": [],
                "latex": [],
                "references": [],
                "turn": st.session_state.turn,
            }
        )
        st.stop()

    with st.chat_message("assistant"):
        st.subheader("Answer")
        answer_text, seen_img, latex_all = _render_simple_answer_tabs(
            prompt, hits, st.session_state.turn
        )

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
    st.info(
        "Ask a question below. Toggle **Multi-agent pipeline** in the sidebar for graph / flashcards, "
        "or disable it for a faster direct RAG answer."
    )
