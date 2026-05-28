# RAG Lab

## Multimodal Retrieval-Augmented Generation with Chroma, Groq LLMs, and a Multi-Agent Orchestrator

*Technical documentation (Markdown edition; LaTeX source: [`RAG_LAB_MANUAL.tex`](./RAG_LAB_MANUAL.tex))*

---

## Abstract

This document describes **RAG Lab**, a Python application that ingests lecture-style documents (PDF, PowerPoint, text, and more), indexes them in a **Chroma** vector database with rich metadata (including slide numbers and paths to rendered slide images), and answers questions through a **multi-agent pipeline** orchestrated in code. The primary user interface is a **Streamlit** dashboard that renders structured outputs: summaries, key concepts, equations, concept graphs, slide images, flashcards, and exam-style questions. Language model calls use the **Groq** API with configurable text and vision models.

---

## Table of contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [High-level architecture](#2-high-level-architecture)
3. [Ingestion pipeline](#3-ingestion-pipeline)
4. [Retrieval](#4-retrieval)
5. [Multi-agent orchestration](#5-multi-agent-orchestration)
6. [Token-efficient context compression](#6-token-efficient-context-compression)
7. [Language models (Groq)](#7-language-models-groq)
8. [Streamlit dashboard (`app.py`)](#8-streamlit-dashboard-apppy)
9. [Command-line query](#9-command-line-query)
10. [Project layout (selected paths)](#10-project-layout-selected-paths)
11. [Dependencies](#11-dependencies)
12. [Building the PDF manual from Python](#12-building-the-pdf-manual-from-python)
13. [Security and privacy notes](#13-security-and-privacy-notes)
14. [Summary](#14-summary)

---

## 1. Purpose and scope

### 1.1 What the project is

RAG Lab is a *knowledge assistant* prototype aimed at course materials. It combines:

- **Semantic search** over ingested chunks (embeddings in Chroma).
- **Multimodal context**: when available, slide or page images are linked to chunks and can be analyzed with a vision-capable model.
- **Token-efficient preprocessing**: retrieved text is deduplicated and compressed into a small JSON-like structure before being sent to the main reasoning model.
- **Multi-agent workflow** (implemented as modular Python agents plus a central orchestrator): planning, retrieval, vision, graph construction, learning artifacts, and final synthesis.

### 1.2 What this manual is not

It does not replace vendor documentation for Chroma, Streamlit, Groq, or LaTeX distributions. It focuses on *this repository’s* data flow and modules.

---

## 2. High-level architecture

### 2.1 End-to-end flow

The diagram below matches the conceptual pipeline in the LaTeX/TikZ figure: ingest writes Chroma and optional PNGs; the orchestrator reads Chroma and the filesystem; the dashboard displays structured results.

```mermaid
flowchart TB
  docs["Documents<br/>data/documents/"]
  ingest["Ingestion<br/>ingest.py, store.py"]
  chroma["Vector store<br/>data/chroma_db/"]
  img["Slide images<br/>data/slide_images/"]
  orch["Orchestrator<br/>orchestrator.py"]
  ui["Streamlit UI<br/>app.py"]
  docs --> ingest
  ingest --> chroma
  ingest --> img
  chroma --> orch
  img --> orch
  orch --> ui
```

### 2.2 Knowledge and storage layers

| Layer | Description |
|--------|-------------|
| **vector_store** | Persistent Chroma collection under `data/chroma_db/`. Each record stores document text, embedding, and metadata (e.g. `source`, `slide`, `image_path`, `has_equation`). |
| **image_index** | Logical index built at runtime from files matching `*_slideN.png` under `data/slide_images/` (see `src/image_index.py`). Used for slide-number lookups. |
| **concept_graph** | A directed graph built in memory with **NetworkX** from compressed key concepts (see `src/knowledge_graph.py` and the graph agent). It is not persisted as a separate database file by default. |

---

## 3. Ingestion pipeline

### 3.1 Entry point

`python ingest.py [--reset] [--docs PATH]` calls `src.store.ingest_folder`. The `--reset` flag drops the Chroma collection before re-indexing.

### 3.2 Supported formats

The ingestor accepts common suffixes including `.txt`, `.md`, `.pdf`, `.docx`, `.pptx`, and raster images (with OCR where configured). Unsupported or empty files may be skipped with a console message.

### 3.3 Chunking strategy

- **PDF**: With PyMuPDF, each page can become one chunk with a matching full-page render saved as `{stem}_slide{n}.png`.
- **PPTX**: One chunk per slide when possible; slide images may come from LibreOffice PDF export plus rendering, or from stacked embedded pictures as a fallback.
- **Other text**: Character-based chunking via the splitter with configurable size and overlap.

### 3.4 Metadata stored in Chroma

Metadata is normalized for Chroma (string-friendly). Important keys include:

- `source` — relative path or filename of the originating file.
- `slide` — 1-based slide or page index when applicable.
- `image_path` — project-relative path to a PNG under `data/slide_images/`, if generated.
- `has_equation` — heuristic flag from text markers (e.g. dollar-math, LaTeX-like tokens).

**Ingestion and Chroma storage are intentionally preserved** by the multi-agent layer: agents only *read* from Chroma and the filesystem unless you extend the code.

---

## 4. Retrieval

### 4.1 Chroma query

`src.store.retrieve(query, k)` runs embedding similarity search and returns a list of `(document_text, metadata)` pairs.

### 4.2 Rich hits for the UI

`src.retrieval.retrieve_hits` wraps raw retrieval and adds:

- Resolved absolute paths for stored images when `image_path` is set.
- Parsed slide numbers, equation heuristics, and inline `$...$` spans for optional `st.latex` rendering.

---

## 5. Multi-agent orchestration

### 5.1 Orchestrator

`src.orchestrator.run_pipeline(user_query, k)` is the main entry point used by the Streamlit app. It:

1. Runs the **planner** (Groq JSON plan, with a safe default tool list if the planner fails).
2. Runs the **retrieval agent** (Chroma, top-*k* hits).
3. Builds a **compressed context** (dedupe, top chunks, compact JSON, ≈300-token budget heuristic).
4. Resolves **slide images** from hit metadata and optional explicit slide hints parsed from the query.
5. Optionally runs **vision analysis** (structured JSON: diagram components, equations, relationships) and, if planned, **explain_diagram** narrative text.
6. Optionally builds a **concept graph** (NetworkX → JSON nodes/edges).
7. Optionally runs **learning tools** (flashcards, exam questions) grounded on the compressed snippet.
8. Calls the **synthesizer** to produce a unified structured response (summary, lists, graph, images manifest, learning text).

Each step is wrapped so that failures degrade gracefully: the pipeline still returns a JSON-serializable dict with partial fields and error notes in `metadata`.

### 5.2 Agents (modules under `src/agents/`)

| Module | Role |
|--------|------|
| `planner_agent.py` | Proposes an ordered list of tool names and optional `slide_hint` from the user query. |
| `retrieval_agent.py` | Thin wrapper over `retrieve_hits`. |
| `vision_agent.py` | Vision model call requesting structured JSON about the slide image. |
| `graph_agent.py` | Builds NetworkX graph from compressed concepts. |
| `learning_agent.py` | Invokes flashcard and exam generators via tools. |
| `synthesizer_agent.py` | Merges signals into the dashboard schema and may call Groq for a final JSON-shaped synthesis. |

### 5.3 Tools (`src/tools.py`)

- `search_documents(query, k)` — Chroma retrieval.
- `compress_context(chunks)` — Uses `src/context_compressor.py`.
- `get_slide_image(slide_number)` — Filesystem index under `data/slide_images/`.
- `explain_diagram(image_path, slide_text)` — Groq vision + text.
- `build_concept_graph(context)` — NetworkX export.
- `generate_flashcards(topic, snippet)` / `generate_exam_questions(...)` — Groq text generation.

---

## 6. Token-efficient context compression

Before heavy LLM calls, `context_compressor`:

1. Keeps the **top three** chunk texts (after deduplication by a fingerprint of normalized text).
2. Extracts **key concepts** with lightweight heuristics (capitalized phrases, salient tokens).
3. Emits a small dictionary: `topic`, `methods`, `output`, `key_concepts`, `snippet`.
4. Trims fields until an approximate token count of the JSON (heuristic: characters ÷ 4) is around **300 tokens** or below.

This reduces prompt size while preserving enough signal for the planner, graph builder, and synthesizer.

---

## 7. Language models (Groq)

### 7.1 Configuration

Environment variables (see `.env.example`):

```ini
GROQ_API_KEY=...
GROQ_CHAT_MODEL=llama-3.3-70b-versatile
GROQ_VISION_MODEL=meta-llama/llama-4-scout-17b-16e-instruct
```

### 7.2 Behavior

- **Text** tasks (synthesis, flashcards, planner) use `GROQ_CHAT_MODEL`.
- **Vision** tasks use `GROQ_VISION_MODEL`. If a vision model is decommissioned or unavailable, diagram-related code paths may fall back to text-only explanations where implemented.

---

## 8. Streamlit dashboard (`app.py`)

### 8.1 Chat flow

On each user message, the app runs `run_pipeline`, stores the structured result on the assistant message, and calls `st.rerun()` so the conversation renders from session state.

### 8.2 Rendered outputs

- **Summary** and bullet lists (`key_concepts`, `relationships`, `insights`).
- **Equations** via `st.latex` when enabled in the sidebar.
- **Concept graph** via NetworkX layout and Matplotlib (`st.pyplot`).
- **Slide images** from the manifest; optional per-image “Explain diagram” using Groq.
- **Flashcards** and **exam questions** in expanders.
- **Retrieved chunk previews** (sources) and a **structured JSON** expander (with large non-serializable fields stripped).

### 8.3 Launcher

The script can re-invoke itself under Streamlit when run as `python app.py` if a local `.venv` Streamlit binary exists.

---

## 9. Command-line query

`python query.py "Your question"` retrieves context and, if `GROQ_API_KEY` is set, calls the multimodal answer path. Use `--no-llm` to print chunks only.

---

## 10. Project layout (selected paths)

| Path | Description |
|------|-------------|
| `ingest.py` | CLI ingestion into Chroma. |
| `query.py` | CLI querying. |
| `app.py` | Streamlit dashboard. |
| `src/store.py` | Chroma collection, `ingest_folder`, `retrieve`. |
| `src/retrieval.py` | `retrieve_hits` for UI and agents. |
| `src/document_loader.py` | Text extraction (and PDF/PPTX helpers). |
| `src/image_extractor.py` | PDF page renders; PPTX image export / optional LibreOffice path. |
| `src/orchestrator.py` | Multi-agent pipeline. |
| `src/tools.py` | Tool implementations. |
| `src/context_compressor.py` | Compact context JSON. |
| `src/knowledge_graph.py` | NetworkX graph helpers. |
| `src/image_index.py` | Slide PNG index. |
| `src/agents/*.py` | Planner, retrieval, vision, graph, learning, synthesizer. |
| `data/documents/` | Input documents (often gitignored except placeholders). |
| `data/chroma_db/` | Persistent vector index (typically gitignored). |
| `data/slide_images/` | Rendered slide PNGs (often gitignored). |

---

## 11. Dependencies

Python packages are listed in `requirements.txt`. Notable entries include: `chromadb`, `groq`, `streamlit`, `pymupdf`, `python-pptx`, `Pillow`, `networkx`, `matplotlib`, `scikit-learn`, and document libraries (`pypdf`, `python-docx`, etc.).

Optional system tools: **Tesseract** for OCR; **LibreOffice** (`soffice`) for full-slide PPTX rendering when available.

---

## 12. Building the PDF manual from Python

A helper script is provided at `docs/build_manual_pdf.py`. It attempts, in order:

1. **Tectonic** (`tectonic`) — single-shot compilation, may fetch packages.
2. **pdfLaTeX** (`pdflatex`) — usually run twice for stable references.

**Prerequisite:** a LaTeX engine must be installed on your system (e.g. MacTeX, TeX Live, or Tectonic). Python alone does not ship `pdflatex`.

```bash
cd "RAG Lab"
python docs/build_manual_pdf.py
```

Output: `docs/RAG_LAB_MANUAL.pdf`.

---

## 13. Security and privacy notes

- Never commit `.env` or live API keys; use `.env.example` as a template.
- Lecture PDFs may be copyright-restricted; repository defaults often exclude `data/documents/*` from version control.

---

## 14. Summary

RAG Lab ingests multimodal course materials into **Chroma**, links **slide images** on disk, and serves a **Streamlit** experience powered by a **Groq**-backed **multi-agent orchestrator**. Retrieval is grounded in the vector store; reasoning is structured, token-aware, and designed to fail safely with partial JSON outputs when individual agents or models error.
