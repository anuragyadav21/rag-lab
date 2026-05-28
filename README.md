# RAG Lab (multimodal)

Multimodal retrieval-augmented generation over lecture materials (**PDF**, **PPTX**, and plain text). The pipeline ingests documents into **Chroma** (local embeddings), exports **slide/page images** when possible, builds a lightweight **memory graph** for retrieval expansion, and answers questions via **OpenAI** (primary) or **Groq** (optional fallback) using **text** or **vision** models when images exist.

**Entry points:** `ingest.py` (offline indexing), `query.py` (CLI), `app.py` (Streamlit dashboard).

---

## Architecture overview

```mermaid
flowchart TB
  subgraph offline [Offline path]
    DOC[data/documents]
    ING[ingest.py]
    DL[document_loader]
    IE[image_extractor]
    ST[store.py]
    CH[(Chroma data/chroma_db)]
    IMG[data/slide_images]
    MG[data/memory_graph.json]
    DOC --> ING --> DL
    ING --> IE
    DL --> ST
    IE --> ST
    ST --> CH
    IE --> IMG
    ST --> MG
  end

  subgraph online [Online path]
    Q[User question]
    UI[app.py or query.py]
    RT[retrieval.py]
    AN[answer.py]
    LLM[OpenAI or Groq API]
    OUT[Answer plus citations]
    Q --> UI --> RT
    RT --> CH
    RT --> MG
    RT --> AN
    AN --> IMG
    AN --> LLM
    LLM --> OUT
    UI --> OUT
  end
```

| Layer | Responsibility |
|-------|----------------|
| **Ingest** | Parse files, chunk, embed, persist metadata and images |
| **Index** | Chroma persistent collection `rag_documents` (cosine HNSW) |
| **Retrieve** | Semantic search plus optional graph expansion |
| **Generate** | Structured answer from context; vision when slide images exist |
| **UI** | Streamlit tabs, reference popovers, sidebar study actions |

---

## Offline: data processing and indexing

Run from project root:

```bash
python ingest.py              # incremental: skip unchanged file hashes
python ingest.py --reset      # drop collection and re-index everything
```

### Ingest flow (detailed)

```mermaid
flowchart TD
  START([ingest.py]) --> SCAN[Scan data/documents recursively]
  SCAN --> FILTER[Keep supported suffixes only]
  FILTER --> HASH[SHA-256 per file]
  HASH --> SKIP{Same source and hash already in Chroma?}
  SKIP -->|yes incremental| NEXT[Next file]
  SKIP -->|no| DEL[Delete prior rows for source]
  DEL --> CLR[Clear old slide_images for file stem]

  DEL --> TYPE{File type}

  TYPE -->|pptx| PTXT[load_pptx_slides: one text blob per slide]
  PTXT --> PIMG[image_extractor: full slide PNG via LibreOffice if available, else stacked embedded pictures]
  PIMG --> PMETA[One Chroma row per slide with metadata]

  TYPE -->|pdf| PDF[extract_pdf_slide_images via PyMuPDF]
  PDF --> PDFOK{Page texts returned?}
  PDFOK -->|yes| PMETA
  PDFOK -->|no| PDFTXT[load_document plus chunk_text windows]
  PDFTXT --> TMETA[Rows without page images]

  TYPE -->|txt md docx png jpg| LOAD[load_document plus OCR if needed]
  LOAD --> SPLIT[chunk_text CHUNK_SIZE and CHUNK_OVERLAP]
  SPLIT --> TMETA

  PMETA --> ADD[collection.add batches of 64]
  TMETA --> ADD
  ADD --> NEXT
  NEXT --> MORE{More files?}
  MORE -->|yes| HASH
  MORE -->|no| GRAPH[Rebuild memory_graph.json from all chunks]
  GRAPH --> DONE([Return chunk count])
```

### Per-format behavior

| Format | Chunking | Images |
|--------|----------|--------|
| **PPTX** | One chunk per slide | `extract_pptx_full_slide_images` (LibreOffice `soffice`) when available; else `extract_pptx_slide_images` (stack embedded pictures per slide) |
| **PDF** | One chunk per page when PyMuPDF works | Full-page PNG per page under `data/slide_images/` |
| **PDF** (no PyMuPDF pages) | Sliding character windows | No images |
| **TXT, MD, DOCX, images** | `CHUNK_SIZE` / `CHUNK_OVERLAP` | OCR on images via `document_loader` |

### Chunk metadata (stored in Chroma)

Each indexed row carries:

| Field | Meaning |
|-------|---------|
| `source` | Path relative to `data/documents/` |
| `file_hash` | SHA-256 of source file (incremental skip) |
| `chunk_index` | Zero-based slide/page or text chunk index |
| `slide` | Human slide/page number (1-based) when applicable |
| `image_path` | Relative path under `data/slide_images/` or empty |
| `has_equation` | Heuristic flag from `text_has_equation_markers` |

**Embeddings:** Chroma `DefaultEmbeddingFunction` (local model bundled with Chroma). No OpenAI Embeddings API call during ingest.

### Memory graph (post-ingest)

After all files are indexed, `store.ingest_folder` loads every chunk from Chroma and calls `memory_graph.build_and_save_graph_from_collection_rows`:

1. **Tokenize** chunk text (stopwords removed).
2. **Concepts** = top frequent terms per chunk.
3. **Edges** = co-occurrence counts between concepts in the same chunk.
4. **Persist** to `data/memory_graph.json` (gitignored; regenerated on ingest).

At query time, `expand_hits_with_graph` adds up to **2** neighbor chunks that share concepts with the initial hits (used by Streamlit via `retrieve_hits`; CLI `query.py` uses raw `store.retrieve` without expansion).

---

## Online: retrieval through LLM to output

### Query flow (detailed)

```mermaid
sequenceDiagram
  participant U as User
  participant App as app.py or query.py
  participant Ret as retrieval.py
  participant Chroma as Chroma DB
  participant Graph as memory_graph.json
  participant Ans as answer.py
  participant API as OpenAI or Groq

  U->>App: question
  App->>Ret: retrieve_hits query k
  Ret->>Chroma: query query_texts n_results k
  Chroma-->>Ret: documents plus metadatas
  Ret->>Graph: expand_hits_with_graph max_extra 2
  Graph-->>Ret: extra concept-linked chunks
  Ret-->>App: hits text meta image_path latex_spans

  alt Streamlit
    App->>App: tabs Answer Diagrams Equations References
  end

  App->>Ans: synthesize_multimodal_answer
  Ans->>Ans: any image_path on disk?
  alt images present
    Ans->>API: vision_model plus base64 images max 4
  else text only
    Ans->>API: chat_model text context
  end
  API-->>Ans: completion
  Ans-->>App: structured markdown answer
  App-->>U: rendered answer and references
```

### Retrieval steps (`src/retrieval.py`)

1. **`store.retrieve(query, k)`** — Chroma cosine similarity; returns `(document_text, metadata)` tuples.
2. **`expand_hits_with_graph`** — Optional neighbors from `memory_graph.json` (Streamlit path only).
3. **Enrichment per hit:**
   - Resolve `image_path` to absolute `Path` (`resolve_stored_image_path`).
   - Set `has_equation` from metadata or heuristics.
   - Extract `latex_spans` for `st.latex` in the UI.

### LLM routing (`src/answer.py`)

```mermaid
flowchart LR
  Q[Question plus hits] --> IMG{Any stored image file?}
  IMG -->|yes| V[vision_model]
  IMG -->|no| T[chat_model]
  V --> API[OpenAI or Groq client]
  T --> API
  API --> OK{Success?}
  OK -->|vision error decommissioned or unsupported| FB[Fallback chat_model text only]
  OK -->|ok| OUT[Markdown answer]
  FB --> OUT
```

| Function | When | Model |
|----------|------|-------|
| `synthesize_multimodal_answer` | Main Q&A | `vision_model` if retrieved chunks have on-disk images; else `chat_model` |
| `explain_diagram_answer` | Per-slide Explain diagram button | `vision_model` with one image; text fallback on failure |
| `dashboard_generate` | Sidebar study notes, quiz, flashcards | `chat_model` only |

**Provider selection** (`src/config.py`):

- If `OPENAI_API_KEY` is set → OpenAI client (default when `OPENAI_REQUIRED=1`).
- Else if `OPENAI_REQUIRED=0` and `GROQ_API_KEY` → Groq client.
- System prompt (`RICH_SYSTEM`) asks for sections: Direct Answer, Key Concepts, Equations, Diagram interpretation, Takeaways.

**Vision messages** (`src/multimodal_prompt.py`): slide text blocks plus up to **4** base64-encoded PNG/JPEG attachments per request.

### CLI vs Streamlit

| Step | `query.py` | `app.py` |
|------|------------|----------|
| Retrieval | `store.retrieve` (no graph expansion) | `retrieve_hits` (with graph expansion) |
| LLM | `synthesize_multimodal_answer` | Same |
| Output | Plain stdout | Tabs, popover references, chat history, sidebar actions |

**Sidebar actions** (`src/dashboard_actions.py`): reuse `last_hits` from the latest chat turn — study notes, lecture summary, flashcards, quiz, explain slide by number.

---

## Repository layout

| Path | Role |
|------|------|
| `ingest.py` | CLI wrapper for `store.ingest_folder` |
| `query.py` | CLI: retrieve and optional LLM answer |
| `app.py` | Streamlit dashboard |
| `data/documents/` | Source files to index |
| `data/chroma_db/` | Persistent Chroma store (**gitignored**) |
| `data/slide_images/` | Exported slide/page PNGs |
| `data/memory_graph.json` | Concept graph (**gitignored**, rebuilt on ingest) |
| `src/config.py` | Paths, env, model names, `active_provider()` |
| `src/document_loader.py` | Text extraction, PPTX slides, OCR |
| `src/image_extractor.py` | PPTX/PDF image export |
| `src/splitter.py` | Character chunks for non-slide files |
| `src/store.py` | Chroma ingest, `retrieve`, graph rebuild hook |
| `src/memory_graph.py` | Build, save, expand retrieval |
| `src/retrieval.py` | `retrieve_hits`, context packing for dashboard |
| `src/multimodal_prompt.py` | Equation heuristics, vision message builders |
| `src/answer.py` | LLM synthesis and diagram explain |
| `src/dashboard_actions.py` | Preset prompts for sidebar tools |
| `extras/` | Optional homework, portfolio, dev scripts (**gitignored**) |

---

## Setup

```bash
cd "RAG Lab"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set OPENAI_API_KEY (required when OPENAI_REQUIRED=1)
# macOS OCR: brew install tesseract
# Best PPTX slide renders: install LibreOffice (soffice on PATH)
```

## Usage

```bash
python ingest.py --reset
python query.py "What is association rule mining?" -k 5
python query.py "Your question" --no-llm    # retrieval only
streamlit run app.py
python extras/visualize_embeddings.py         # optional PCA of Chroma vectors
```

---

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENAI_API_KEY` | — | Primary LLM provider |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Text completions |
| `OPENAI_VISION_MODEL` | `gpt-4o` | Multimodal completions when images attached |
| `OPENAI_REQUIRED` | `1` | When `1`, Groq is not used unless OpenAI key missing and you set `0` |
| `GROQ_API_KEY` | — | Fallback when OpenAI not required and key absent |
| `GROQ_CHAT_MODEL` | `llama-3.3-70b-versatile` | Groq text model |
| `GROQ_VISION_MODEL` | `meta-llama/llama-4-scout-17b-16e-instruct` | Groq vision model |
| `CHUNK_SIZE` | `800` | Character window for non-slide files |
| `CHUNK_OVERLAP` | `100` | Overlap between windows |

---

## Operational notes

- **Re-ingest after logic changes:** `python ingest.py --reset` keeps Chroma, `slide_images/`, and `memory_graph.json` aligned.
- **Incremental ingest:** unchanged `source` + `file_hash` pairs are skipped; changed files replace their Chroma rows and slide images for that stem.
- **PPTX diagrams:** native PowerPoint shapes (not pasted images) may not export; export slides as PDF or paste diagrams as images.
- **Equations:** detection uses `$...$`, `$$...$$`, and common LaTeX commands; Streamlit renders spans via `st.latex`.
- **Empty slide text:** if a slide has an image but no text, a placeholder chunk is stored so retrieval can still attach the image.

---

## End-to-end summary

```text
OFFLINE
  data/documents
    -> parse text (and OCR) + export slide/page images
    -> chunk (per slide/page or sliding windows)
    -> embed with Chroma default embedder
    -> write metadata + image_path
    -> rebuild memory_graph.json

ONLINE
  user question
    -> embed query and search Chroma (top-k)
    -> optional graph expansion (Streamlit)
    -> build text context and attach slide PNGs if present
    -> OpenAI or Groq chat or vision API
    -> structured answer + UI references / diagrams / LaTeX
```
