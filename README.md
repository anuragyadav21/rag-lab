# RAG Lab (multimodal)

Ingest **PDF / PPTX** (and other formats) into **Chroma** with **per-slide or per-page chunks**, optional **slide/page preview images** under `data/slide_images/`, and metadata (`source`, `slide`, `image_path`, `has_equation`). Query via **CLI** or **Streamlit**; answers use **OpenAI** text or **vision** when images exist.

## Flow

```text
documents → document_loader (text) + image_extractor (figures / PDF pages)
         → one chunk per PPTX slide or PDF page (when PyMuPDF available)
         → Chroma embeddings + metadata
         → retrieve(query) → top-k text + image paths → LLM (vision if images)
```

## Setup

```bash
cd "RAG Lab"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# macOS OCR: brew install tesseract
```

## Usage

```bash
python ingest.py --reset          # index data/documents + write slide_images/*
python query.py "Your question"   # CLI; uses vision if retrieved chunks have images
streamlit run app.py              # chat UI: sources, slide previews, LaTeX, answer
python visualize_embeddings.py    # PCA plot of Chroma embeddings
```

## Layout

| Path | Role |
|------|------|
| `data/documents/` | Input files |
| `data/chroma_db/` | Vector index |
| `data/slide_images/` | Exported slide/page PNGs |
| `src/document_loader.py` | Text + inline OCR |
| `src/image_extractor.py` | PPTX picture export, PDF page renders (PyMuPDF) |
| `src/splitter.py` | Character chunks for non-slide files |
| `src/store.py` | Chroma ingest + `retrieve` |
| `src/retrieval.py` | Rich hits for UI (paths, equation flags, LaTeX spans) |
| `src/multimodal_prompt.py` | Vision prompts + equation heuristics |
| `src/answer.py` | OpenAI text + multimodal |
| `app.py` | Streamlit dashboard |

## Env

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required for answers |
| `OPENAI_CHAT_MODEL` | Text-only fallback |
| `OPENAI_VISION_MODEL` | When images are attached (e.g. `gpt-4o-mini`, `gpt-4o`) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Non–slide/page files only |

## Notes

- **PPTX**: one vector chunk per slide. **All embedded pictures on that slide are stacked** into one PNG (`data/slide_images/…_slideN.png`) so multi-part diagrams are more likely to appear. Native PowerPoint shapes (not pasted images) still won’t export—re-save as images or export PDF.
- **PDF**: with **PyMuPDF**, one chunk per page + full-page PNG; without it, sliding text windows only (no page images).
- After changing extraction logic, run **`python ingest.py --reset`** so Chroma metadata and `slide_images/` stay in sync.
- **Equations**: `has_equation` uses simple heuristics (`$...$`, `\frac`, etc.). Streamlit can call `st.latex` on extracted `$...$` spans.
- Re-ingesting a file clears its old rows in Chroma and matching files in `data/slide_images/`.
