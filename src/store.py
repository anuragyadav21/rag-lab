import hashlib

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from . import config

_default_ef = None

_SUPPORTED_SUFFIXES = {
    ".txt",
    ".md",
    ".markdown",
    ".pdf",
    ".docx",
    ".pptx",
    ".png",
    ".jpg",
    ".jpeg",
}


def _embedding_fn():
    global _default_ef
    if _default_ef is None:
        _default_ef = embedding_functions.DefaultEmbeddingFunction()
    return _default_ef


def get_collection(reset: bool = False):
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    if reset:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=_embedding_fn(),
    )


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _file_version_indexed(collection, rel: str, file_hash: str) -> bool:
    r = collection.get(
        where={"$and": [{"source": rel}, {"file_hash": file_hash}]},
        limit=1,
    )
    return bool(r.get("ids"))


def _meta_chroma(meta: dict) -> dict:
    """Chroma-friendly metadata (no None values)."""
    out = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, bool):
            out[k] = v
        elif isinstance(v, (int, float)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def ingest_folder(docs_dir=None, reset: bool = False) -> int:
    from .document_loader import load_document, load_pptx_slides
    from .image_extractor import (
        clear_stored_images_for_stem,
        extract_pdf_slide_images,
        extract_pptx_full_slide_images,
        extract_pptx_slide_images,
        sanitize_stem,
    )
    from .multimodal_prompt import text_has_equation_markers
    from .splitter import chunk_text

    docs_dir = docs_dir or config.DOCS_DIR
    config.SLIDE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    paths = sorted(
        p
        for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
    )
    if not paths:
        return 0

    print(f"Found {len(paths)} file(s) under {docs_dir} (supported types only).")

    collection = get_collection(reset=reset)
    incremental = not reset

    total_added = 0

    for path in paths:
        rel = str(path.relative_to(docs_dir))
        suffix = path.suffix.lower()
        stem = sanitize_stem(rel)

        try:
            file_hash = _sha256_file(path)
        except OSError as e:
            print(f"Skip {path}: {e}")
            continue

        if incremental and _file_version_indexed(collection, rel, file_hash):
            print(f"Skipping already indexed: {rel}")
            continue

        try:
            collection.delete(where={"source": rel})
        except Exception:
            pass
        clear_stored_images_for_stem(config.SLIDE_IMAGES_DIR, stem)

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        if suffix == ".pptx":
            try:
                slides = load_pptx_slides(path)
                full_rels = extract_pptx_full_slide_images(
                    path, config.SLIDE_IMAGES_DIR, stem
                )
                if full_rels is not None and any(r for r in full_rels if r):
                    img_rels = list(full_rels)
                else:
                    img_rels = extract_pptx_slide_images(
                        path, config.SLIDE_IMAGES_DIR, stem
                    )
                while len(img_rels) < len(slides):
                    img_rels.append(None)
                img_rels = img_rels[: len(slides)]
            except Exception as e:
                print(f"Skip {path}: {e}")
                continue

            for slide_idx, slide_text in enumerate(slides):
                chunk = slide_text.strip()
                img_rel = (
                    img_rels[slide_idx]
                    if slide_idx < len(img_rels)
                    else None
                )
                if not chunk:
                    if img_rel:
                        chunk = (
                            f"[Slide {slide_idx + 1} — visual content; "
                            "see slide image preview.]"
                        )
                    else:
                        continue

                ids.append(f"{file_hash}_{slide_idx}")
                documents.append(chunk)
                metadatas.append(
                    _meta_chroma(
                        {
                            "source": rel,
                            "file_hash": file_hash,
                            "chunk_index": slide_idx,
                            "slide": slide_idx + 1,
                            "image_path": img_rel or "",
                            "has_equation": text_has_equation_markers(chunk),
                        }
                    )
                )

        elif suffix == ".pdf":
            page_paths, page_texts = extract_pdf_slide_images(
                path, config.SLIDE_IMAGES_DIR, stem
            )
            if page_texts:
                for i, txt in enumerate(page_texts):
                    img_rel = (
                        page_paths[i] if i < len(page_paths) else None
                    )
                    chunk = (txt or "").strip()
                    if not chunk:
                        if img_rel:
                            chunk = (
                                f"[Slide {i + 1} — visual content; "
                                "see slide image preview.]"
                            )
                        else:
                            continue
                    ids.append(f"{file_hash}_p{i}")
                    documents.append(chunk)
                    metadatas.append(
                        _meta_chroma(
                            {
                                "source": rel,
                                "file_hash": file_hash,
                                "chunk_index": i,
                                "slide": i + 1,
                                "image_path": img_rel or "",
                                "has_equation": text_has_equation_markers(chunk),
                            }
                        )
                    )
            else:
                if ".pptx" in path.name.lower():
                    print(
                        f"Note: {rel} — .pptx.pdf ingested as PDF; "
                        "install PyMuPDF for page images, or use native .pptx."
                    )
                try:
                    full_text = load_document(path)
                except Exception as e:
                    print(f"Skip {path}: {e}")
                    continue
                if not full_text or not str(full_text).strip():
                    print(f"Skipped (no extractable text): {rel}")
                    continue
                for i, chunk in enumerate(
                    chunk_text(full_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
                ):
                    ids.append(f"{file_hash}_{i}")
                    documents.append(chunk)
                    metadatas.append(
                        _meta_chroma(
                            {
                                "source": rel,
                                "file_hash": file_hash,
                                "chunk_index": i,
                                "image_path": "",
                                "has_equation": text_has_equation_markers(chunk),
                            }
                        )
                    )

        else:
            try:
                full_text = load_document(path)
            except Exception as e:
                print(f"Skip {path}: {e}")
                continue
            if not full_text or not str(full_text).strip():
                print(f"Skipped (no extractable text): {rel}")
                continue

            for i, chunk in enumerate(
                chunk_text(full_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
            ):
                ids.append(f"{file_hash}_{i}")
                documents.append(chunk)
                metadatas.append(
                    _meta_chroma(
                        {
                            "source": rel,
                            "file_hash": file_hash,
                            "chunk_index": i,
                            "image_path": "",
                            "has_equation": text_has_equation_markers(chunk),
                        }
                    )
                )

        if not documents:
            if suffix == ".pptx":
                print(f"Skipped (no text or images on any slide?): {rel}")
            elif suffix == ".pdf":
                print(f"Skipped (no indexable PDF content): {rel}")
            else:
                print(f"Skipped (no chunks after splitting): {rel}")
            continue

        batch = 64
        for start in range(0, len(documents), batch):
            end = min(start + batch, len(documents))
            collection.add(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )
        total_added += len(documents)
        print(f"Indexed: {rel}")

    # Rebuild lightweight memory graph from persisted collection rows.
    try:
        from .memory_graph import build_and_save_graph_from_collection_rows

        all_rows = collection.get(include=["documents", "metadatas"])
        docs_all = all_rows.get("documents") or []
        metas_all = all_rows.get("metadatas") or []
        rows = [
            {"text": d or "", "meta": m or {}}
            for d, m in zip(docs_all, metas_all)
            if d is not None
        ]
        build_and_save_graph_from_collection_rows(rows)
        print(f"Memory graph updated from {len(rows)} chunks.")
    except Exception as e:
        print(f"Warning: could not build memory graph: {e}")

    return total_added


def retrieve(query: str, k: int = 5) -> list[tuple[str, dict]]:
    collection = get_collection()
    res = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    out: list[tuple[str, dict]] = []
    for d, m in zip(docs, metas):
        if d is not None:
            out.append((d, m or {}))
    return out
