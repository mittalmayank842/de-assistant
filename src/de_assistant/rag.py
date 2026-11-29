"""RAG over the pipeline documentation.

Backends: Azure AI Search (hybrid BM25 + vector, Azure OpenAI embeddings) when configured,
otherwise local MiniLM embeddings (ONNX Runtime) in ChromaDB.

Docs are split on their markdown headings so each chunk is one self-contained section
(a rule, a table, a runbook entry) instead of an arbitrary character window.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from . import azure_ai, config

COLLECTION = "pipeline_docs"


def chunk_markdown(text: str, source: str) -> list[dict]:
    chunks, title, doc_title, buf = [], "", "", []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            heading = f"{doc_title} > {title}" if title and title != doc_title else doc_title
            chunks.append({"id": f"{source}#{len(chunks)}", "text": f"{heading}\n{body}",
                           "source": source, "section": title or doc_title})

    for line in text.splitlines():
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            flush()
            buf = []
            if len(m.group(1)) == 1:
                doc_title = title = m.group(2).strip()
            else:
                title = m.group(2).strip()
        else:
            buf.append(line)
    flush()
    return chunks


@lru_cache(maxsize=1)
def embedder():
    """all-MiniLM-L6-v2 on ONNX Runtime (shipped with ChromaDB). It gives the same vectors as the
    sentence-transformers model (cosine 1.000000 on every doc chunk and router example) without loading
    PyTorch, which keeps the API inside a 512 MB AWS Lambda."""
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
    model = ONNXMiniLM_L6_V2()
    if config.ONNX_MODEL_DIR:  # baked into the Lambda image; otherwise ChromaDB downloads it once to ~/.cache
        model.DOWNLOAD_PATH = Path(config.ONNX_MODEL_DIR)
    return model


def embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in embedder()(texts)]


@lru_cache(maxsize=1)
def collection():
    import chromadb  # only the local backend needs it
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def load_chunks() -> list[dict]:
    return [c for p in sorted(config.DOCS.glob("*.md")) for c in chunk_markdown(p.read_text(), p.name)]


def build_index() -> int:
    chunks = load_chunks()
    if azure_ai.search_enabled():
        return azure_ai.build_index(chunks)
    col = collection()
    existing = col.get()["ids"]
    if existing:
        col.delete(ids=existing)
    col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
            embeddings=embed([c["text"] for c in chunks]),
            metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks])
    return len(chunks)


def search(query: str, k: int = 4) -> list[dict]:
    if azure_ai.search_enabled():
        if azure_ai.index_count() == 0:
            build_index()
        return azure_ai.search(query, k)
    col = collection()
    if col.count() == 0:
        build_index()
    res = col.query(query_embeddings=embed([query]), n_results=k)
    return [{"text": d, "source": m["source"], "section": m["section"], "score": round(1 - dist, 3)}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
