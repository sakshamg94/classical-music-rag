"""Embedding client: batched, L2-normalized, content-hash cached.

Why these three properties matter:
  * **Batched** — embedding APIs accept many inputs per call; batching under the
    provider's input limit cuts cost and latency versus one call per chunk.
  * **Normalized** — we L2-normalize once at write time so cosine similarity at
    query time is a single dot product (a matrix-vector multiply over the index).
  * **Cached** — embeddings are keyed by a hash of the text, so re-running never
    re-embeds unchanged content. This is the cheap stand-in for the incremental
    re-indexing a production system would do off content hashes / revision IDs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .config import Settings

CACHE_DIR = Path(os.getenv("RAG_CACHE_DIR", ".rag_cache"))


def _key(text: str, model: str) -> str:
    return hashlib.sha256(f"{model}::{text}".encode()).hexdigest()


def _client(settings: Settings):
    from openai import OpenAI  # imported lazily so the repo loads without the dep
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url)


def embed_texts(texts: list[str], settings: Settings, batch_size: int = 90) -> np.ndarray:
    """Return an (n, d) float32 matrix of L2-normalized embeddings.

    Uses an on-disk cache; only cache-miss texts hit the API. Requires
    credentials (raises if absent) — callers that must run offline should use a
    prebuilt index instead.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    if not settings.has_credentials:
        raise RuntimeError(
            "embed_texts needs RAG_API_KEY. Run the offline demo/eval on the "
            "cached sample index instead, or set credentials in .env."
        )

    CACHE_DIR.mkdir(exist_ok=True)
    extra_headers = json.loads(settings.extra_headers_json or "{}")

    vectors: dict[int, np.ndarray] = {}
    missing: list[tuple[int, str]] = []
    for i, text in enumerate(texts):
        cache_file = CACHE_DIR / f"{_key(text, settings.embed_model)}.npy"
        if cache_file.exists():
            vectors[i] = np.load(cache_file)
        else:
            missing.append((i, text))

    client = _client(settings) if missing else None
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        resp = client.embeddings.create(
            input=[t for _, t in batch],
            model=settings.embed_model,
            encoding_format="float",
            extra_headers=extra_headers,
        )
        for (idx, text), item in zip(batch, resp.data):
            vec = np.asarray(item.embedding, dtype=np.float32)
            vectors[idx] = vec
            np.save(CACHE_DIR / f"{_key(text, settings.embed_model)}.npy", vec)

    matrix = np.vstack([vectors[i] for i in range(len(texts))]).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    return matrix
