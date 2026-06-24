"""Retrieval: entity filtering, dense / hybrid (dense+BM25+RRF) ranking, and an
optional cross-encoder reranker.

Entity filters are the project's analogue of *ACL-at-retrieval-time* — the most
commonly forgotten requirement in production RAG. A chunk qualifies if it
mentions at least one of the requested entities (flattened across Person /
Location / Year). Filtering happens *before* ranking so we always rank within the
eligible pool and never silently ignore a hard constraint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .index import Index, tokenize

Filters = Optional[dict[str, list[str]]]


@dataclass
class Retrieved:
    chunk_id: str
    page: str
    section: str
    url: str
    text: str
    score: float


def passes_filters(text: str, filters: Filters) -> bool:
    """True if text contains at least one entity from any filter key.

    Substring match is intentionally simple and explainable. The README lists
    its failure modes (type confusion, word boundaries, aliases) and the upgrade
    path: NER or LLM tagging at index time, stored as typed metadata.
    """
    if not filters:
        return True
    entities = [e for values in filters.values() for e in values]
    if not entities:
        return True
    low = text.lower()
    return any(e.lower() in low for e in entities)


def _rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion over several ranked lists of doc indices.

    RRF needs no score calibration — BM25 scores and cosine similarities live on
    incomparable scales, so we fuse *ranks*, not raw scores.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def retrieve(
    query: str,
    index: Index,
    query_vec: np.ndarray | None = None,
    filters: Filters = None,
    k: int = 5,
    mode: str = "hybrid",                # "dense" | "bm25" | "hybrid"
    candidate_pool: int = 50,
    sim_threshold: float = 0.15,
    reranker=None,                       # optional CrossEncoderReranker-like object
) -> list[Retrieved]:
    """Return up to k chunks: filter -> rank -> (optional) rerank -> threshold."""
    eligible = [i for i, c in enumerate(index.chunks) if passes_filters(c.text, filters)]
    if not eligible:
        return []

    if mode in ("dense", "hybrid") and (query_vec is None or index.dense is None):
        if mode == "dense":
            raise RuntimeError("dense retrieval needs embeddings; pass query_vec / build index online")
        mode = "bm25"  # graceful offline fallback

    # Score each retriever once over the eligible pool (no recomputation later).
    rankings: list[list[int]] = []
    dense_sim: dict[int, float] = {}
    bm25_score: dict[int, float] = {}

    if mode in ("dense", "hybrid"):
        sims = index.dense[eligible] @ query_vec
        dense_sim = {eligible[j]: float(sims[j]) for j in range(len(eligible))}
        order = np.argsort(-sims)
        rankings.append([eligible[j] for j in order[:candidate_pool]])

    if mode in ("bm25", "hybrid"):
        bm = index.bm25.scores(query)
        bm25_score = {i: float(bm[i]) for i in eligible}
        order = sorted(eligible, key=lambda i: -bm25_score[i])
        rankings.append(order[:candidate_pool])

    if mode == "hybrid":
        fused = _rrf(rankings)
        ranked = sorted(fused, key=lambda i: -fused[i])[:candidate_pool]
    else:
        ranked = rankings[0][:candidate_pool]

    if reranker is not None and ranked:
        ranked = reranker.rerank(query, [index.chunks[i] for i in ranked], ranked)

    def score_of(i: int) -> float:
        if mode == "bm25":
            return bm25_score.get(i, 0.0)
        return dense_sim.get(i, 0.0)

    results: list[Retrieved] = []
    for i in ranked:
        # The similarity threshold is an abstention signal for dense/hybrid
        # retrieval; it does not apply to BM25 (raw scores aren't bounded) or
        # when a reranker has already decided ordering.
        if (mode in ("dense", "hybrid") and reranker is None
                and dense_sim.get(i, 1.0) < sim_threshold):
            continue
        c = index.chunks[i]
        results.append(Retrieved(c.chunk_id, c.page, c.section, c.url, c.text,
                                 round(score_of(i), 4)))
        if len(results) >= k:
            break
    return results


class CrossEncoderReranker:
    """Optional cross-encoder reranker. Real but lazy-loaded: importing
    sentence-transformers is heavy, so we only load on first use. Swap the model
    name for any HF cross-encoder. If the dependency is absent the caller can
    simply pass reranker=None and rely on hybrid+RRF.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query, chunks, indices):
        pairs = [(query, c.text) for c in chunks]
        scores = self.model.predict(pairs)
        order = np.argsort(-np.asarray(scores))
        return [indices[j] for j in order]
