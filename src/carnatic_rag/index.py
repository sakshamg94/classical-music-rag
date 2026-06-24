"""In-memory indexes: a dense vector matrix and a BM25 lexical index.

At this corpus size (tens of pages) brute-force exact search is the correct
choice — a dot product over a few hundred vectors is sub-millisecond. The README
documents when you'd graduate to an ANN index (HNSW/IVF) or a vector DB; doing it
here would be over-engineering, and proportionality is itself a signal.

We keep a BM25 index alongside the dense one so the system can do hybrid
retrieval: dense catches paraphrases, BM25 catches exact tokens (a raga name, a
year, a proper noun) that embeddings sometimes blur.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .ingest import Chunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Minimal Okapi BM25. Implemented from scratch to keep the dependency
    surface small and to make the ranking function inspectable."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / len(docs)) if docs else 0.0
        self.freqs = [Counter(d) for d in docs]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        # smoothed idf, floored at 0 so common terms can't push scores negative
        self.idf = {
            t: max(math.log((n - dfi + 0.5) / (dfi + 0.5) + 1.0), 0.0)
            for t, dfi in df.items()
        }

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs), dtype=np.float32)
        for i, freqs in enumerate(self.freqs):
            dl = self.doc_len[i]
            s = 0.0
            for term in q:
                if term not in freqs:
                    continue
                f = freqs[term]
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl + 1e-12))
                s += idf * (f * (self.k1 + 1)) / (denom + 1e-12)
            out[i] = s
        return out


@dataclass
class Index:
    """Bundles the corpus with its dense matrix and BM25 index."""
    chunks: list[Chunk]
    dense: np.ndarray | None          # (n, d) normalized, or None if offline
    bm25: BM25

    @classmethod
    def build(cls, chunks: list[Chunk], dense: np.ndarray | None) -> "Index":
        bm25 = BM25([tokenize(c.text) for c in chunks])
        return cls(chunks=chunks, dense=dense, bm25=bm25)
