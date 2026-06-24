"""The ``search()`` entrypoint: filter -> retrieve -> generate -> cite.

Returns a structured result that is both human-readable and machine-consumable,
and that logs enough per-query detail to feed the online metrics in
``eval/production_metrics.py``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .config import Settings, load_settings
from .embed import embed_texts
from .generate import Answer, generate_answer
from .index import Index
from .retrieve import Filters, Retrieved, retrieve


@dataclass
class Source:
    page: str
    section: str
    url: str
    score: float
    snippet: str


@dataclass
class SearchResult:
    query: str
    short_answer: str
    long_answer: str
    sources: list[Source] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def search(
    query: str,
    index: Index,
    filters: Filters = None,
    k: int = 5,
    mode: str = "hybrid",
    reranker=None,
    settings: Optional[Settings] = None,
) -> SearchResult:
    settings = settings or load_settings()

    query_vec = None
    if mode in ("dense", "hybrid") and index.dense is not None and settings.has_credentials:
        query_vec = embed_texts([query], settings)[0]

    snippets: list[Retrieved] = retrieve(
        query, index, query_vec=query_vec, filters=filters, k=k,
        mode=mode, reranker=reranker,
    )

    if not snippets:
        reason = ("No sections matched the entity filters."
                  if filters else "No relevant sections found.")
        return SearchResult(query, "None", "None", [], reason)

    if settings.has_credentials:
        ans: Answer = generate_answer(query, snippets, settings)
    else:
        # Offline mode: skip generation, still return retrieval + a clear note.
        ans = Answer("None", "[offline: set RAG_API_KEY to generate an answer]")

    sources = [
        Source(s.page, s.section, s.url, s.score,
               s.text[:300] + ("..." if len(s.text) > 300 else ""))
        for s in snippets
    ]
    return SearchResult(query, ans.short_answer, ans.long_answer, sources)


def pretty(result: SearchResult) -> None:
    print(f"Q: {result.query}")
    print(f"SHORT: {result.short_answer}")
    print(f"LONG : {result.long_answer}")
    if result.reason:
        print(f"REASON: {result.reason}")
    print("SOURCES:")
    for s in result.sources:
        print(f"  - {s.page} > {s.section}  (score={s.score})")
        print(f"    {s.url}")
