"""Ablation sweeps that turn RAG folklore into measured numbers.

Produces a table of retrieval quality vs. the three knobs that matter most:
  * retrieval mode   (bm25 / dense / hybrid)
  * top-k            (how many chunks we keep)
  * chunk granularity (section-level vs. sub-split) -- approximated by an
    optional max-chars cap that further splits long sections.

Run offline it sweeps BM25 (still informative for k and chunking); with a key it
sweeps all three modes. Output is a markdown table you can paste into the README.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from carnatic_rag import (CARNATIC_URLS, Index, build_corpus, embed_texts,  # noqa: E402
                          load_settings, retrieve)
from carnatic_rag.ingest import Chunk  # noqa: E402
import metrics as M  # noqa: E402


def slug(page: str, section: str) -> str:
    return re.sub(r"\W+", "_", f"{page}-{section}").strip("_").lower()[:80]


def split_long(chunks: list[Chunk], max_chars: int | None) -> list[Chunk]:
    """Optionally sub-split sections longer than max_chars to simulate a smaller
    chunk granularity. Keeps provenance; appends an index to the section name."""
    if not max_chars:
        return chunks
    out: list[Chunk] = []
    for c in chunks:
        if len(c.text) <= max_chars:
            out.append(c)
            continue
        parts = [c.text[i:i + max_chars] for i in range(0, len(c.text), max_chars)]
        for j, p in enumerate(parts):
            out.append(Chunk(page=c.page, url=c.url,
                             section=f"{c.section} [{j}]", text=p))
    return out


def evaluate(index: Index, items, settings, mode, k) -> dict:
    recalls, rrs, precs = [], [], []
    for it in items:
        if not it["answerable"]:
            continue
        relevant = {slug(it["relevant_page"], it["relevant_section"])}
        qv = None
        if mode in ("dense", "hybrid") and index.dense is not None:
            qv = embed_texts([it["question"]], settings)[0]
        res = retrieve(it["question"], index, query_vec=qv,
                       filters=it.get("filters"), k=k, mode=mode)
        ids = [r.chunk_id for r in res]
        recalls.append(M.recall_at_k(ids, relevant, k))
        precs.append(M.precision_at_k(ids, relevant, k))
        rrs.append(M.reciprocal_rank(ids, relevant))
    return {"recall": M.summarize(recalls), "precision": M.summarize(precs),
            "mrr": M.summarize(rrs)}


def main() -> None:
    settings = load_settings()
    offline = not settings.has_credentials
    modes = ["bm25"] if offline else ["bm25", "dense", "hybrid"]

    base = build_corpus(CARNATIC_URLS)
    items = json.loads((ROOT / "eval" / "golden_set.json").read_text())["items"]

    rows = []
    for max_chars in [None, 500]:           # section-level vs. ~500-char chunks
        chunks = split_long(base, max_chars)
        dense = None if offline else embed_texts([c.text for c in chunks], settings)
        index = Index.build(chunks, dense)
        for mode in modes:
            for k in [1, 3, 5, 10]:
                m = evaluate(index, items, settings, mode, k)
                rows.append((max_chars or "section", mode, k,
                             m["recall"], m["precision"], m["mrr"]))

    print("| chunking | mode | k | recall@k | precision@k | MRR |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")


if __name__ == "__main__":
    main()
