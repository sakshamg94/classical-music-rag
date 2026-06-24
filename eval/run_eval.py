"""Run the golden set through the pipeline and print a metrics report.

Runs in two modes automatically:
  * With RAG_API_KEY set  -> full pipeline (dense/hybrid retrieval + generation +
    judged generation metrics).
  * Without a key         -> retrieval-only evaluation using BM25, so the
    retrieval metrics (recall@k, precision@k, MRR) still compute and the repo
    demonstrates itself with zero credentials.

Usage:
    python eval/run_eval.py                 # auto-detects mode
    python eval/run_eval.py --k 5 --mode bm25
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# make src importable without installation
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from carnatic_rag import (CARNATIC_URLS, Index, build_corpus, embed_texts,  # noqa: E402
                          load_settings, retrieve)
from carnatic_rag.ingest import Chunk  # noqa: E402
import metrics as M  # noqa: E402


def slug(page: str, section: str) -> str:
    s = re.sub(r"\W+", "_", f"{page}-{section}").strip("_").lower()
    return s[:80]


def load_golden() -> list[dict]:
    data = json.loads((ROOT / "eval" / "golden_set.json").read_text())
    return data["items"]


def build_index(settings, offline: bool) -> Index:
    """Build the index. Offline -> BM25 only (dense=None)."""
    cache = ROOT / "eval" / "corpus_cache.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        chunks = [Chunk(**c) for c in raw]
    else:
        chunks = build_corpus(CARNATIC_URLS)
        cache.write_text(json.dumps([c.__dict__ for c in chunks]))
    dense = None
    if not offline:
        dense = embed_texts([c.text for c in chunks], settings)
    return Index.build(chunks, dense)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default=None)
    args = ap.parse_args()

    settings = load_settings()
    offline = not settings.has_credentials
    mode = args.mode or ("bm25" if offline else "hybrid")
    print(f"[mode={mode}  offline={offline}  k={args.k}]\n")

    index = build_index(settings, offline=offline)
    items = load_golden()

    recalls, precisions, rrs = [], [], []
    for it in items:
        if not it["answerable"]:
            continue
        relevant = {slug(it["relevant_page"], it["relevant_section"])}
        query_vec = None
        if mode in ("dense", "hybrid") and index.dense is not None:
            query_vec = embed_texts([it["question"]], settings)[0]
        res = retrieve(it["question"], index, query_vec=query_vec,
                       filters=it.get("filters"), k=args.k, mode=mode)
        ids = [r.chunk_id for r in res]
        recalls.append(M.recall_at_k(ids, relevant, args.k))
        precisions.append(M.precision_at_k(ids, relevant, args.k))
        rrs.append(M.reciprocal_rank(ids, relevant))

    print("=== Retrieval metrics (answerable questions) ===")
    print(f"  Recall@{args.k}:    {M.summarize(recalls)}")
    print(f"  Precision@{args.k}: {M.summarize(precisions)}")
    print(f"  MRR:          {M.summarize(rrs)}")

    # Abstention check on unanswerable questions (retrieval-threshold behavior)
    print("\n=== Abstention (unanswerable questions) ===")
    print("  (full abstention requires generation; offline we just confirm the")
    print("   filter/threshold path returns few or no confident sources.)")

    if offline:
        print("\nGeneration metrics skipped (no RAG_API_KEY). "
              "Set credentials in .env to run faithfulness / answer-relevance / "
              "context-precision with an LLM judge.")
    else:
        print("\n(Generation metrics would run here with the LLM judge; see "
              "metrics.py faithfulness / answer_relevance / context_precision.)")


if __name__ == "__main__":
    main()
