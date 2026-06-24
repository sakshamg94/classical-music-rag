"""RAG evaluation metrics, implemented from first principles.

These are the metrics the RAGAS framework automates; we implement them by hand to
make explicit what each one measures and to validate understanding rather than
treat eval as a black box.

Two layers live here:
  * Retrieval metrics  — recall@k, precision@k, MRR. Need labeled
    (question -> relevant chunk_id). Measured WITHOUT the generator, so a
    retrieval regression can never hide behind a good generation.
  * Generation metrics — faithfulness, answer relevance, context precision.
    Need the retrieved context + the produced answer; the subjective ones use an
    LLM judge, which itself must be calibrated against human labels (see
    judge_agreement). Never trust an unvalidated judge.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from statistics import mean
from typing import Callable, Optional

# ----------------------------------------------------------------- retrieval

def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant chunks that appear in the top-k.

    'Did the right chunk make it into the prompt?' — the single most important
    retrieval question, because no generator can recover a chunk it never saw.
    """
    if not relevant_ids:
        return float("nan")
    topk = set(retrieved_ids[:k])
    return len(topk & relevant_ids) / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-k that are relevant — how much noise we return."""
    if k == 0:
        return float("nan")
    topk = retrieved_ids[:k]
    if not topk:
        return 0.0
    return sum(1 for r in topk if r in relevant_ids) / len(topk)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1 / rank of the first relevant chunk (0 if none). MRR is its mean."""
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------- generation

@dataclass
class JudgeResult:
    score: float          # 0..1
    rationale: str = ""


JudgeFn = Callable[[str], JudgeResult]
# A JudgeFn takes a fully-formed judge prompt and returns a JudgeResult. In
# tests we inject a deterministic stub; in production it wraps an LLM call. This
# keeps the metric logic testable without network access.


def _llm_judge(settings, prompt: str) -> JudgeResult:
    from openai import OpenAI
    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content":
             "You are a strict evaluator. Respond ONLY with JSON "
             '{"score": <0..1>, "rationale": "<short>"}.'},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0, max_tokens=200,
        extra_headers=json.loads(settings.extra_headers_json or "{}"),
    )
    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`"); raw = raw[raw.find("{"): raw.rfind("}") + 1]
    try:
        obj = json.loads(raw)
        return JudgeResult(float(obj.get("score", 0.0)), str(obj.get("rationale", "")))
    except (json.JSONDecodeError, ValueError):
        return JudgeResult(0.0, "unparseable judge output")


def make_llm_judge(settings) -> JudgeFn:
    return lambda prompt: _llm_judge(settings, prompt)


def faithfulness(answer: str, context: str, judge: JudgeFn) -> JudgeResult:
    """Are the answer's claims supported by the retrieved context?
    This is the hallucination check *within* RAG."""
    prompt = (
        "Given the CONTEXT and an ANSWER, score 0..1 how fully every factual "
        "claim in the answer is supported by the context (1 = all supported, "
        "0 = none).\n\nCONTEXT:\n" + context + "\n\nANSWER:\n" + answer
    )
    return judge(prompt)


def answer_relevance(answer: str, question: str, judge: JudgeFn) -> JudgeResult:
    """Does the answer actually address the question asked?"""
    prompt = (
        "Score 0..1 how directly the ANSWER addresses the QUESTION "
        "(ignore correctness; judge relevance only).\n\n"
        "QUESTION:\n" + question + "\n\nANSWER:\n" + answer
    )
    return judge(prompt)


def context_precision(question: str, snippets: list[str], judge: JudgeFn) -> float:
    """Of the retrieved snippets, what fraction were actually needed to answer?
    Low context precision => noisy context => higher hallucination risk + cost."""
    if not snippets:
        return float("nan")
    useful = 0
    for sn in snippets:
        prompt = (
            "Score 0..1 whether this SNIPPET is needed to answer the QUESTION. "
            "Answer >=0.5 only if it contributes.\n\nQUESTION:\n" + question +
            "\n\nSNIPPET:\n" + sn
        )
        if judge(prompt).score >= 0.5:
            useful += 1
    return useful / len(snippets)


# ------------------------------------------------------------ judge validation

def judge_agreement(judge_scores: list[float], human_labels: list[float],
                    threshold: float = 0.5) -> float:
    """Agreement between the LLM judge and human labels on a calibration set.

    Both are binarized at `threshold`; returns accuracy. Report this ALONGSIDE
    any judged metric — if it drifts low, the judge is broken, not the product.
    """
    if not judge_scores:
        return float("nan")
    agree = sum(1 for j, h in zip(judge_scores, human_labels)
                if (j >= threshold) == (h >= threshold))
    return agree / len(judge_scores)


def summarize(values: list[float]) -> Optional[float]:
    vals = [v for v in values if v == v]  # drop NaN
    return round(mean(vals), 4) if vals else None
