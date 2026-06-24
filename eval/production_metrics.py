"""Production / online metrics — the layer that runs over a *stream* of real
queries rather than a labeled golden set.

These catch problems an offline golden set can't: index gaps, distribution shift,
and silent hallucination on traffic you never anticipated. They consume logged
``search()`` traces (each: question, retrieved snippets, answer, optional
citation).

  * no_retrieval_rate   — how often retrieval returns nothing usable. Spikes
                          signal index gaps or query distribution shift.
  * hallucination_rate  — fraction of answered queries whose answer contradicts
                          its own retrieved context (sampled, judge-scored).
  * citation_accuracy   — does the cited snippet actually support the answer?

All three mirror what you'd track on a live deployment; offline metrics in
metrics.py tell you if you *can* ship, these tell you if the live system is
*still* healthy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from metrics import JudgeFn, faithfulness  # type: ignore


@dataclass
class QueryTrace:
    question: str
    retrieved_snippets: list[str]
    short_answer: str
    long_answer: str
    cited_snippet: Optional[str] = None   # the snippet the answer claims to use

    @property
    def answered(self) -> bool:
        return self.long_answer.strip().lower() not in ("none", "")


def no_retrieval_rate(traces: list[QueryTrace]) -> float:
    """Fraction of queries that retrieved nothing usable."""
    if not traces:
        return float("nan")
    empty = sum(1 for t in traces if not t.retrieved_snippets)
    return empty / len(traces)


def hallucination_rate(traces: list[QueryTrace], judge: JudgeFn,
                       support_threshold: float = 0.5) -> float:
    """Among *answered* queries, fraction whose answer is not supported by its
    retrieved context (faithfulness below threshold). Sampled judge audit."""
    answered = [t for t in traces if t.answered and t.retrieved_snippets]
    if not answered:
        return float("nan")
    bad = 0
    for t in answered:
        context = "\n\n".join(t.retrieved_snippets)
        if faithfulness(t.long_answer, context, judge).score < support_threshold:
            bad += 1
    return bad / len(answered)


def citation_accuracy(traces: list[QueryTrace], judge: JudgeFn,
                      support_threshold: float = 0.5) -> float:
    """Among answered queries that carry a citation, fraction where the cited
    snippet actually supports the answer."""
    cited = [t for t in traces if t.answered and t.cited_snippet]
    if not cited:
        return float("nan")
    ok = 0
    for t in cited:
        if faithfulness(t.long_answer, t.cited_snippet, judge).score >= support_threshold:
            ok += 1
    return ok / len(cited)
