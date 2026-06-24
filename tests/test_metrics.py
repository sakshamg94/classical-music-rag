"""Correctness tests for the eval metrics on tiny, hand-checkable fixtures.
The LLM-judge metrics use a deterministic stub so they run without network."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import metrics as M  # noqa: E402


def test_recall_at_k():
    assert M.recall_at_k(["a", "b", "c"], {"b"}, 3) == 1.0
    assert M.recall_at_k(["a", "b", "c"], {"z"}, 3) == 0.0
    assert M.recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0   # c is at rank 3
    assert M.recall_at_k(["a", "b"], {"a", "b"}, 2) == 1.0


def test_precision_at_k():
    assert M.precision_at_k(["a", "b", "c"], {"a", "b"}, 3) == pytest.approx(2 / 3)
    assert M.precision_at_k(["a"], {"z"}, 1) == 0.0


def test_reciprocal_rank():
    assert M.reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert M.reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert M.reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0


def test_judge_agreement():
    judge = [0.9, 0.1, 0.8, 0.2]
    human = [1.0, 0.0, 0.0, 0.0]      # judge disagrees on the 3rd
    assert M.judge_agreement(judge, human, 0.5) == pytest.approx(0.75)


def test_context_precision_with_stub_judge():
    # stub: snippet is 'useful' iff it contains the word 'useful'
    def judge(prompt):
        return M.JudgeResult(1.0 if "useful" in prompt else 0.0)
    snippets = ["this is useful", "irrelevant", "also useful"]
    # context_precision feeds each snippet into the prompt, so 2/3 score >=0.5
    assert M.context_precision("q", snippets, judge) == pytest.approx(2 / 3)


def test_summarize_drops_nan():
    nan = float("nan")
    assert M.summarize([1.0, 3.0, nan]) == 2.0
    assert M.summarize([nan]) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
