"""Hard invariants for the entity-filter / retrieval layer.

These encode the guarantees the spec demands: a filtered result NEVER contains a
chunk lacking the requested entities, and an empty eligible pool yields no
results (which the generation layer turns into an abstention).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from carnatic_rag.index import Index  # noqa: E402
from carnatic_rag.ingest import Chunk  # noqa: E402
from carnatic_rag.retrieve import passes_filters, retrieve  # noqa: E402


def make_index():
    chunks = [
        Chunk("Tyagaraja", "u1", "Lead", "Tyagaraja lived in Thiruvaiyaru near the Kaveri."),
        Chunk("Melakarta", "u2", "Lead", "There are 72 melakarta ragas in the system."),
        Chunk("Mohanam", "u3", "Lead", "Mohanam is a pentatonic janya raga."),
    ]
    # 3 orthogonal unit vectors so dense ranking is deterministic
    dense = np.eye(3, dtype=np.float32)
    return Index.build(chunks, dense)


def test_passes_filters_basic():
    assert passes_filters("lived in Thiruvaiyaru", {"Location": ["Thiruvaiyaru"]})
    assert not passes_filters("72 melakarta ragas", {"Location": ["Thiruvaiyaru"]})
    assert passes_filters("anything", None)
    assert passes_filters("anything", {})


def test_filter_guarantee_every_result_contains_entity():
    idx = make_index()
    qv = np.array([1, 0, 0], dtype=np.float32)
    res = retrieve("where did the composer live", idx, query_vec=qv,
                   filters={"Location": ["Thiruvaiyaru"]}, k=5, mode="dense")
    assert res, "should return the Thiruvaiyaru chunk"
    for r in res:
        assert "thiruvaiyaru" in r.text.lower()


def test_empty_pool_returns_nothing():
    idx = make_index()
    qv = np.array([1, 0, 0], dtype=np.float32)
    res = retrieve("q", idx, query_vec=qv,
                   filters={"Person": ["Beethoven"]}, k=5, mode="dense")
    assert res == []


def test_bm25_offline_path_runs_without_dense():
    chunks = [
        Chunk("Mohanam", "u3", "Lead", "Mohanam is a pentatonic janya raga with five swaras."),
        Chunk("Melakarta", "u2", "Lead", "There are 72 melakarta ragas."),
    ]
    idx = Index.build(chunks, dense=None)
    res = retrieve("how many swaras in Mohanam", idx, query_vec=None,
                   filters=None, k=2, mode="bm25")
    assert res
    assert res[0].page == "Mohanam"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
