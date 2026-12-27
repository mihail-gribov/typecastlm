"""A head trained per question kind: extra labels `<kind>:<name>` are read for that kind, the shared rows for the rest (2026-12-11)."""
import types

import pytest

torch = pytest.importorskip("torch")
from typecastlm.server import Reader  # noqa: E402


def stub(labels):
    r = object.__new__(Reader)
    r.torch = torch
    r.device = "cpu"
    r._tied = False
    r._extra = {}
    r._rows = {}
    r.labels = labels
    r.col = {n: i for i, n in enumerate(labels)}
    r.marks = {n[5:]: i for n, i in r.col.items() if n.startswith("mark_")}
    r.kinded = {}
    for n, i in r.col.items():
        if ":" in n:
            k, nm = n.split(":", 1)
            r.kinded.setdefault(k, {})[nm] = i
    W = torch.eye(len(labels))                  # row i reads coordinate i
    r.model = types.SimpleNamespace(score=lambda h: h @ W.T)
    r.model.score.weight = W                    # type: ignore[attr-defined]
    return r


def test_each_kind_reads_its_own_rows_and_falls_back_to_the_shared_ones():
    r = stub(["true", "false", "unsure", "mark_A", "mark_B", "tfu:true", "tfu:false", "tfu:unsure", "score:mark_A"])
    h = torch.arange(9, dtype=torch.float32)
    assert r._yn(h, "noul").tolist() == [0, 1, 2]
    assert r._yn(h, "tfu").tolist() == [5, 6, 7]
    assert float((r.mark_rows("A", "choice") @ h).max()) == 3
    assert float((r.mark_rows("A", "score") @ h).max()) == 8
    assert float((r.mark_rows("B", "score") @ h).max()) == 4      # no score row of its own: the shared one
    W, at = r._mark_matrix("score")
    assert float((W @ h)[at["A"][0]]) == 8


def test_a_checkpoint_without_kind_labels_reads_as_before():
    r = stub(["true", "false", "unsure", "mark_A"])
    h = torch.arange(4, dtype=torch.float32)
    assert r._yn(h, "tfu").tolist() == [0, 1, 2]
    assert float((r.mark_rows("A", "score") @ h).max()) == 3
