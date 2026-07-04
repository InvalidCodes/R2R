import json

import pytest

from r2r.judge import agreement_report, cohens_kappa


def test_kappa_perfect():
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0


def test_kappa_chance_level():
    # po = 0.5, pe = 0.5 -> kappa = 0
    a = [True, True, False, False]
    b = [True, False, True, False]
    assert cohens_kappa(a, b) == pytest.approx(0.0)


def test_kappa_length_mismatch():
    with pytest.raises(ValueError):
        cohens_kappa([1], [1, 2])


def test_agreement_report(tmp_path):
    pa, pb = str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")
    rows = [("e", i, i % 2 == 0) for i in range(10)]
    with open(pa, "w") as f:
        for ep, i, v in rows:
            f.write(json.dumps({"episode_id": ep, "step_idx": i, "passed": v}) + "\n")
    with open(pb, "w") as f:
        for ep, i, v in rows:
            flip = v if i != 0 else (not v)   # one disagreement
            f.write(json.dumps({"episode_id": ep, "step_idx": i, "passed": flip}) + "\n")
    rep = agreement_report(pa, pb)
    assert rep["n"] == 10
    assert rep["agreement"] == pytest.approx(0.9)
    assert 0 < rep["kappa"] < 1
