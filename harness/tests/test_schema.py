import pytest

from r2r.schema import (
    FEATURE_COLUMNS_V0,
    Action,
    BudgetLedger,
    ManifestWriter,
    TransitionRecord,
    read_manifest,
    sha256_bytes,
)


def make_record(i=0):
    r = TransitionRecord(
        episode_id="ep0",
        step_idx=i,
        task="任务:打开设置",
        source="mwm_html_closedloop",
        screen_t_path=f"/tmp/{i}.png",
        screen_t_hash=sha256_bytes(b"png" + bytes([i])),
        action=Action(type="click", point_shot=(10, 20), point_norm=(9, 8)),
    )
    r.set_features(step_idx=i, logprob_mean=-0.5)
    return r


def test_feature_columns_unique():
    assert len(FEATURE_COLUMNS_V0) == len(set(FEATURE_COLUMNS_V0))


def test_unknown_feature_rejected():
    with pytest.raises(KeyError):
        make_record().set_features(totally_new_column=1)


def test_json_roundtrip():
    rec = make_record()
    rec2 = TransitionRecord.from_json_line(rec.to_json_line())
    assert rec2.action.point_shot == (10, 20)
    assert rec2.action.point_norm == (9, 8)
    assert rec2.task == rec.task
    assert rec2.features["logprob_mean"] == -0.5


def test_manifest_roundtrip(tmp_path):
    path = str(tmp_path / "m.jsonl")
    with ManifestWriter(path) as mw:
        for i in range(5):
            mw.append(make_record(i))
    recs = list(read_manifest(path))
    assert len(recs) == 5
    assert [r.step_idx for r in recs] == list(range(5))


def test_budget_ledger_persists(tmp_path):
    path = str(tmp_path / "budget.json")
    led = BudgetLedger(path)
    led.charge_real_query(3)
    led.charge_verifier_call()
    led2 = BudgetLedger(path)
    assert led2.real_query_count == 3
    assert led2.verifier_call_count == 1
