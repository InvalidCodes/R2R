from r2r.partition import assign, partition, write_partition


def test_deterministic():
    ids = [f"traj-{i}" for i in range(1000)]
    p1 = partition(ids)
    p2 = partition(ids)
    assert p1 == p2
    assert assign("traj-0") == assign("traj-0")


def test_disjoint_and_complete():
    ids = [f"gui-odyssey-{i}" for i in range(500)]
    p = partition(ids)
    assert set(p["recollect"]) | set(p["eval"]) == set(ids)
    assert not set(p["recollect"]) & set(p["eval"])


def test_roughly_balanced():
    ids = [f"ac-{i}" for i in range(2000)]
    p = partition(ids)
    frac = len(p["recollect"]) / len(ids)
    assert 0.44 < frac < 0.56


def test_write_partition(tmp_path):
    out = str(tmp_path / "split.json")
    counts = write_partition([f"x{i}" for i in range(10)], out, "test-pool")
    assert counts["recollect"] + counts["eval"] == 10
    import json
    d = json.load(open(out))
    assert d["pool"] == "test-pool"
    assert d["salt"]
