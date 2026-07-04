import os

from r2r.coords import MWM_1TO1
from r2r.rollout import StubActionModel, StubWorldModel, run_episode, stub_renderer
from r2r.schema import ManifestWriter, read_manifest


def test_stub_episode_end_to_end(tmp_path):
    out_dir = str(tmp_path / "run")
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    with ManifestWriter(manifest_path) as mw:
        recs = run_episode(
            StubActionModel(n_steps=3),
            StubWorldModel(),
            stub_renderer,
            task="Open settings and enable dark mode",
            init_png=b"\x89PNG-stub-init",
            geometry=MWM_1TO1,
            out_dir=out_dir,
            manifest=mw,
            max_steps=15,
        )

    # 3 clicks + 1 terminate
    assert len(recs) == 4
    assert recs[-1].action.type == "terminate"
    assert all(r.episode_id == recs[0].episode_id for r in recs)

    # norm(150,250) on 1080x2400 -> (162, 600)
    assert recs[0].action.point_shot == (162, 600)

    # closed-loop chaining: screen_{t+1} hash of step k == screen_t hash of k+1
    for prev, nxt in zip(recs[:-1], recs[1:]):
        assert prev.screen_t1_hash == nxt.screen_t_hash

    # feature columns logged at generation time
    for r in recs:
        assert r.features["logprob_mean"] is not None
        assert r.features["sampling_temp"] == 0.7

    # artifacts on disk + manifest consistency
    assert os.path.exists(recs[0].screen_t_path)
    assert os.path.exists(recs[0].html_t1_path)
    loaded = list(read_manifest(manifest_path))
    assert len(loaded) == 4
    assert loaded[1].html_t1_hash == recs[1].html_t1_hash


def test_stub_episode_respects_max_steps(tmp_path):
    out_dir = str(tmp_path / "run2")
    os.makedirs(out_dir, exist_ok=True)
    with ManifestWriter(os.path.join(out_dir, "m.jsonl")) as mw:
        recs = run_episode(
            StubActionModel(n_steps=99),
            StubWorldModel(),
            stub_renderer,
            task="t",
            init_png=b"p",
            geometry=MWM_1TO1,
            out_dir=out_dir,
            manifest=mw,
            max_steps=5,
        )
    assert len(recs) == 5
    assert all(r.action.type == "click" for r in recs)
