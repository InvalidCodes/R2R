import pytest

from r2r.coords import MWM_1TO1
from r2r.inject import (
    coordinate_warp,
    hallucinate_task,
    hide_element,
    swap_next_state,
)
from r2r.schema import Action, TransitionRecord


def make_record(step=0, point=(100, 200)):
    return TransitionRecord(
        episode_id=f"ep{step}",
        step_idx=step,
        task="Open settings and enable dark mode",
        source="mwm_html_closedloop",
        screen_t_path="/tmp/x.png",
        screen_t_hash="h0",
        action=Action(type="click", point_shot=point),
        screen_t1_path="/tmp/y.png",
        screen_t1_hash="h1",
        html_t1_path="/tmp/y.html",
        html_t1_hash="hh1",
    )


def test_warp_shifts_and_clamps():
    rec = make_record()
    out = coordinate_warp(rec, dx=40, dy=-500, geometry=MWM_1TO1)
    assert out.action.point_shot == (140, 0)
    assert out.injection["operator"] == "coordinate_warp"
    assert out.injection["params"]["orig"] == [100, 200]
    assert rec.action.point_shot == (100, 200)  # original untouched
    assert out.source == "injected"


def test_warp_requires_point():
    rec = make_record()
    rec.action = Action(type="scroll")
    with pytest.raises(ValueError):
        coordinate_warp(rec, 10, 10, MWM_1TO1)


def test_hide_element_inserts_style():
    html = "<html><head><title>t</title></head><body><b data-r2r-i='7'>x</b></body></html>"
    out = hide_element(html, 7)
    assert '[data-r2r-i="7"]{display:none !important}' in out
    assert out.index("display:none") < out.index("</head>")
    out2 = hide_element("<div>no head</div>", 3)
    assert out2.startswith("<style")


def test_swap_next_state():
    a, b = make_record(0), make_record(1)
    b.screen_t1_hash = "donor-hash"
    out = swap_next_state(a, b)
    assert out.screen_t1_hash == "donor-hash"
    assert out.injection["operator"] == "state_mismatch"
    assert out.injection["params"]["donor_episode"] == b.episode_id


def test_hallucinate_deterministic():
    rec = make_record()
    o1 = hallucinate_task(rec, seed="s1")
    o2 = hallucinate_task(rec, seed="s1")
    assert o1.task == o2.task
    assert o1.task != rec.task
    assert rec.task.split(" ", 1)[0].lower() in o1.task.lower()
    assert o1.injection["params"]["orig_task"] == rec.task
