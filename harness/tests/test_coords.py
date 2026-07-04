import pytest

from r2r.coords import (
    MWM_1TO1,
    PIXEL_LIKE,
    RenderGeometry,
    box_center,
    click_residual_px,
    css_box_to_shot,
    css_to_shot,
    norm_to_shot,
    point_in_box,
    shot_to_norm,
)


def test_presets_shot_size():
    assert (MWM_1TO1.shot_w, MWM_1TO1.shot_h) == (1080, 2400)
    assert (PIXEL_LIKE.shot_w, PIXEL_LIKE.shot_h) == (1080, 2400)


def test_dpr1_css_equals_shot():
    assert css_to_shot(123.4, 567.8, MWM_1TO1) == (123, 568)


def test_norm_to_shot_center():
    assert norm_to_shot(500, 500, MWM_1TO1) == (540, 1200)


def test_norm_clamps_at_edges():
    assert norm_to_shot(1000, 1000, MWM_1TO1) == (1079, 2399)
    assert norm_to_shot(0, 0, MWM_1TO1) == (0, 0)


def test_norm_roundtrip_close():
    for xn, yn in [(1, 999), (250, 750), (333, 667)]:
        xs, ys = norm_to_shot(xn, yn, PIXEL_LIKE)
        xn2, yn2 = shot_to_norm(xs, ys, PIXEL_LIKE)
        assert abs(xn2 - xn) <= 1 and abs(yn2 - yn) <= 1


def test_css_box_to_shot_dpr3():
    assert css_box_to_shot(10.5, 20.25, 30.0, 40.0, PIXEL_LIKE) == (32, 61, 122, 181)


def test_residual_and_center():
    box = (10, 10, 20, 20)
    assert point_in_box(15, 15, box)
    assert click_residual_px(15, 15, box) == 0.0
    assert click_residual_px(0, 0, box) == pytest.approx((10**2 + 10**2) ** 0.5)
    assert box_center(box) == (15, 15)


def test_validate_screenshot_raises():
    with pytest.raises(ValueError):
        RenderGeometry(360, 800, 3.0).validate_screenshot(1080, 2401)
