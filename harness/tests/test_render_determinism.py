"""Renderer + determinism gate test. Skipped when playwright/chromium missing.
On the target boxes this is the 7/10 gate check no.2 (run it on TWO machines
and compare boxes JSON)."""

import os

import pytest

playwright = pytest.importorskip("playwright.sync_api")

from r2r.coords import MWM_1TO1  # noqa: E402
from r2r.render import determinism_check, render_html  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "sample.html")


def _load():
    return open(FIXTURE, encoding="utf-8").read()


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            b = p.chromium.launch()
            b.close()
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.renderer,
    pytest.mark.skipif(not _chromium_available(), reason="chromium not installed"),
]


def test_render_offline_and_boxes():
    res = render_html(_load(), MWM_1TO1)
    MWM_1TO1.validate_screenshot(*_png_size(res.screenshot_png))
    tags = {b["tag"] for b in res.boxes}
    assert "button" in tags
    btn = next(b for b in res.boxes if b["tag"] == "button")
    assert (btn["l"], btn["t"]) == (100, 200)      # fixture absolute pos, dpr 1
    assert btn["clickable"]


def test_determinism_two_runs():
    report = determinism_check(_load(), MWM_1TO1, runs=2)
    assert report["boxes_identical"], report
    # png_identical is informative on one machine; boxes are the gate criterion
    assert report["png_identical"], report


def _png_size(png: bytes) -> tuple[int, int]:
    # png header: width/height are bytes 16-24 of the IHDR chunk
    import struct

    w, h = struct.unpack(">II", png[16:24])
    return w, h
