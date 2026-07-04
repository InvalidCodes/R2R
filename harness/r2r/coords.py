"""Single-point coordinate conversion.

Three frames:
  norm  - model-facing normalized coordinates in [0, NORM_SCALE] (MobileWorld card:
          "normalized coordinates"; Qwen-VL GUI convention is 0-1000 ints)
  css   - CSS pixels inside the render viewport (what getBoundingClientRect returns)
  shot  - screenshot pixels; the canonical frame for ALL stored labels, boxes,
          repaired coordinates and injected warps.  shot = css * dpr.

Every conversion in the pipeline must go through this module (doc 7.6: 坐标系).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

NORM_SCALE = 1000

# TODO(day-1): verify against HF model card / GUI-agent-main which geometry MWM used.
# Card says rendering is 1:1 -> viewport css == screenshot px, dpr 1.
MWM_1TO1 = None  # set below after class definition
PIXEL_LIKE = None


@dataclass(frozen=True)
class RenderGeometry:
    """Pinned render geometry. dpr = devicePixelRatio."""

    viewport_css_w: int
    viewport_css_h: int
    dpr: float

    @property
    def shot_w(self) -> int:
        return _ri(self.viewport_css_w * self.dpr)

    @property
    def shot_h(self) -> int:
        return _ri(self.viewport_css_h * self.dpr)

    def validate_screenshot(self, width: int, height: int) -> None:
        if (width, height) != (self.shot_w, self.shot_h):
            raise ValueError(
                f"screenshot {width}x{height} != geometry-derived "
                f"{self.shot_w}x{self.shot_h} (css {self.viewport_css_w}x"
                f"{self.viewport_css_h} @ dpr {self.dpr})"
            )

    def to_dict(self) -> dict:
        return {
            "viewport_css_w": self.viewport_css_w,
            "viewport_css_h": self.viewport_css_h,
            "dpr": self.dpr,
            "shot_w": self.shot_w,
            "shot_h": self.shot_h,
        }


MWM_1TO1 = RenderGeometry(1080, 2400, 1.0)      # AndroidControl-typical screen, 1:1
PIXEL_LIKE = RenderGeometry(360, 800, 3.0)      # same screen as css 360x800 @ dpr 3


def _ri(v: float) -> int:
    """Round half away from zero for non-negative pixel math (not banker's)."""
    return int(math.floor(v + 0.5))


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


# ---- point conversions -------------------------------------------------------

def css_to_shot(x_css: float, y_css: float, g: RenderGeometry) -> tuple[int, int]:
    x = _clamp(_ri(x_css * g.dpr), 0, g.shot_w - 1)
    y = _clamp(_ri(y_css * g.dpr), 0, g.shot_h - 1)
    return x, y


def shot_to_css(x_shot: float, y_shot: float, g: RenderGeometry) -> tuple[float, float]:
    return x_shot / g.dpr, y_shot / g.dpr


def norm_to_shot(
    x_norm: float, y_norm: float, g: RenderGeometry, scale: int = NORM_SCALE
) -> tuple[int, int]:
    x = _clamp(_ri(x_norm / scale * g.shot_w), 0, g.shot_w - 1)
    y = _clamp(_ri(y_norm / scale * g.shot_h), 0, g.shot_h - 1)
    return x, y


def shot_to_norm(
    x_shot: float, y_shot: float, g: RenderGeometry, scale: int = NORM_SCALE
) -> tuple[int, int]:
    x = _clamp(_ri(x_shot / g.shot_w * scale), 0, scale)
    y = _clamp(_ri(y_shot / g.shot_h * scale), 0, scale)
    return x, y


def norm_to_css(
    x_norm: float, y_norm: float, g: RenderGeometry, scale: int = NORM_SCALE
) -> tuple[float, float]:
    xs, ys = norm_to_shot(x_norm, y_norm, g, scale)
    return shot_to_css(xs, ys, g)


# ---- box conversions ---------------------------------------------------------

def css_box_to_shot(
    x: float, y: float, w: float, h: float, g: RenderGeometry
) -> tuple[int, int, int, int]:
    """getBoundingClientRect {x,y,width,height} in css px -> (l, t, r, b) shot px."""
    l = _clamp(_ri(x * g.dpr), 0, g.shot_w)
    t = _clamp(_ri(y * g.dpr), 0, g.shot_h)
    r = _clamp(_ri((x + w) * g.dpr), 0, g.shot_w)
    b = _clamp(_ri((y + h) * g.dpr), 0, g.shot_h)
    return l, t, r, b


def point_in_box(px: int, py: int, box: tuple[int, int, int, int]) -> bool:
    l, t, r, b = box
    return l <= px < r and t <= py < b


def click_residual_px(px: int, py: int, box: tuple[int, int, int, int]) -> float:
    """Distance from click to the box (0.0 if inside). Router feature + repair target."""
    l, t, r, b = box
    dx = max(l - px, 0, px - (r - 1))
    dy = max(t - py, 0, py - (b - 1))
    return math.hypot(dx, dy)


def box_center(box: tuple[int, int, int, int]) -> tuple[int, int]:
    """Repair target: rewrite click to anchored element center (doc 4.1)."""
    l, t, r, b = box
    return (l + r) // 2, (t + b) // 2
