"""Deterministic Playwright renderer (doc Step 2 / 7.6).

Hard requirements implemented here:
  determinism - pinned viewport/DPR, animations killed (sanitize.py), fonts from
                the container image, fixed wait strategy (fonts.ready + 2x rAF);
  coordinates - boxes come back in CSS px from the browser and are converted to
                screenshot px ONLY via coords.py;
  safety      - all http(s) routes aborted in-browser (belt), container runs
                with --network none (suspenders); input HTML pre-sanitized.

One render session exports, atomically: screenshot PNG + element boxes JSON +
viewport/browser metadata (一次渲染，全部落盘).

Element indexing contract: every element gets data-r2r-i in document order
BEFORE boxes are read, so inject.hide_element() can target a stable index on
re-render of the same sanitized HTML.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from .coords import RenderGeometry, css_box_to_shot
from .sanitize import sanitize_html

CHROMIUM_ARGS = [
    "--disable-gpu",
    "--force-color-profile=srgb",
    "--disable-lcd-text",
    "--font-render-hinting=none",
    "--hide-scrollbars",
]

_BOX_JS = """
() => {
  const out = [];
  const els = document.querySelectorAll('*');
  let i = 0;
  for (const el of els) {
    el.setAttribute('data-r2r-i', String(i));
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) {
      const tag = el.tagName.toLowerCase();
      out.push({
        i: i,
        tag: tag,
        id: el.id || null,
        cls: el.className ? String(el.className).slice(0, 120) : null,
        text: (el.innerText || '').slice(0, 80),
        x: r.x, y: r.y, w: r.width, h: r.height,
        clickable: ['a','button','input','select','textarea','label','summary'].includes(tag)
                   || el.getAttribute('role') === 'button'
                   || el.hasAttribute('tabindex'),
      });
    }
    i += 1;
  }
  return out;
}
"""

_SETTLE_JS = """
async () => {
  if (document.fonts && document.fonts.ready) { await document.fonts.ready; }
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
}
"""


@dataclass
class RenderResult:
    screenshot_png: bytes
    boxes: list[dict[str, Any]]          # shot-px boxes: {i, tag, id, cls, text, l, t, r, b, clickable}
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, prefix: str) -> dict[str, str]:
        os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
        paths = {
            "png": prefix + ".png",
            "boxes": prefix + ".boxes.json",
            "meta": prefix + ".meta.json",
        }
        with open(paths["png"], "wb") as f:
            f.write(self.screenshot_png)
        with open(paths["boxes"], "w", encoding="utf-8") as f:
            json.dump(self.boxes, f, ensure_ascii=False)
        with open(paths["meta"], "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False)
        return paths


def render_html(
    html: str,
    geometry: RenderGeometry,
    already_sanitized: bool = False,
    timeout_ms: int = 15_000,
) -> RenderResult:
    """Render one HTML document. Import of playwright is deferred so that the
    rest of the package works on machines without it."""
    from playwright.sync_api import sync_playwright

    if not already_sanitized:
        html, _rep = sanitize_html(html)

    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        try:
            ctx = browser.new_context(
                viewport={"width": geometry.viewport_css_w, "height": geometry.viewport_css_h},
                device_scale_factor=geometry.dpr,
                is_mobile=True,
                has_touch=True,
            )
            # belt: no network, ever (suspenders: container --network none)
            ctx.route(
                "**/*",
                lambda route: route.abort()
                if route.request.url.startswith(("http://", "https://"))
                else route.continue_(),
            )
            page = ctx.new_page()
            page.set_content(html, wait_until="domcontentloaded", timeout=timeout_ms)
            page.evaluate(_SETTLE_JS)
            css_boxes = page.evaluate(_BOX_JS)
            png = page.screenshot(type="png")  # viewport-sized by default
            version = browser.version
        finally:
            browser.close()

    boxes = []
    for b in css_boxes:
        l, t, r, bt = css_box_to_shot(b["x"], b["y"], b["w"], b["h"], geometry)
        boxes.append(
            {
                "i": b["i"], "tag": b["tag"], "id": b["id"], "cls": b["cls"],
                "text": b["text"], "l": l, "t": t, "r": r, "b": bt,
                "clickable": b["clickable"],
            }
        )
    meta = {
        "geometry": geometry.to_dict(),
        "chromium": version,
        "chromium_args": CHROMIUM_ARGS,
        "sanitized": True,
    }
    return RenderResult(screenshot_png=png, boxes=boxes, meta=meta)


def determinism_check(html: str, geometry: RenderGeometry, runs: int = 2) -> dict[str, Any]:
    """Gate check (7/10): same HTML -> zero element-box drift. Pixel hash is
    reported separately; boxes are the gate criterion, pixels are informative
    (may differ across GPUs/OS builds even with identical layout)."""
    import hashlib

    results = [render_html(html, geometry) for _ in range(runs)]
    box_sets = [json.dumps(r.boxes, sort_keys=True) for r in results]
    png_hashes = [hashlib.sha256(r.screenshot_png).hexdigest() for r in results]
    return {
        "runs": runs,
        "boxes_identical": len(set(box_sets)) == 1,
        "png_identical": len(set(png_hashes)) == 1,
        "png_hashes": png_hashes,
        "n_boxes": [len(r.boxes) for r in results],
        "chromium": results[0].meta["chromium"],
        "geometry": geometry.to_dict(),
    }


def main() -> None:
    import argparse

    from .coords import MWM_1TO1

    ap = argparse.ArgumentParser(description="render an HTML file / run determinism check")
    ap.add_argument("html_file")
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--check-determinism", action="store_true")
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()

    html = open(args.html_file, encoding="utf-8").read()
    if args.check_determinism:
        report = determinism_check(html, MWM_1TO1, runs=args.runs)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["boxes_identical"] else 1)
    res = render_html(html, MWM_1TO1)
    prefix = args.out_prefix or os.path.splitext(args.html_file)[0]
    print(json.dumps(res.save(prefix), indent=2))


if __name__ == "__main__":
    main()
