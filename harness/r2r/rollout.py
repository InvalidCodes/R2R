"""Closed-loop rollout driver (doc Step 1 / 7.5 skeleton).

    AndroidControl train-split initial screenshot + instruction
      -> action model (Qwen3-VL-8B, temp 0.7, logprobs recorded)
      -> world model (MobileWorld-html-8B): (state, action) -> HTML_{t+1}
      -> renderer: HTML -> screenshot + boxes (same session)
      -> loop, <= max_steps or terminate

Both models are consumed through OpenAI-compatible endpoints (vLLM serves
either; the MobileWorld HF card ships an OpenAI-compatible example).  On a
single A100 run two vLLM servers with --gpu-memory-utilization ~0.45 each and
batch across episodes.

`--stub` runs the full loop with canned models + fake renderer: the loop,
schema, hashing and manifest logic are testable with no GPU and no browser.

TODO(day-1): replace ACTION_PROMPT / WORLD_PROMPT with the exact templates from
the HF model card + GUI-agent-main/ scripts + paper appendix.
"""

from __future__ import annotations

import base64
import json
import math
import os
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .coords import NORM_SCALE, RenderGeometry, norm_to_shot
from .schema import Action, ManifestWriter, TransitionRecord, sha256_bytes

ACTION_PROMPT = (
    "You are a mobile GUI agent. Given the screenshot and the task, output the "
    "next action as JSON: {\"action_type\": ..., \"point_2d\": [x, y], "
    "\"value\": ...}. Coordinates are normalized to 0-1000. "
    "Output {\"action_type\": \"terminate\"} when the task is complete."
)  # TODO: replace with MWM's exact agent template

WORLD_PROMPT = (
    "You are a mobile GUI world model. Given the current screenshot and the "
    "action, output a single self-contained HTML file for the next screen."
)  # TODO: replace with the MobileWorld-html-8B card template verbatim


@dataclass
class StepOutput:
    action: Action
    logprob_mean: float | None
    logprob_min: float | None
    entropy: float | None
    raw: str


class ActionModel(Protocol):
    def act(self, png: bytes, task: str, history: list[dict]) -> StepOutput: ...


class WorldModel(Protocol):
    def predict(self, png: bytes, action_desc: str) -> str: ...


def _b64_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _parse_action(text: str) -> dict[str, Any]:
    """Defensive JSON extraction from a model reply."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {"action_type": "unparseable"}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {"action_type": "unparseable"}


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.rstrip().endswith("```"):
            t = t.rstrip()[: -3]
    return t.strip()


class OpenAICompatActionModel:
    def __init__(self, base_url: str, model: str, temperature: float = 0.7,
                 api_key: str | None = None):
        from openai import OpenAI  # optional dep [cloud]

        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("R2R_API_KEY", "EMPTY"))
        self.model = model
        self.temperature = temperature

    def act(self, png: bytes, task: str, history: list[dict]) -> StepOutput:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            logprobs=True,
            messages=[
                {"role": "system", "content": ACTION_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Task: {task}\nHistory: {json.dumps(history[-5:], ensure_ascii=False)}"},
                    {"type": "image_url", "image_url": {"url": _b64_data_url(png)}},
                ]},
            ],
        )
        choice = resp.choices[0]
        text = choice.message.content or ""
        lps = None
        if choice.logprobs and choice.logprobs.content:
            lps = [t.logprob for t in choice.logprobs.content]
        parsed = _parse_action(text)
        pt = parsed.get("point_2d")
        action = Action(
            type=str(parsed.get("action_type", "unparseable")),
            point_norm=tuple(pt) if isinstance(pt, (list, tuple)) and len(pt) == 2 else None,
            text=parsed.get("value"),
            raw=text,
        )
        return StepOutput(
            action=action,
            logprob_mean=sum(lps) / len(lps) if lps else None,
            logprob_min=min(lps) if lps else None,
            entropy=-sum(lps) / len(lps) if lps else None,  # proxy; refine later
            raw=text,
        )


class OpenAICompatWorldModel:
    def __init__(self, base_url: str, model: str, temperature: float = 0.0,
                 api_key: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("R2R_API_KEY", "EMPTY"))
        self.model = model
        self.temperature = temperature

    def predict(self, png: bytes, action_desc: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": WORLD_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Action: {action_desc}"},
                    {"type": "image_url", "image_url": {"url": _b64_data_url(png)}},
                ]},
            ],
        )
        return _strip_fences(resp.choices[0].message.content or "")


# ---- stubs: full-loop testing without GPU / browser --------------------------

STUB_HTML = (
    "<html><head><title>s{i}</title></head><body>"
    "<button style='position:absolute;left:100px;top:200px;width:120px;height:48px'>OK {i}</button>"
    "</body></html>"
)


class StubActionModel:
    def __init__(self, n_steps: int = 3):
        self.n_steps = n_steps
        self._i = 0

    def act(self, png: bytes, task: str, history: list[dict]) -> StepOutput:
        self._i += 1
        if self._i > self.n_steps:
            a = Action(type="terminate", raw="{\"action_type\": \"terminate\"}")
        else:
            a = Action(type="click", point_norm=(150, 250), raw="stub")
        return StepOutput(action=a, logprob_mean=-0.42, logprob_min=-1.3, entropy=0.42, raw=a.raw or "")


class StubWorldModel:
    def __init__(self):
        self._i = 0

    def predict(self, png: bytes, action_desc: str) -> str:
        self._i += 1
        return STUB_HTML.format(i=self._i)


def stub_renderer(html: str, geometry: RenderGeometry):
    """RenderResult stand-in: deterministic bytes derived from the html."""
    from .render import RenderResult

    fake_png = b"\x89PNG-stub:" + sha256_bytes(html.encode()).encode()[:16]
    boxes = [{"i": 0, "tag": "button", "id": None, "cls": None, "text": "OK",
              "l": 100, "t": 200, "r": 220, "b": 248, "clickable": True}]
    return RenderResult(screenshot_png=fake_png, boxes=boxes,
                        meta={"geometry": geometry.to_dict(), "stub": True})


# ---- episode loop ------------------------------------------------------------

def run_episode(
    action_model: ActionModel,
    world_model: WorldModel,
    renderer: Callable[[str, RenderGeometry], Any],
    task: str,
    init_png: bytes,
    geometry: RenderGeometry,
    out_dir: str,
    manifest: ManifestWriter,
    source: str = "mwm_html_closedloop",
    model_versions: dict[str, str] | None = None,
    max_steps: int = 15,
    temperature: float = 0.7,
) -> list[TransitionRecord]:
    episode_id = uuid.uuid4().hex[:12]
    ep_dir = os.path.join(out_dir, episode_id)
    os.makedirs(ep_dir, exist_ok=True)

    records: list[TransitionRecord] = []
    png = init_png
    history: list[dict] = []

    for step in range(max_steps):
        screen_t_path = os.path.join(ep_dir, f"{step:02d}.png")
        with open(screen_t_path, "wb") as f:
            f.write(png)

        out = action_model.act(png, task, history)
        action = out.action
        if action.point_norm and action.point_shot is None:
            action.point_shot = norm_to_shot(*action.point_norm, geometry, NORM_SCALE)

        rec = TransitionRecord(
            episode_id=episode_id,
            step_idx=step,
            task=task,
            source=source,
            screen_t_path=screen_t_path,
            screen_t_hash=sha256_bytes(png),
            action=action,
            geometry=geometry.to_dict(),
            sampling={"temperature": temperature},
            model_versions=model_versions or {},
        )
        rec.set_features(
            step_idx=step,
            sampling_temp=temperature,
            logprob_mean=out.logprob_mean,
            logprob_min=out.logprob_min,
            entropy=out.entropy,
            near_terminate=action.type == "terminate",
        )

        if action.type in ("terminate", "unparseable"):
            manifest.append(rec)
            records.append(rec)
            break

        action_desc = json.dumps(
            {"type": action.type, "point_2d": action.point_norm, "value": action.text},
            ensure_ascii=False,
        )
        html = world_model.predict(png, action_desc)
        render_res = renderer(html, geometry)

        html_path = os.path.join(ep_dir, f"{step:02d}.next.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)
        next_png_path = os.path.join(ep_dir, f"{step + 1:02d}.png")  # becomes screen_t of next step
        with open(next_png_path, "wb") as f:  # write now: last step has no next iteration
            f.write(render_res.screenshot_png)
        rec.screen_t1_path = next_png_path
        rec.screen_t1_hash = sha256_bytes(render_res.screenshot_png)
        rec.html_t1_path = html_path
        rec.html_t1_hash = sha256_bytes(html.encode())

        boxes_path = os.path.join(ep_dir, f"{step:02d}.next.boxes.json")
        with open(boxes_path, "w", encoding="utf-8") as f:
            json.dump(render_res.boxes, f, ensure_ascii=False)

        manifest.append(rec)
        records.append(rec)
        history.append({"step": step, "action": action.type, "point": action.point_norm})
        png = render_res.screenshot_png

    return records


def main() -> None:
    import argparse

    from .coords import MWM_1TO1

    ap = argparse.ArgumentParser(description="closed-loop rollout")
    ap.add_argument("--stub", action="store_true", help="no-GPU smoke mode")
    ap.add_argument("--out-dir", default="runs/rollout-dev")
    ap.add_argument("--task", default="Open settings and enable dark mode")
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--action-base-url", default="http://localhost:8001/v1")
    ap.add_argument("--action-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--world-base-url", default="http://localhost:8002/v1")
    ap.add_argument("--world-model", default="xwk123/MobileWorld-html-8B")
    ap.add_argument("--init-png", default=None, help="AndroidControl initial screenshot")
    args = ap.parse_args()

    if args.stub:
        am: ActionModel = StubActionModel()
        wm: WorldModel = StubWorldModel()
        renderer = stub_renderer
        init_png = b"\x89PNG-stub-init"
    else:
        from .render import render_html

        am = OpenAICompatActionModel(args.action_base_url, args.action_model)
        wm = OpenAICompatWorldModel(args.world_base_url, args.world_model)
        renderer = lambda html, g: render_html(html, g)  # noqa: E731
        init_png = open(args.init_png, "rb").read()

    os.makedirs(args.out_dir, exist_ok=True)
    with ManifestWriter(os.path.join(args.out_dir, "manifest.jsonl")) as mw:
        recs = run_episode(
            am, wm, renderer, args.task, init_png, MWM_1TO1, args.out_dir, mw,
            max_steps=args.max_steps,
        )
    print(f"episode done: {len(recs)} transitions -> {args.out_dir}")


if __name__ == "__main__":
    main()
