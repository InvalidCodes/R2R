"""Error-injection operators (doc 3.5 / 7.1): the router training set and the
3x3 controlled experiment come from these four, applied on the SAME render
pipeline as the main data -- no separate simulator.

  coordinate_warp   - repairable: click label displaced, element still there
  hide_element      - unrepairable(element): target node hidden from the state
  swap_next_state   - unrepairable(state): screen_{t+1}/HTML_{t+1} from an
                      incompatible transition
  hallucinate_task  - unrepairable(task): instruction gains a false precondition

Each operator returns a modified COPY with full provenance in .injection.
"""

from __future__ import annotations

import copy
import hashlib
import re

from .coords import RenderGeometry, _clamp  # single-point conversions only
from .schema import TransitionRecord

HALLUCINATION_TEMPLATES = (
    "After logging into your account, {task}",
    "Assuming the item is already in your shopping cart, {task}",
    "With dark mode already enabled, {task}",
    "After connecting to the office Wi-Fi, {task}",
    "Once your payment method is saved, {task}",
    "With the file already downloaded, {task}",
)


def _stamp(rec: TransitionRecord, operator: str, params: dict) -> TransitionRecord:
    out = copy.deepcopy(rec)
    out.injection = {"operator": operator, "params": params, "of_episode": rec.episode_id,
                     "of_step": rec.step_idx}
    out.source = "injected"
    return out


def coordinate_warp(
    rec: TransitionRecord, dx: int, dy: int, geometry: RenderGeometry
) -> TransitionRecord:
    """Shift the click point by (dx, dy) screenshot px, clamped to screen."""
    if rec.action.point_shot is None:
        raise ValueError("coordinate_warp needs a click-like action with point_shot")
    x, y = rec.action.point_shot
    out = _stamp(rec, "coordinate_warp", {"dx": dx, "dy": dy, "orig": [x, y]})
    out.action.point_shot = (
        _clamp(x + dx, 0, geometry.shot_w - 1),
        _clamp(y + dy, 0, geometry.shot_h - 1),
    )
    out.action.point_norm = None  # stale; re-derive via coords when exporting
    return out


def hide_element_style(idx: int) -> str:
    """CSS that hides element data-r2r-i=idx on re-render (render.py contract)."""
    return f'<style data-r2r="inject">[data-r2r-i="{idx}"]{{display:none !important}}</style>'


def hide_element(html: str, idx: int) -> str:
    """Insert the hide rule; caller re-renders to produce the corrupted state."""
    style = hide_element_style(idx)
    if re.search(r"</head\s*>", html, flags=re.I):
        return re.sub(r"</head\s*>", style + "</head>", html, count=1, flags=re.I)
    return style + html


def element_omission(rec: TransitionRecord, target_idx: int) -> TransitionRecord:
    """Record-level stamp for the omission arm; the html_t1 rewrite + re-render
    happens in the pipeline step (needs renderer)."""
    return _stamp(rec, "element_omission", {"target_idx": target_idx})


def swap_next_state(rec: TransitionRecord, donor: TransitionRecord) -> TransitionRecord:
    """state mismatch: next state comes from an incompatible transition."""
    out = _stamp(
        rec,
        "state_mismatch",
        {"donor_episode": donor.episode_id, "donor_step": donor.step_idx},
    )
    out.screen_t1_path = donor.screen_t1_path
    out.screen_t1_hash = donor.screen_t1_hash
    out.html_t1_path = donor.html_t1_path
    out.html_t1_hash = donor.html_t1_hash
    return out


def hallucinate_task(rec: TransitionRecord, seed: str = "r2r-v0") -> TransitionRecord:
    """Deterministically prepend a false precondition to the instruction."""
    h = int(hashlib.sha256(f"{seed}:{rec.episode_id}:{rec.step_idx}".encode()).hexdigest(), 16)
    tpl = HALLUCINATION_TEMPLATES[h % len(HALLUCINATION_TEMPLATES)]
    out = _stamp(rec, "task_hallucination", {"template_idx": h % len(HALLUCINATION_TEMPLATES),
                                             "orig_task": rec.task})
    task = rec.task
    out.task = tpl.format(task=task[0].lower() + task[1:] if task else task)
    return out
