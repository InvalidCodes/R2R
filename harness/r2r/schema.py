"""Transition record, feature table v0, manifest + content hashing.

Principles (doc Step 3 / 7.6):
  - every feature is logged at the moment it is produced (rollout / render /
    anchoring / filter); backfilling a column means re-running the pipeline;
  - schema may gain columns, never change a column's meaning;
  - every record carries pipeline_version and model/render provenance;
  - budget accounting (real_query_count) increments where the draw happens.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from . import PIPELINE_VERSION

# Feature table v0 (doc Step 3). Add columns freely; never repurpose a name.
FEATURE_COLUMNS_V0: tuple[str, ...] = (
    # anchoring
    "anchor_dom", "anchor_ocr", "anchor_det",
    "anchor_elem_type", "anchor_box_w", "anchor_box_h",
    "click_residual_px", "click_residual_norm", "click_in_box",
    # semantics
    "sem_match_score", "judge_score", "judge_pass",
    # closed-loop signals
    "logprob_mean", "logprob_min", "entropy",
    "sampling_temp", "step_idx", "near_terminate",
    # state consistency
    "sim_dinov2_t_t1", "action_logic_consistent", "ocr_html_text_iou",
    # local trajectory
    "noop_flag", "loop_flag", "drift_score",
    # real-support
    "real_nn_dist", "task_type_in_real_pool",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Action:
    type: str                     # click / input_text / scroll / navigate_back / terminate / ...
    point_shot: tuple[int, int] | None = None   # canonical frame (screenshot px)
    point_norm: tuple[int, int] | None = None   # as emitted by the model
    text: str | None = None
    raw: str | None = None        # verbatim model output for audit


@dataclass
class TransitionRecord:
    episode_id: str
    step_idx: int
    task: str
    source: str                   # mwm_html_closedloop / os_genesis / injected / real_pool
    screen_t_path: str
    screen_t_hash: str
    action: Action
    screen_t1_path: str | None = None
    screen_t1_hash: str | None = None
    html_t1_path: str | None = None
    html_t1_hash: str | None = None
    geometry: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=dict)      # temp, logprobs, entropy
    model_versions: dict[str, str] = field(default_factory=dict)
    features: dict[str, Any] = field(default_factory=dict)      # FEATURE_COLUMNS_V0 subset
    injection: dict[str, Any] | None = None                     # operator, params, injected_at
    filter: dict[str, Any] | None = None                        # judge_id, score, passed
    route: str | None = None                                    # keep / repair / recollect
    pipeline_version: str = PIPELINE_VERSION
    created_at: float = field(default_factory=time.time)

    def to_json_line(self) -> str:
        d = dataclasses.asdict(self)
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def from_json_line(line: str) -> "TransitionRecord":
        d = json.loads(line)
        d["action"] = Action(**{
            **d["action"],
            "point_shot": tuple(d["action"]["point_shot"]) if d["action"].get("point_shot") else None,
            "point_norm": tuple(d["action"]["point_norm"]) if d["action"].get("point_norm") else None,
        })
        return TransitionRecord(**d)

    def set_features(self, **kv: Any) -> None:
        unknown = set(kv) - set(FEATURE_COLUMNS_V0)
        if unknown:
            raise KeyError(f"unknown feature columns {sorted(unknown)}; "
                           "add to FEATURE_COLUMNS_V0 first (append-only)")
        self.features.update(kv)


class ManifestWriter:
    """Append-only JSONL manifest; one line per transition."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")

    def append(self, rec: TransitionRecord) -> None:
        self._f.write(rec.to_json_line() + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "ManifestWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def read_manifest(path: str) -> Iterator[TransitionRecord]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield TransitionRecord.from_json_line(line)


class BudgetLedger:
    """Real-query accounting, incremented at the draw site (doc Step 4)."""

    def __init__(self, path: str):
        self.path = path
        self.real_query_count = 0
        self.verifier_call_count = 0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            self.real_query_count = d.get("real_query_count", 0)
            self.verifier_call_count = d.get("verifier_call_count", 0)

    def charge_real_query(self, n: int = 1) -> None:
        self.real_query_count += n
        self._save()

    def charge_verifier_call(self, n: int = 1) -> None:
        self.verifier_call_count += n
        self._save()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "real_query_count": self.real_query_count,
                    "verifier_call_count": self.verifier_call_count,
                    "updated_at": time.time(),
                },
                f,
            )
