"""Common filter: GPT-5.4-style judge over collected imagined trajectories
(doc Step 1: 公共 filter), plus the judge-swap agreement protocol.

Judge identity is a logged pipeline field, not an assumption: any
OpenAI-compatible endpoint works (GPT-5.4, Qwen-family API, Gemini via proxy,
or a local vLLM).  Swapping judges requires:
  1. double-judge a shared sample (>=500 transitions) -> Cohen's kappa;
  2. re-check the filtered-raw arm still reproduces the offline-hurts direction;
  3. record judge_id in every record's .filter dict.

TODO(day-1): paste the exact appendix-D judge prompt from the MWM paper.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Iterable

from .schema import TransitionRecord

JUDGE_PROMPT = (
    "You are a strict data quality judge for mobile GUI agent trajectories. "
    "Given the task, the action, and the before/after screenshots, decide if "
    "this transition is coherent and useful for training. Reply with JSON: "
    "{\"score\": 1-5, \"pass\": true/false, \"reason\": ...}."
)  # TODO: replace with MWM appendix-D prompt verbatim


class JudgeClient:
    def __init__(self, base_url: str, model: str, judge_id: str | None = None,
                 api_key_env: str = "R2R_JUDGE_API_KEY", temperature: float = 0.0):
        from openai import OpenAI  # optional dep [cloud]

        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "EMPTY"))
        self.model = model
        self.judge_id = judge_id or model
        self.temperature = temperature

    def judge(self, rec: TransitionRecord) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": f"Task: {rec.task}\nAction: {json.dumps(rec.action.__dict__, ensure_ascii=False, default=str)}",
        }]
        for path in (rec.screen_t_path, rec.screen_t1_path):
            if path and os.path.exists(path):
                b64 = base64.b64encode(open(path, "rb").read()).decode()
                content.append({"type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"}})
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": JUDGE_PROMPT},
                      {"role": "user", "content": content}],
        )
        text = resp.choices[0].message.content or ""
        start, end = text.find("{"), text.rfind("}")
        try:
            parsed = json.loads(text[start:end + 1]) if start != -1 else {}
        except json.JSONDecodeError:
            parsed = {}
        return {
            "judge_id": self.judge_id,
            "score": parsed.get("score"),
            "passed": bool(parsed.get("pass", False)),
            "raw": text,
        }


def cohens_kappa(labels_a: Iterable[Any], labels_b: Iterable[Any]) -> float:
    """Two-rater Cohen's kappa over aligned label sequences."""
    a = list(labels_a)
    b = list(labels_b)
    if len(a) != len(b) or not a:
        raise ValueError("label sequences must be same non-zero length")
    n = len(a)
    cats = sorted(set(a) | set(b), key=str)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def agreement_report(results_a: str, results_b: str, key: str = "passed") -> dict[str, Any]:
    """Compare two judge-output JSONL files (aligned by episode_id/step_idx)."""
    def load(path: str) -> dict[tuple[str, int], Any]:
        out = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                out[(d["episode_id"], d["step_idx"])] = d[key]
        return out

    a, b = load(results_a), load(results_b)
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("no overlapping transitions between judge outputs")
    la = [a[k] for k in common]
    lb = [b[k] for k in common]
    return {
        "n": len(common),
        "agreement": sum(1 for x, y in zip(la, lb) if x == y) / len(common),
        "kappa": cohens_kappa(la, lb),
        "pass_rate_a": sum(map(bool, la)) / len(common),
        "pass_rate_b": sum(map(bool, lb)) / len(common),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="judge-swap agreement report")
    ap.add_argument("results_a")
    ap.add_argument("results_b")
    args = ap.parse_args()
    print(json.dumps(agreement_report(args.results_a, args.results_b), indent=2))


if __name__ == "__main__":
    main()
