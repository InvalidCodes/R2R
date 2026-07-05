# R2R Harness

Repair-or-recollect routing for synthetic GUI trajectories. Research plan lives
in [`../idea_R2R.md`](../idea_R2R.md); module ↔ doc-section map is in
[`r2r/__init__.py`](r2r/__init__.py).

## Setup (dev box, no GPU needed)

```bash
cd harness
uv venv && source .venv/bin/activate
uv pip install -e '.[dev,cloud]'
playwright install chromium          # renderer tests; skipped if absent
pytest                               # pure-python tests run everywhere
```

## Gate checklist (2026-07-10, doc 7.5 go/no-go)

1. **Closed-loop rollout produces trajectories**
   ```bash
   # on the A100 box: one model per card
   CUDA_VISIBLE_DEVICES=0 vllm serve xwk123/MobileWorld-html-8B  --port 8002
   CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-VL-8B-Instruct   --port 8001
   python -m r2r.rollout --init-png <androidcontrol_first_frame.png> --task "..."
   # loop logic testable anywhere first: python -m r2r.rollout --stub
   ```
2. **Renderer determinism** (same HTML, two machines, zero element-box drift)
   ```bash
   python -m r2r.render tests/fixtures/sample.html --check-determinism
   docker build -f docker/renderer.Dockerfile -t r2r-renderer .
   docker run --rm --network none --read-only --tmpfs /tmp \
     -v "$PWD/out:/out" r2r-renderer /out/page.html --check-determinism
   ```
3. **Filtered raw arm reproduces offline drop** — rollout at scale → `r2r.judge`
   filter → SFT (external recipe) → AndroidControl offline eval; expect the
   click-collapse artifact (x≈499-style).

## Day-1 TODOs (blocking fidelity, not structure)

- [ ] `download.py --only mwm-dataset` on the A100 box (**156 GB**), read the
      "other" license terms; OS-Genesis is MIT.
      If a large HF file download drops mid-stream, rerun the same command; the
      downloader retries transient network errors and writes back into the same
      `data/hf/<asset>` directory so Hugging Face can resume partial files.
      For unstable links, lower concurrency, e.g. `--max-workers 2`.
- [ ] Inspect `GUI-agent-main/` scripts inside the MWM dataset — replace
      `ACTION_PROMPT` / `WORLD_PROMPT` in `rollout.py` and `JUDGE_PROMPT` in
      `judge.py` with the exact templates (card + appendix D).
- [ ] Verify render geometry against the card's 1:1 note (`coords.MWM_1TO1`
      vs `PIXEL_LIKE`).
- [ ] Count transitions in the dataset tarballs vs Table 1's 80,221.
- [ ] Partition GUI-Odyssey / unused AndroidControl/AITZ ids via
      `python -m r2r.partition` and commit the split JSONs (doc 7.1 纪律 3).

## Two-A100 plan (doc 7.6)

- rollout: one model per card (commands above), batch across episodes;
  pilot 10–20K transitions for the gate, scale later.
- gate SFT: full-param across both cards (FSDP/ZeRO-3 + 8-bit Adam + grad
  checkpointing); run one LoRA control on the same data — if LoRA reproduces
  the offline-drop direction, all post-gate arms standardize on LoRA.
- full arm matrix (~60 SFT runs + ~60 online evals) is still tight on two
  cards (LoRA stream ≈1 week, and online-eval serving needs a card) — rent ~4
  cards for the sweep week (7/14–7/21) after the gate passes.
- judge = **GPT-5.4 API** (same as MWM; `filter.judge_id` logged); the swap
  protocol in `r2r.judge` stays as a budget fallback. Never on the A100s.
