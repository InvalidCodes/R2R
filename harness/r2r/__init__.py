"""R2R harness: repair-or-recollect routing for synthetic GUI trajectories.

Module map (doc section in parentheses, see ../idea_R2R.md):
  coords     - single-point coordinate conversion, the only place px math lives (7.6)
  sanitize   - untrusted world-model HTML -> renderable, offline, script-free (7.6)
  render     - deterministic Playwright renderer + element boxes + determinism check (Step 2, 7.6)
  inject     - 4 error-injection operators on transitions (3.5, 7.1)
  schema     - transition record, feature table v0, manifest + content hashing (Step 3, 7.6)
  rollout    - closed-loop driver: action model x world model via OpenAI-compatible APIs (Step 1, 7.5)
  judge      - GPT-5.4-style filter interface + judge-swap agreement protocol (Step 1)
  partition  - deterministic real-pool splits: recollect-half / eval-half (7.1)
  download   - HF asset fetch commands (7.5)
"""

PIPELINE_VERSION = "0.1.0"
