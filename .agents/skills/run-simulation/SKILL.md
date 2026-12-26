---
name: run-simulation
description: Use when running, resuming, restarting, dry-running, or submitting futuresim simulations; choosing configs or output locations; or checking how results and logs are laid out.
---

# Run Simulation

Use this skill for `scripts/run_forecast_sim.py`, `mpi_scripts/run_sim/submit_sim.py`, and shared simulation configs.

## Workflow

1. Load repo env from `.env` and prefer `FSIM_*` paths. If you need to edit path-sensitive launch or config files, also use `collaboration-paths`.
2. Decide whether the task is a local run, HTCondor submit, `--resume`, or `--restart_from`.
3. Read [references/commands.md](references/commands.md) for the standard commands and env-backed locations.
4. Read [references/restarts.md](references/restarts.md) when the task touches warmup reuse, truncation, or state restoration.
5. Use the `agent-scaffolds` skill when the task involves choosing or changing scaffold behavior.
6. Validate with the smallest run that exercises the changed path: local smoke test, `--dry-run`, or one cluster run. Inspect `daily_metrics.csv` and `test_daily_metrics.csv` when split-specific metrics matter.

## Repo Conventions

- Shared configs are YAML-first. Use `--set key=value` for one-off overrides instead of editing committed configs for a single experiment.
- Scaffold selection is explicit. Model names do not auto-switch scaffold classes.
- `scripts/run_forecast_sim.py` writes run outputs under `FSIM_OUTPUT_BASE`.
- `mpi_scripts/run_sim/submit_sim.py` writes cluster logs under `FSIM_SIM_LOG_BASE`.
- The CLI default sim answer matcher is OpenRouter `anthropic/claude-haiku-5.5` (`--matcher`). Many shared configs, e.g. `configs/shared/default_sim.yaml`, still pin `deepseek/deepseek-v3.2`. Matcher cache keys do not include the model, so restarts that copy an older run's `matcher_cache.json` reuse that run's decisions for already-seen pairs.
- Every matcher call uses `MATCHER_MAX_TOKENS = 4096` (`environment/ansmatching.py`). Haiku 5.5 thinks by default on OpenRouter, and its hidden reasoning counts against `max_tokens`. Before 2026-12-09 the budget was 10/50 tokens, so hard pairs (name order, partial names) returned empty with `finish=length`. They were never cached and were scored as misses. Every Haiku-graded run from 2026-11-30 to 2026-12-09 has 49–102 such pairs; `--rescore` fixes them.
- Sim answer matching still falls back to per-run `matcher_cache.json`, but if `FSIM_SIM_MATCHER_CACHE_DIR` is set then `split: "test"` runs automatically reuse a shared `<matcher_slug>.json` and only merge back at run end. Non-test runs can opt in with top-level YAML `matcher_cache: {enabled: true, path: null}`.
- Resume mode skips Day 0 warmup because predictions are restored from `actions.jsonl`.
- `submit_sim.py`'s default `requirements` keeps jobs off B200 (`CUDACapability < 10.0`): the venv's torch has no sm_100 kernels, so the embedding server dies there and search silently falls back to keyword-only. A config that sets its own `resources.requirements` replaces the default, so keep that bound in it.
- `daily_metrics.csv` is session-based: one row per wakeup date. `test_daily_metrics.csv` mirrors it for test-only metrics.
- Minimal-harness Codex runs must keep native Codex web search disabled. Evidence should come through the date-capped MCP `search_news` tool and staged `articles/`, not Codex's live `web_search` tool.

## Ask The User When

- A config change would bake in a personal `restart_from` directory or cluster-specific path.
- There are multiple plausible scaffolds and the tradeoff is about methodology rather than code mechanics.
- A large cluster run is about to replace a cheap smoke test.
