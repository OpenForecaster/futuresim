# Resume And Restart

## Resume

Use `--resume <output_dir>` to continue an interrupted run in place.

- State is rebuilt from `actions.jsonl`.
- The simulation continues after the last finished day: the latest date in `actions.jsonl` or `daily_metrics.csv` (a day with no submissions appears only in the latter).
- Claude Code agents rejoin their logged session (`claude_code_resume`) only in `prompt_mode: default`; the other modes start a fresh session, as they do every day.
- Day 0 warmup is skipped because those predictions are already present in the restored history.

## Restart From A Specific Day

Use `--restart_from <old_dir> --restart_from_day YYYY-MM-DD` to create a new run directory that preserves everything before the restart day and replays the rest.

Current helper behavior:

- copies `actions.jsonl` entries before the restart day
- copies per-session memory snapshots before the restart day
- copies undated minimal-harness notes in `workspace/memory/` (`MEMORY.md`, `research/`, ...) and agent-written helpers in `workspace/scripts/` only when the restart day is the source run's last `sim_date`; an earlier restart day would leak later knowledge, so they are skipped. Set `restart_keep_notes: true` (e.g. `--set restart_keep_notes=true`) to copy them anyway when the source agent provably did no work after the restart day (e.g. every later turn failed on an API quota error)
- copies timing stats before the restart day
- copies `daily_metrics.csv` rows before the restart day
- copies `test_daily_metrics.csv` rows before the restart day
- copies `matcher_cache.json` when present (shared `FSIM_SIM_MATCHER_CACHE_DIR` caches are reused separately)

This is the normal way to preserve an expensive AllQ Day 0 warmup and rerun later days.

Keep `timegap_days` aligned with the original run when resuming or restarting. Resume state advances by that cadence, so changing it mid-run changes which wakeup date comes next.

## Shared Config Rule

Do not commit concrete `restart_from` run directories in shared configs. Pass them with `--set restart_from=...` or keep them local.

## Good Sanity Checks

- Confirm the restart day is the first day you actually want to recompute.
- Inspect the new output dir before launching the rerun.
- Spot-check that `actions.jsonl` still contains the expected warmup predictions.
