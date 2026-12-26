# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Skills

Before making ANY code changes, invoke ALL matching skills from `.agents/skills/` (the git-tracked source of truth). This is not optional — read the skill references before writing code. Claude Code loads project skills from `.claude/skills/`, so link them once per clone: `mkdir -p .claude && ln -s ../.agents/skills .claude/skills` (`.claude` is gitignored).

- Create a new skill only when it captures an important recurring pattern or repo-specific workflow that future coding agents really need to know. If the guidance is minor, one-off, or obvious from the code, do not make a skill for it.
- When an important breaking change makes an existing skill outdated, update that skill in the same coding-agent session so the repo guidance stays current.

## Futuresim Agent Guide

This repo is shared across multiple users and clusters. Optimize for collaboration first.

- Do not reward hack by making dummy files or something. When in doubt, please just ask the user, unless the user explicitly told you to keep going until something is fixed, in which case please take rational decisions and raise anything suspicious you might have done to the user later.
- When a design choice has real tradeoffs, ask the user for a preference with concise evidence from the repo instead of hedging or silently picking a path.
- Explain changes clearly and concisely so collaborators can learn the codebase quickly.

- Prefer minimal, clean, easy-to-understand implementations. We will add complexity only as we need it.
- Avoid unnecessary helper layers, `try/except`, or `if/else` bloat when a simpler structure works.
- When classes inherit from higher up classes, sometimes it might be best to make changes to the highest level of class (when it makes sense) and just propagate it to lower ones. In other words, I always want the most modular change possible instead of code bloat.
- Do not add unnecessary function indirection, preferring to write the logic where its used directly unless its really being reused somewhere else.

- Do not commit user-specific absolute paths when a repo-relative path or `FSIM_*` env var can be used.
- For files inside the repo, derive paths from `__file__` or `$BASH_SOURCE` instead of `/home/<user>/futuresim`.
- For external data, models, logs, caches, and cluster storage, use the shared `FSIM_*` variables from `.env`.
- Do not commit concrete `restart_from` run directories in shared configs. Pass them with `--set restart_from=...` or keep them local.
- Preserve multi-cluster behavior when editing `configs/`, `mpi_scripts/`, `pathing.py`, or other path-sensitive code.
- Before editing path-sensitive code, use the repo skill at `.agents/skills/collaboration-paths/`.

## Shared Instructions

All shared project instructions live in [AGENTS.md](AGENTS.md). Read and follow it — it is the canonical source of project conventions maintained by all collaborators.

## Setup and Commands

```bash
# Install (requires uv, Python 3.12, Linux x86_64)
uv sync
source .venv/bin/activate
cp .env.example .env  # then fill in FSIM_* paths and API keys

# Run a simulation
python scripts/run_forecast_sim.py \
 --start_date 2025-04-01 --end_date 2025-04-05 --sim_name test_run

# Run from YAML config
python scripts/run_forecast_sim.py --config configs/shared/default_sim.yaml

# Resume from last checkpoint
python scripts/run_forecast_sim.py --resume /path/to/output_dir

# Restart from a specific day
python scripts/run_forecast_sim.py \
 --restart_from /path/to/original/run --restart_from_day 2025-04-05

# Submit HTCondor cluster jobs
python mpi_scripts/run_sim/submit_sim.py --config configs/shared/default_sim.yaml --runs 3
```

## Architecture

### Core Loop (`environment/env.py`)
`SimulationEnvironment` runs a daily loop: resolve maturing questions → compute scores → call each agent's `act()` → log shared simulation results. Thread-safe via locks. Agents interact through `SimForecastInterface`, which primarily exposes market snapshot paths, submission/history access, cadence metadata, and env-computed scoring/resolution context. Query/search prompt logic and per-agent transcript logging live in the scaffolds under `agents/`.

### Agent Variants (`agents/`)
- **BaseAgent** (`base.py`): Abstract class. `act(doc_interface, forecast_interface, current_date) -> List[actions]`.
- **BasicAgent** (`basicAgent/agent.py`): Standard day-by-day agent with optional memory and search. This is the largest file (~39KB) — handles LLM prompting, action parsing, memory snapshots.
- **AllQAgent** (`allQAgent/agent.py`): Warmup variant — Day 0 iterates through ALL questions (parallelized), then standard BasicAgent behavior on subsequent days.
- **AllQDailyAgent**: Every day predicts on each question sequentially, no DataFrame queries.
- **QwenBasicAgent/QwenAllQAgent** (`qwenAgent/`): vLLM Chat Completions with native `tool_calls` — **intended for Qwen3.5** (`qwen3_coder` parser). **Qwen3** should use `BasicAgent`/`AllQAgent` scaffolds with `vllm_enable_tools: true` and `vllm_tool_call_parser: hermes` (see `.agents/skills/agent-scaffolds/references/model-specific-notes.md`).
- **MinimalHarnessAgent** (`minimalHarnessAgent/`): Runs an external coding-agent CLI (Claude Code, Codex, OpenCode, prime_agent, dsh, Muse, agy) as the forecaster. The driver owns the day loop, the forecast MCP server, and the sandbox; each CLI is one backend in `minimalHarnessAgent/backends/`. See `agents/minimalHarnessAgent/README.md`.

### Scoring (`environment/scoring/`)
Brier score (`1 - Σ(p_i - y_i)²`), peer score (`100 × (my_score - avg_others)`), time-weighted peer score. Answer matching uses LLM-based semantic matching with Union-Find for transitive closure (`environment/ansmatching.py`).

### Search Infrastructure (`agents/search_tools/`)
LanceDB-powered hybrid search (semantic + keyword via tantivy) over CommonCrawl news articles, with Qwen3-Embedding-8B embeddings. `search_backend` can instead select a web backend (`exa`, `perplexity`, `parallel`, `brave`, `openreward`). Setup docs in `agents/search_tools/README.md`.

### Datasets (`environment/datasets/`)
- `openforesight.py`: OpenForesight question loader
- `custom.py`: local CSV, JSONL, JSON, or Parquet questions (see "Custom Data" in `README.md`)

### Configuration (`configs/`)
YAML files with sections: `restart_from/restart_from_day`, `sim_name`, `start_date/end_date`, `dataset/dataset_path/split`, `search_db/embedding_model`, `matching` (answer matching backend), `defaults` (provider, scaffold, memory, temperature), `agents` (list with model overrides), `resources` (HTCondor GPU/CPU/memory/bid).

### Cluster Submission (`mpi_scripts/`)
HTCondor job wrapper for simulations. Main entry: `mpi_scripts/run_sim/submit_sim.py`, which writes a per-run config and submits `run_sim.sh`.

## Key Design Decisions

- Agents submit predictions as `{outcome_string: probability}` dicts, not indices — outcome strings are semantically matched at resolution time.
- The "Other" outcome absorbs unassigned probability mass (1 - sum of explicit predictions).
- Memory is per-agent, per-day, stored as YAML-structured documents (v2) or plain text. Memory state is snapshotted at end of each day for resume/restart.
- The primary entry point `scripts/run_forecast_sim.py` handles both single-agent CLI args and multi-agent YAML configs.
- API keys are loaded from `.env` at project root (never committed).

## Output Structure

Results go to `<base_dir>/<sim_name>/<timestamp>/`:
- `config.json` — run configuration
- `actions.jsonl` — all predictions and resolutions
- `daily_metrics.csv`, `test_daily_metrics.csv` — per-day per-agent scores
- `matcher.jsonl` — answer matching logs
- `agents/<agent_id>/model_outputs.jsonl` — cleaned model responses
- `agents/<agent_id>/model_raw_daily.jsonl`, `model_raw_warmup.jsonl` — full prompt + response
