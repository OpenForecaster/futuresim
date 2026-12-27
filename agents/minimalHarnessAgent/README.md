# MinimalHarnessAgent

`minimalHarnessAgent` lets Futuresim run an external coding-agent CLI as a
forecasting agent while Futuresim keeps ownership of dates, questions,
market snapshots, scoring, article visibility, search date caps, and prediction
submission.

`MinimalHarnessAgent(...)` is the entrypoint for every harness. It owns the
day loop, the MCP server and the sandbox, and hands the CLI-specific parts to
the backend selected by `MinimalHarnessConfig.harness_backend`.

## Runtime Shape

Before each day the environment stages that day's visible articles into
`workspace/articles/` (see `article_workspace_config()`). On each `act()` call
the agent then:

1. Updates the per-agent workspace and internal state.
2. Writes `state.json` for the MCP server.
3. Starts the host MCP relay and optional sandbox/egress proxy when configured.
4. Starts the selected CLI, signals the running session to move on, or
   relaunches it if the backend exits after each day.
5. Waits for `submit_forecasts` / `next_day` signals written by the MCP server.
6. Returns Futuresim `PredictionSubmission` objects to the environment.

The CLI sees the workspace. Driver/MCP coordination files live in the internal
run directory and are not meant to be edited by the model.

## File Map

- `__init__.py`: lazy exports of `MinimalHarnessAgent` and `MinimalHarnessConfig`.
- `agent.py`: `MinimalHarnessAgent`. Owns lifecycle, config validation, the
  day loop, signal waiting, `state.json`, and cleanup. Mixes in the three
  modules below and delegates CLI specifics to `self.backend`.
- `workspace.py`: `WorkspaceMixin`. Bootstrap seeding, the system prompt file,
  per-agent `market.csv`, and active-memory snapshot dates.
- `sandbox.py`: `SandboxMixin`. Builds the `bwrap` sandbox, the MCP relay and
  the optional network-isolated egress bridge. Keeps repo data, datasets, raw
  search indices, sibling runs, and non-harness home dirs hidden from the model.
- `warmup.py`: `WarmupMixin`. `warmup` / `static_search` modes: one fresh
  harness run per question, plus log aggregation.
- `config.py`: `MinimalHarnessConfig`, `DEFAULT_EGRESS_ALLOWLIST`, and
  `FULL_PROMPT_MODES`.
- `mcp_server.py`: FastMCP server exposed to the CLI. Provides `search_news`,
  `submit_forecasts`, `next_day`, and the active-memory2 memory tools. Heavy
  imports are lazy so the MCP handshake stays fast.
- `sandbox_common.py`: socat/egress helpers shared with other integrations.
- `egress_proxy.py`: host-side allowlist proxy for `network_isolation=True`.
  Handles HTTP CONNECT/proxy traffic and raw-forwards the local embedding server.
- `static_search.py`: static-search cache helpers for the warmup ablation.
- `backends/`: one module per harness CLI (see below). `backends/base.py`
  holds `HarnessBackend`, the hook surface every backend implements, and
  `backends/__init__.py` the `BACKENDS` registry.
- `prompts/`: prompt builders.
  - `prompt.py`: default system prompt (also `max_search`) and the warmup prompt.
  - `prompt_no_memory.py`: `prompt_mode="no_memory"`.
  - `prompt_active_memory.py`: daily fresh-context prompt for `active_memory`.
  - `prompt_active_memory2.py`: daily and memory-update prompts for `active_memory2`.

## Backends

Set `harness_backend` in config:

```yaml
defaults:
  harness_backend: "codex"        # any key of backends.BACKENDS
  prompt_mode: "default"          # see prompt modes below
```

| `harness_backend` | Module | CLI |
|---|---|---|
| `claude_code` | `backends/claude_code.py` | Claude Code |
| `codex` | `backends/codex.py` | Codex CLI (`codex exec`), relaunched each day, resuming one thread (`codex_resume`, default on) |
| `opencode` | `backends/opencode.py` | OpenCode |
| `prime_agent` | `backends/prime_agent.py` | prime-agent, MCP over loopback HTTP, relaunched each day |
| `dsh` | `backends/dsh.py` | dsh, one persistent session (`dsh_persistent`, default on) |
| `muse` | `backends/muse.py` | Muse CLI, relaunched each day |
| `agy` | `backends/agy.py` | Antigravity CLI |

A backend subclasses `HarnessBackend` and owns only CLI-specific behavior:

- `start()`: build the command and environment and launch the CLI
- `resume()`: relaunch after the CLI exited before `next_day`
- `after_day()`: copy transcripts out of node-local scratch
- `sandbox_mounts()` / `install_binds()`: what the sandbox must expose
- class flags: `returns_immediately`, `fresh_session_modes`,
  `mcp_over_http`, `agent_dir_at_host_path`, `exposed_files`

Shared Futuresim semantics belong in `agent.py` or a mixin, not in one
backend, unless the behavior is truly backend-specific. To add a harness,
write a `HarnessBackend` subclass and add it to `BACKENDS`.

## Prompt Modes

- `default`: persistent-ish CLI workflow with the shared system prompt and MCP
  tools. Resume behavior depends on backend resume flags.
- `max_search`: `default` plus an instruction on the first day to search
  thoroughly before forecasting.
- `no_memory`: no persistent memory prompt variant. Useful for clean ablations.
- `active_memory`: fresh CLI session per day. The prompt asks the model to read
  prior memory files and write today's memory files before `next_day`.
- `active_memory2`: fresh CLI session per day, but memory is managed through MCP
  tools. The MCP server loads prior memory and saves today's memory on
  `next_day`.
- `warmup`: fresh session per question during explicit warmup.
- `static_search`: warmup shape with one precomputed title-search result and
  only forecast submission enabled.

The last four (`FULL_PROMPT_MODES`) need a backend with
`fresh_session_modes = True`: currently `claude_code`, `codex`, and `opencode`.

## Sandbox And Data Visibility

With `sandbox=True`, the CLI runs under `bwrap`. The model sees only the
workspace, internal coordination dir, harness runtime state, required OS files,
and the MCP/egress socket dirs. The Futuresim repo, datasets, raw search
indices, sibling simulation outputs, and most of `/home` remain hidden.

Search runs through MCP. In sandboxed mode the MCP server stays host-side, so
the CLI cannot open LanceDB/search files directly or bypass the date cap.
Articles are exposed incrementally in `workspace/articles/`; sandboxed runs use
hardlinks plus a read-only bind so `articles_base` stays hidden and source files
cannot be modified through the sandbox. Set `stage_articles: false` to give the
model no articles folder at all (search only).

With `network_isolation=True`, `bwrap` uses a private network namespace and the
CLI reaches only configured egress targets through the host allowlist proxy.
The local embedding server is exposed separately through a raw socket forward.

## Adding Or Changing Code

Use the smallest module that owns the behavior:

- shared simulation lifecycle: `agent.py`
- workspace/state files: `workspace.py`
- MCP relay, filesystem and network isolation: `sandbox.py`
- per-question warmup: `warmup.py`
- backend launch/resume quirks: the backend module in `backends/`
- prompt wording: the matching `prompts/prompt*.py` file
- config surface: `config.py`

After edits, at minimum run:

```bash
python -m py_compile agents/minimalHarnessAgent/*.py agents/minimalHarnessAgent/backends/*.py
```
