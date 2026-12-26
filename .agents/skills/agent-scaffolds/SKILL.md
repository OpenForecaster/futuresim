---
name: agent-scaffolds
description: Use when choosing, wiring, or modifying futuresim agent scaffolds, including Basic, AllQ, AllQD, Qwen-native, and MinimalHarness CLI harness variants.
---

# Agent Scaffolds

Use this skill for scaffold selection, scaffold routing in `scripts/run_forecast_sim.py`, and model-specific prompt or tool-loop variants.

## Workflow

1. Start with [references/scaffold-map.md](references/scaffold-map.md) for the explicit scaffold-to-class mapping.
2. Read [references/model-specific-notes.md](references/model-specific-notes.md) for Qwen-specific behavior and launch knobs.
3. Keep scaffold routing explicit. Do not infer scaffold class from the model name.
4. If the change affects prompt semantics, scoring text, or loop behavior, also use `forecast-architecture`.
5. Validate with a small run that clearly exercises the chosen scaffold.

## Repo Conventions

- Shared config fields should stay reusable across scaffolds when possible.
- **Base scaffolds (`basic` / `allQ` / `allqd`) now require chat tools.** For Qwen3 on vLLM, enable tools and use `hermes`; for Qwen3.5, enable tools and use `qwen3_coder`. `qwenbasic` / `qwenallq` remain thin Qwen-named wrappers. Details: [references/model-specific-notes.md](references/model-specific-notes.md).
- Native Qwen scaffolds may change tool-call formatting, but should preserve comparable simulation semantics.
- Warmup and memory knobs are scaffold-level controls, not model-name heuristics.
- MinimalHarness `prompt_mode: "no_memory"` configs should keep `handholding_version: "v1"` unless the user explicitly asks otherwise. For Claude Code no-memory runs, allow Bash/Read for read-only inspection, but keep native Write/Edit-style tools disallowed so durable state changes go through forecast MCP submissions.
- MinimalHarness code layout: `agent.py` is the driver (day loop, respawn/resume policy, predictions); `sandbox.py`, `workspace.py` and `warmup.py` are mixins of `MinimalHarnessAgent`; each CLI is one `HarnessBackend` subclass in `backends/<name>.py`, registered in `backends.BACKENDS` and built as `agent.backend`. A backend sets class flags (`returns_immediately`, `fresh_session_modes`, `mcp_over_http`, `agent_dir_at_host_path`, `exposed_files`) and implements `start()`, plus `resume()`, `after_day()`, `sandbox_mounts()` and `install_binds()` as needed. Launch through `HarnessBackend.launch`, which sandboxes the command and starts it in its own process group (the day-end drain kills that group). Put harness-specific logic in its backend, not in `if harness_backend == ...` branches in the driver or mixins.
- Sandboxed MinimalHarness Claude Code runs never mount `~/.claude` (it holds other runs' transcripts); they use a per-agent `CLAUDE_CONFIG_DIR` under the agent dir. Native Anthropic runs therefore need a long-lived token from `claude setup-token`, saved as `CLAUDE_CODE_OAUTH_TOKEN` in gitignored `configs/claude_code_auth_token.py` or the environment; launch fails fast without it.
- Sandboxed MinimalHarness runs mount the agent dir at a neutral `/agent` (cwd `/agent/workspace`) and per-agent scratch dirs under `/run/{mcp,egress,codex,opencode,muse,agy}`, so the run dir's name (sim, model, split, timestamp) never reaches the model. Only part of the agent dir is bound: `workspace/` (rw), plus the harness's own files (claude_code: `claude_config/`, `mcp_config.json`, `system_prompt.md`; dsh: `dsh_home/`, `dsh_patch.json`). `state.json`, `signals/` and the driver logs stay host-side (state.json's resolution events carry `source_split`), so model-facing prompts must point at `market.csv`, never state.json; a new harness file the model needs must be added to its backend's `exposed_files`. Any host path handed to a harness (CLI arg, env var, config file, wrapper script) must go through `_sandbox_path`; prime_agent is the exception and keeps realpaths (its kernel venv has an editable install under the agent dir).
- MinimalHarness allows subagents for every model by default: Claude Code's `Agent` tool, OpenCode's `task` tool, and Codex `multi_agent` (Codex disables it only in `prompt_mode: "static_search"`). Codex's default `<multi_agent_mode>` hint tells GPT-6.x not to spawn sub-agents unless the user asks, so no Q3v6/v7 GPT run used them. `CodexBackend.start` therefore overrides it with a neutral permission through `-c features.multi_agent_v2.multi_agent_mode_hint_text=...`. Check the change with `codex debug prompt-input -c model=... hi`. `codex exec --json` (`codex_stdout.jsonl`) streams only the root thread: no `spawn_agent` calls, no sub-agent work. Every thread's rollout (sub-agents carry `parent_thread_id`) is copied daily from node-local CODEX_HOME into host-side `<agent_dir>/codex_sessions/`. Codex runs launched before 2026-11-13 lost their sub-agent transcripts; `search_usage.json` and the `ListToolsRequest` count in `mcp_relay.log` still show the activity. Do not set `claude_code_disable_subagents: true` in new configs; older configs that set it record how those runs were made. For an explicitly requested no-subagent arm, pass `--set defaults.claude_code_disable_subagents=true`: it disallows Claude Code's `Agent` and `Workflow` tools (CC 2.1.309 lists `Agent` as `Task` in its init tools; `--disallowedTools Agent` removes it). For Codex, pass `--set defaults.codex_disable_subagents=true`. GPT-6.x gets its sub-agent tools from `multi_agent_version` in its model-catalog entry, and no `--disable`/`features.*` flag removes them (codex 0.163). So `CodexBackend.start` writes `codex debug models` minus the `multi_agent_*` fields to `<CODEX_HOME>/model_catalog.json` and passes `-c model_catalog_json=...`. To check: `codex exec` asked to list its tools has no `spawn_agent`/`send_message`/`followup_task`/`wait_agent`/`list_agents`/`interrupt_agent`.
- The forecast MCP tools are sync, so the server answers one call at a time and parallel subagents' calls queue. If a client cancels a request that is still queued, the mcp 1.25 server's session ends, and every later call returns "Not connected".
  - opencode's forecast MCP entry therefore sets `timeout` to 24h. Without it, opencode uses the MCP SDK's 60s default and cancels queued calls; that crashed a Q3v8 Inkling run on day 0 (2026-11-16, opencode 1.4.11).
  - Claude Code's MCP tool timeout is effectively unlimited.
- Day-advance feedback is the same for every MinimalHarness backend: the v2/v3 handholding reminders plus the "RESULTS SINCE YOUR LAST SESSION / YOUR CUMULATIVE PERFORMANCE" recap (`prompt.build_feedback_recap`).
  - Blocking backends (claude_code, opencode, agy, dsh_persistent) get it as the return value of MCP `next_day`.
  - Respawn-per-day backends (codex, muse, prime_agent, default dsh) get it appended to the new-day prompt by `MinimalHarnessAgent._next_day_suffix`. The running totals live in the driver, because each relaunch gets a fresh MCP server.
  - After a job restart the totals start empty, so the first recap lists every earlier resolution. The cumulative line is still correct. Claude Code behaves the same way.
  - Respawn backends launched before 2026-11-22 got no recap, which includes every Q3v8 Sol/Gemini/Muse seed. They had to read `ground_truth` from market.csv themselves.
- `harness_backend: "muse"` runs Meta's Muse CLI (`muse exec --json`). Like codex it is respawned each day, but every day resumes one session (`--session-id` = uuid5 of the agent dir), so context carries over the way `codex_resume` does.
  - `muse_path` must name the versioned `~/.local/bin/muse-bin-<ver>`, not the `muse` launcher, because the launcher's self-update deletes the other binaries.
  - `MuseBackend.home` copies the binary into a node-local scratch HOME mounted at `/run/muse`. It also copies `~/.config/muse/auth.json` (the `muse login` subscription) there, with the user's email and name stripped.
  - `--yolo` trusts the workspace. That unlocks `subagent_spawn` and the AGENTS.md rules; bwrap is the sandbox.
  - Web tools are off (`--disable-web-tools`, `MUSE_WEB_SEARCH_MODE=off`). Under network isolation Muse honours the egress proxy and needs only `api.meta.ai:443` (checked 2026-11-14 on Muse 1.4.20).
  - Sessions are copied daily to `<agent_dir>/muse_sessions/`. The session and Muse's file memory live only in the scratch HOME, so `--resume` in a new job starts a fresh Muse session.
- `harness_backend: "agy"` runs Google's Antigravity CLI (`agy -p --output-format stream-json`) as one persistent session, like claude_code: MCP `next_day` blocks until the driver advances the day.
  - agy cuts MCP tool calls off at 3 minutes by default ("MCP tool call to server "forecast" timed out after 3m0s"), and a day advance can take longer. `AgyBackend.start` therefore sets the forecast server's `timeoutSeconds` in `mcp_config.json` to the run's `timeout_seconds` (honoured by agy 1.5.9, checked 2026-12-09 with a 200 s tool call).
  - If agy exits before `next_day`, `_wait_for_next_day` relaunches it (up to 3 times a day) with the claude_code "Simulation resumed at …" prompt. agy picks the conversation id itself, so `AgyBackend.start` reads it from the first `init` event in `agy_stdout.jsonl` and passes `--conversation`.
  - agy runs launched before 2026-12-09 (every earlier Q3v8 Gemini seed) were relaunched daily instead, resuming one conversation with a "Simulation advanced to …" prompt; from 2026-11-22 that prompt carried the recap.
  - `model` is an agy slug whose suffix is the effort (e.g. `gemini-4-argon-high`; `agy models` lists them). `agy_path` names the pinned `~/.local/bin/agy-<ver>`. `AGY_CLI_DISABLE_AUTO_UPDATE=true` is set.
  - `AgyBackend.home` copies the binary and the login's `~/.gemini/antigravity-cli/antigravity-oauth-token` (0600, never print it) into a node-local scratch HOME mounted at `/run/agy`. `DBUS_SESSION_BUS_ADDRESS` is unset so agy uses that file rather than the keyring.
  - The system prompt is `workspace/AGENTS.md`, loaded as workspace rules. MCP goes in `~/.gemini/config/mcp_config.json`; the model calls tools through `call_mcp_tool` after reading schemas from `~/.gemini/antigravity-cli/mcp/forecast/`. `--dangerously-skip-permissions` turns approvals off; bwrap is the sandbox.
  - `search_web` is grounded server-side, so the egress proxy can't block it, and no setting or permission removes it. A PreToolUse hook in `~/.gemini/config/hooks.json` denies it and the other web tools; subagents included (checked 2026-11-16 on agy 1.5.9). The model still sees `search_web` and gets the denial back. Permission deny rules hide `read_url_content` and the browser tools.
  - Subagents are on by default (Neon fans out with `run_workflow` almost every day). For a no-subagent arm, pass `--set defaults.agy_disable_subagents=true`. A second hook group then denies `run_workflow`, `invoke_subagent`, `define_subagent`, `manage_subagents` and `swarm`. agy has no setting that removes them: permission rules only cover command/file/mcp/url, and `--settings` rejects unknown keys. As with `search_web`, the model still sees these tools and gets the denial back (checked 2026-11-21 on agy 1.5.9).
  - Under network isolation agy needs `daily-cloudcode-pa.googleapis.com`, `www.googleapis.com` (startup eligibility check) and `oauth2.googleapis.com` (token refresh). Telemetry (`play.googleapis.com`), `aicode.googleapis.com` and `lh3.googleusercontent.com` can stay denied.
  - Every conversation's `brain/<id>/.system_generated/logs/transcript_full.jsonl` (subagents too) is copied daily to `<agent_dir>/agy_conversations/<id>.jsonl`.
- `harness_backend: "opencode"` with `model: "tinker/<tinker id>"` (e.g. `tinker/thinkingmachines/Inkling-2-Small:peft:262144`) goes to Thinking Machines' Tinker OpenAI-compatible endpoint, not OpenRouter.
  - The key is `TINKER_API_KEY` from gitignored `configs/tinker_api_key.py`. opencode.json holds only `{env:TINKER_API_KEY}`.
  - `limit.context` comes from the ID's `:peft:<n>` suffix (64K without one), so opencode compacts before Tinker rejects the prompt.
  - `opencode_reasoning_effort` reaches the wire as `reasoning_effort`, which Tinker validates against `none|minimal|low|medium|high|xhigh|max` (checked by loopback capture and a live probe on 2026-11-16, opencode 1.4.11).
  - Egress needs only `tinker.thinkingmachines.dev:443`.
  - minimalHarness agent ids replace `:` with `_`, because socat reads a `:` in the MCP socket path as an extra address parameter.
- Claude Code (`harness_backend: "claude_code"`) can also use Tinker. Set `anthropic_base_url: "https://tinker.thinkingmachines.dev/services/tinker-prod/anthropic/api"` (Tinker's beta Anthropic Messages endpoint) and a bare Tinker model ID (no `tinker/` prefix).
  - The launcher passes `TINKER_API_KEY` as `ANTHROPIC_AUTH_TOKEN`. `tinker.thinkingmachines.dev:443` is in `DEFAULT_EGRESS_ALLOWLIST`.
  - Claude Code sends `thinking: adaptive` and `output_config.effort` from `claude_effort`; Tinker treats `max` as `xhigh`.
  - Subagent requests get `thinking: disabled` (same effort) unless the model id contains a key of `clientDataCache.cedar_lagoon` in the config dir's `.claude.json`. Native runs receive that remote list from Anthropic's bootstrap, and native Opus 5.5 subagents do think. Gateway runs never receive it.
    - Tinker rejects disabled thinking for Kimi-K3.1-Pro and GLM-5.3 with `400 reasoning_effort is not supported ... accepts one of: low, high, max`, so every Agent call in Q3v8 Kimi r00 failed. (GLM-5.3: live check 2026-11-18.)
    - `claude_code_subagent_thinking: true` writes the lowercased model id into that list in the per-agent `.claude.json` at each launch (sandboxed runs only).
    - Checked offline on 2026-11-18 (CC 2.1.170, loopback capture): the subagent then sends `thinking: adaptive`, and other model ids are unaffected.
  - An Agent call can name a model alias: `sonnet`, `haiku` or `opus`. Explore defaults to `haiku`. Claude Code resolves an alias to a Claude id, which a gateway can't serve. Tinker answers with `Sampling is not supported for claude-sonnet-4-6`; 10 of the ~96 Agent calls in Q3v8 Kimi r01 (first launch) failed that way.
    - Since 2026-11-18, every `anthropic_base_url` run (DeepSeek, z.ai, OpenRouter, Tinker) sets `CLAUDE_CODE_SUBAGENT_MODEL=inherit`, so all subagents run on the run's own model.
    - Checked offline on 2026-11-18 (CC 2.1.170, loopback capture). Without the setting, the requests went out as `claude-sonnet-4-6` and `claude-haiku-4-5` with thinking disabled. With it, both carried the run's id, with adaptive thinking when combined with `claude_code_subagent_thinking`.
  - Set `claude_code_auto_compact_window: 200000` (passed as `CLAUDE_CODE_AUTO_COMPACT_WINDOW`). Without it, Claude Code 2.1.170 never auto-compacts here.
    - Its local auto-compact paths are gated on remote feature flags, which a sandboxed gateway run never gets.
    - The Q3v8 Inkling seeds r00 and r01 overflowed Tinker's 262,144 limit on day 0 and then failed every relaunch.
    - With the variable set, Claude Code uses min(value, 200K) for non-Claude IDs, minus 20K output reserve, and compacts 13K below that: about 167K tokens. The minimum value is 100K, so a bare 64K Tinker ID can't be protected this way.
    - This was checked offline on 2026-11-16 with `--debug`. The `autocompact: ... effectiveWindow=180000` line appears only when the variable is set.
  - The DeepSeek and GLM Claude Code configs leave it unset and rely on their 1M windows (Q3v8 runs reached 716K tokens without compacting). Setting it there would change those runs' behaviour.

## Ask The User When

- A scaffold choice affects benchmark comparability.
- You are introducing a new scaffold rather than extending an existing one.
- A model-specific optimization would make comparisons with the base scaffold ambiguous.
