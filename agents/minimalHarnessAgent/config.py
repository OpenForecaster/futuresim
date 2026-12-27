"""MinimalHarnessConfig and the shared harness constants."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional


@dataclass
class MinimalHarnessConfig:
    model: str = "claude-opus-4-6"
    timeout_seconds: int = 7200
    max_budget_usd: Optional[float] = None  # None = unconstrained
    search_db: str = ""
    # "" (LanceDB at search_db), "lancedb", "openreward", "brave", "exa",
    # "perplexity" or "parallel"; see mcp_server._ensure_search.
    search_backend: str = ""
    # OpenReward search endpoints; empty => FSIM_OPENREWARD_{SEARCH,FETCH}_URL
    # or the public defaults.
    openreward_search_url: str = ""
    openreward_fetch_url: str = ""
    # Run-wide cap on search_news calls the paid web backend answers, shared with
    # subagents and kept across relaunches (mcp_server._charge_search). Only
    # applies when search_backend is "exa", "perplexity" or "parallel" (the name
    # predates the last two); None = unlimited.
    max_exa_searches: Optional[int] = 3000
    embedding_model: str = ""
    search_type: str = "hybrid"
    search_cutoff_days: int = 0
    freeze_search_after_start: bool = False
    # Warmup-only per-question current/search date:
    # effective_date = question.resolution_date - resolution_guard days.
    resolution_guard: Optional[int] = None
    articles_base: str = ""
    # When false, do not expose the local news corpus in workspace/articles.
    # Retrieval remains available through the configured search backend.
    stage_articles: bool = True
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    claude_code_path: str = "claude"
    extra_flags: List[str] = field(default_factory=list)
    # A key of backends.BACKENDS (default "claude_code").  When "opencode", `model`
    # should be a provider-qualified id like "deepseek/deepseek-v3.2". Providers
    # in _OPENCODE_NATIVE_PROVIDERS (e.g. "opencode/..." for OpenCode Zen) use
    # opencode's own catalog; "tinker/<tinker model id>" goes to Thinking
    # Machines' Tinker OpenAI-compatible endpoint (key: tinker_api_key);
    # anything else is routed through OpenRouter
    # configured in the workspace-local opencode.json.  When "codex", `model` is an OpenAI model id like "gpt-5.4"
    # and auth is copied from the user's ~/.codex login into a per-agent
    # CODEX_HOME (see CodexBackend.home). When "muse", `model` is a Muse CLI model id
    # like "muse-wonder-full-1.0", authed by the user's `muse login` (see
    # MuseBackend.home). When "agy", `model` is a Google Antigravity CLI slug like
    # "gemini-4-argon-high" (the suffix is the effort), authed by the user's
    # agy Google login (see AgyBackend.home).
    harness_backend: str = "claude_code"
    opencode_path: str = "opencode"
    # Reasoning effort for the opencode backend (OpenRouter route, or a native
    # provider's `reasoningEffort` option, e.g. opencode/* Zen models):
    # none|minimal|low|medium|high|xhigh|max. Empty => send nothing and let the
    # provider default stand, which is what every opencode run before this did.
    # This is NOT `--variant`: variants come from the models.dev catalog and
    # every model we route (incl. stealth/ox-alpha) declares `variants: []`, so
    # `--variant xhigh` has nothing to bind to and never reaches the wire.
    # Delivering it takes the real OpenRouter provider package plus a model
    # `options` block; see OpencodeBackend.write_config.
    opencode_reasoning_effort: str = ""
    codex_path: str = "codex"
    # Meta's Muse CLI. Must name the versioned binary
    # (~/.local/bin/muse-bin-<version>), not the ~/.local/bin/muse bash
    # launcher: MuseBackend.home copies the binary per agent, because the launcher's
    # self-update deletes every other muse-bin-* in place.
    muse_path: str = "muse"
    # Muse contributor mode: Meta serves the "-contributor" variant of the
    # model and may use the run's content for product improvement.
    muse_contributor_mode: bool = False
    # Google's Antigravity CLI. Name the pinned binary (~/.local/bin/agy-<version>):
    # AgyBackend.home copies it per agent, and auto-update is disabled by env.
    agy_path: str = "agy"
    # Codex/Muse reasoning effort. Codex: "none" | "minimal" | "low" |
    # "medium" | "high" | "xhigh" ("xhigh" is its max for gpt-5.x). Muse
    # (`--effort`): minimal|low|medium|high|xhigh|max.
    reasoning_effort: str = "high"
    # Claude Code effort level passed via `--effort`. Recognized values:
    # "low" | "medium" | "high" | "xhigh" | "max" | "ultracode".
    claude_effort: str = "max"
    # Disable Claude Code's Agent and Workflow tools so the model cannot launch
    # subagents (CC 2.1.309 lists the Agent tool as "Task"; disallowing "Agent" removes it).
    claude_code_disable_subagents: bool = False
    # Remove Codex's sub-agent tools (spawn_agent, send_message, ...). GPT-6.x
    # gets them from its model-catalog entry, so see CodexBackend.start.
    codex_disable_subagents: bool = False
    # Deny agy's multi-agent tools (run_workflow, invoke_subagent, swarm, ...)
    # with a PreToolUse hook; see AgyBackend.start.
    agy_disable_subagents: bool = False
    # When true (the default) and harness_backend == "codex", resume codex's
    # thread on each subsequent simulation day via `codex exec resume
    # <thread_id>` instead of spawning a fresh `codex exec`, so the run is one
    # session. The model keeps yesterday's reasoning in context (auto-compacted
    # by codex when needed). Day 0 still spawns normally; the thread_id is
    # captured from the first session's stdout. Ignored (always off) in
    # no_memory and FULL_PROMPT_MODES, which start fresh sessions by design.
    codex_resume: bool = True
    # Optional: route codex at an OpenAI-compatible gateway (e.g. OpenRouter)
    # instead of the ~/.codex login, so non-OpenAI models can run in this
    # harness. Codex takes the provider as config, not env, so this is emitted
    # as `-c model_provider=...` overrides rather than a base-URL env var like
    # the claude_code backend's ANTHROPIC_BASE_URL. Empty => default login.
    codex_base_url: str = ""
    # Env var codex reads the gateway key from; the driver populates it below.
    codex_api_key_env: str = "OPENROUTER_API_KEY"
    # ── dsh (DeepSeek Harness) backend ─────────────────────────────────
    # `dsh --profile headless "<task>"` answers one task and exits. By default
    # (dsh_persistent) the initial task stays open across blocking next_day
    # calls; with dsh_persistent=False one task starts per day. Everything
    # deployment-specific — model route, forecast MCP server, tool gating — is
    # a single YAML patch overlay passed with `--patch`
    # (see DshBackend.write_patch), so nothing is written to the shared profile.
    dsh_path: str = "dsh"
    # OpenAI-compatible gateway for the model route. dsh ships a first-party
    # `deepseek-official` adapter that needs no base URL, but we have no
    # DeepSeek key, so runs go through OpenRouter's chat-completions endpoint
    # via the generic pi-ai adapter instead.
    dsh_base_url: str = "https://openrouter.ai/api/v1"
    dsh_api_key_env: str = "OPENROUTER_API_KEY"
    # Key for dsh_base_url. Empty => fall back to openrouter_api_key, which is
    # right only while the gateway is OpenRouter; a direct provider (z.ai,
    # DeepSeek) needs its own key resolved by the driver.
    dsh_api_key: str = ""
    # Reasoning dialect pi-ai decodes the response stream with. The endpoint
    # URL is not one pi-ai recognizes, so it cannot infer this. Supported:
    # openai, deepseek, openrouter, together, zai, qwen, string-thinking,
    # ant-ling (SUPPORTED_THINKING_FORMATS in dsh-llm-pi-ai/lib/index.js).
    dsh_thinking_format: str = "deepseek"
    # Reasoning effort for the route: off|minimal|low|medium|high|xhigh|max
    # (THINKING_LEVELS in dsh-llm-pi-ai). Empty => send nothing and let the
    # provider default stand, which is what every dsh run before this did.
    # A hand-declared model carries no reasoning metadata, so pi-ai treats it
    # as non-reasoning unless the profile declares the levels it offers; see
    # DshBackend.write_patch for the two fields that have to move together.
    dsh_reasoning_effort: str = ""
    # Keep one dsh headless process and one model-visible turn alive across
    # simulation days. next_day() blocks until the driver advances the date,
    # then returns the refreshed state/reminders inside that same turn. False
    # starts a fresh dsh session per day. Applies to prompt_mode="default"
    # only; other modes always start a fresh session per day.
    dsh_persistent: bool = True
    # dsh ships no runtime of its own. PATH differs between the submit host and
    # the Condor execute nodes (which put a node 12 on it), so name the
    # interpreter explicitly rather than resolving it at spawn time. Empty =>
    # whatever `node` PATH finds.
    dsh_node_path: str = ""
    # When true and harness_backend == "claude_code", relaunch claude with
    # `--resume <session_id>` instead of a fresh `-p "Begin forecasting..."`.
    # session_id is captured from the last system/init line of an existing
    # claude_code_stdout.jsonl (e.g., from a `--resume <output_dir>` env-level
    # restart). When no prior stdout/session_id is found, falls back to a fresh
    # spawn — so this flag is safe to leave on for new runs.
    claude_code_resume: bool = False
    # ── prime_agent backend ────────────────────────────────────────────
    # prime-agent's only tool is a persistent IPython kernel, so the forecast
    # MCP server is not exposed as native tools: it is declared as an HTTP MCP
    # integration and imported into the kernel (`await forecast.next_day()`).
    # prime-agent's host drops non-HTTP MCP entries, which is why the server
    # runs in streamable-http mode for this backend only.
    # Path to the launcher inside prime-agent's bundled node install
    # (<install>/bin/prime-agent); the bundled node and cli.js are derived
    # from it so the system node is never used.
    prime_agent_path: str = "prime-agent"
    # Reasoning level: off|minimal|low|medium|high|xhigh|max.
    prime_agent_thinking: str = "max"
    # Provider id from prime-agent's registry (e.g. "zai" for GLM).
    prime_agent_provider: str = ""
    # Provider key and the env var prime-agent reads it from (see prime-agent
    # docs/providers.md, e.g. ZAI_API_KEY). Passed via env, never argv.
    prime_agent_api_key: str = ""
    prime_agent_api_key_env: str = ""
    # Optional: opencode reads OPENROUTER_API_KEY from env.  When set here, we
    # pass it into the subprocess environment instead of inheriting.
    openrouter_api_key: str = ""
    # Key for opencode's tinker/* route, passed to opencode as TINKER_API_KEY.
    tinker_api_key: str = ""
    # Optional: route Claude Code through a non-Anthropic backend (e.g. z.ai for
    # GLM) by setting ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN in the subprocess
    # env. Empty => default Anthropic endpoint.
    anthropic_base_url: str = ""
    anthropic_auth_token: str = ""
    # Optional JSON object Claude Code merges into every API request body
    # (CLAUDE_CODE_EXTRA_BODY), e.g. an OpenRouter `provider` routing block.
    claude_code_extra_body: Dict[str, Any] = field(default_factory=dict)
    # Claude Code 2.1.170 sends subagent requests with `thinking: disabled`
    # unless the model is listed in the remote `clientDataCache.cedar_lagoon`
    # (native Claude runs get it from Anthropic's bootstrap; gateway runs never
    # do). Tinker rejects disabled thinking for Kimi-K3.1-Pro, so every Agent
    # call failed. True seeds the model into that list in the per-agent
    # .claude.json, so subagents (and compaction) keep the main thread's thinking.
    claude_code_subagent_thinking: bool = False
    # Passed as CLAUDE_CODE_AUTO_COMPACT_WINDOW. Claude Code 2.1.170 only runs
    # its auto-compact check for a local session when this is set (or when
    # remote feature flags enable it, which a gateway or sandboxed run never
    # receives); without it a non-Claude model grows until the gateway rejects
    # the prompt. Clamped by Claude Code to [100000, model window], 200K for
    # non-Claude IDs.
    claude_code_auto_compact_window: Optional[int] = None
    # Long-lived Claude Code login from `claude setup-token`, passed as
    # CLAUDE_CODE_OAUTH_TOKEN. Required for sandboxed runs on the native
    # Anthropic endpoint, since the sandbox no longer mounts ~/.claude.
    claude_code_oauth_token: str = ""
    # Prompt/session mode for harness backends.
    # - "default": existing behavior (AGENTS.md + 2-line "Begin forecasting..." per day,
    #   or codex_resume thread continuation).
    # - "active_memory": AllQAgent-style fresh-context-per-day. No AGENTS.md; the
    #   full daily prompt (mirroring BasicAgent._build_instructions with surgical
    #   swaps for codex) is sent as the user prompt to a fresh `codex exec`. Codex
    #   is told to read prior memory/{prev}/{mem.csv,meta.yaml} and write
    #   memory/{today}/{mem.csv,meta.yaml} before next_day. codex_resume is
    #   ignored.
    # - "warmup": AllQAgent-style fresh-context-per-question for the explicit
    #   pre-simulation warmup hook. No AGENTS.md, no codex_resume, one Codex
    #   session per question.
    # - "static_search": same per-question Codex warmup shape, but the driver
    #   injects one precomputed title-search result and exposes only submit.
    # - "active_memory2": same fresh-context-per-day flow as "active_memory", but
    #   memory is mutated through MCP tools (mem_add/mem_update/mem_delete +
    #   memory_retrieve/memory_new/memory_update/memory_delete) instead of native
    #   filesystem reads/writes. The MCP server owns an ActiveMemory instance,
    #   loads the prior day's memory at startup, and persists today's mem.csv +
    #   meta.yaml on next_day before the harness exits.
    # - "max_search": "default" plus a day-0 instruction to research every
    #   active question with targeted search before submitting.
    prompt_mode: str = "default"
    # Handholding "stay-on-it" guidance level (orthogonal to prompt_mode):
    # - "v1": minimal (state before commit dadfc2f)
    # - "v2": adds "never done while active" nudge (state after dadfc2f)
    # - "v3": v2 + "questions resolving tomorrow" reminders (state after 16b1b7a)
    # Only consumed by the default prompt_mode build (prompt.build_system_prompt)
    # and by the MCP server's next_day response. The active_memory daily prompt
    # is intentionally decoupled from this flag.
    # When None (the default), resolved per-model in __init__: deepseek/qwen/glm
    # families default to "v3" (they need the extra nudges to keep submitting),
    # everything else defaults to "v1".
    handholding_version: Optional[str] = None
    # Max outcomes per question — used by the prompt and MCP submit validation.
    max_outcomes_per_question: int = 5
    # Days between successive agent updates — passed into the cadence section
    # (used by active_memory daily prompt).
    timegap_days: int = 1
    # Number of concurrent fresh Codex sessions during prompt_mode="warmup".
    # Default stays conservative; configs can opt into more parallelism.
    warmup_parallelism: int = 1
    # Optional qid filter for targeted warmup reruns.
    warmup_qids: List[str] = field(default_factory=list)
    # Static-search ablation cache. Each file contains one title-query result
    # at the per-question effective search date.
    static_search_dir: str = ""
    static_search_max_results: int = 5
    # When true, wrap the harness subprocess in bwrap so the filesystem is
    # restricted to just {workspace, the harness's own config
    # from _internal_dir, harness runtime} plus /usr,/etc,/lib* (see
    # _build_bwrap_cmd). state.json, search_db, articles_base, dataset path,
    # sibling sim dirs, and /home (outside the harness' own state dirs) stay
    # invisible. Network is kept via --share-net so Anthropic/OpenRouter +
    # vLLM embedding server remain reachable. Articles are staged via hardlink
    # instead of symlink (required: workspace and articles_base must be on the
    # same filesystem). Supported for both claude_code and opencode backends.
    sandbox: bool = False
    # Procfs strategy for the bwrap sandbox.
    # - "new": current strict behavior; create a private PID namespace and a
    #   fresh procfs. This is preferred where the host allows procfs mounts.
    # - "host_ro": keep the private PID namespace but bind the host/job /proc
    #   read-only (host process metadata is visible). Works on Condor nodes
    #   that reject `bwrap --proc`.
    sandbox_proc_mode: str = "new"
    # When true (requires sandbox=True), replace --share-net with --unshare-net
    # and route outbound traffic through a host-side allowlist proxy bound to a
    # unix socket. SDK clients honouring HTTPS_PROXY (Anthropic, OpenAI,
    # OpenRouter, DeepSeek, z.ai, ...) reach allowed APIs; everything else is
    # rejected by the proxy with HTTP 403. The vLLM embedding server (which the
    # MCP client reaches with HTTPS_PROXY bypassed) is exposed via a separate
    # raw TCP forward unix socket.
    network_isolation: bool = False
    # Allowlisted upstream targets ("host[:port]", glob ok in host). When empty,
    # falls back to DEFAULT_EGRESS_ALLOWLIST.
    egress_allowlist: List[str] = field(default_factory=list)
    # Path to a fixedWarmup directory containing {mem.csv, meta.yaml,
    # prediction.json}. When set, on the first act() the agent copies the
    # memory files into workspace/memory/<prev_date>/ and pushes the
    # predictions from prediction.json into the env's
    # histories with day=<prev_date> so the workspace market.csv shows
    # my_prediction filled. <prev_date> = first sim day - 1. Used by the
    # active_memory mode to seed Day 1 from a prior agent's warmup output.
    bootstrap_dir: str = ""


# Prompt modes that send the full day prompt to a fresh session each day.
FULL_PROMPT_MODES = ("active_memory", "active_memory2", "warmup", "static_search")


# Default allowlist covers the LLM provider endpoints used (or likely to be
# used) across current and near-future configs. Wildcards follow fnmatch
# shell-glob semantics: "*.foo.com" matches any single- or multi-label
# subdomain of foo.com. Entries are pinned to :443 (HTTPS) since SDK clients
# all speak TLS. Extend or replace per-config via egress_allowlist.
DEFAULT_EGRESS_ALLOWLIST = [
    # Anthropic / Claude Code (api, console, statsig telemetry, ...).
    "*.anthropic.com:443",
    # Claude Code OAuth: platform.claude.com is the token-refresh endpoint;
    # without it long-lived persistent sessions fail with 401 once the access
    # token expires (~7-8h after spawn).
    "*.claude.com:443",
    # OpenAI / Codex (api, auth, platform; chatgpt.com is used by codex
    # login-token refresh).
    "*.openai.com:443",
    "chatgpt.com:443",
    "*.chatgpt.com:443",
    # Azure OpenAI (regional resource and Cognitive Services hosts).
    "*.openai.azure.com:443",
    "*.cognitiveservices.azure.com:443",
    # OpenRouter (multi-provider gateway).
    "openrouter.ai:443",
    "*.openrouter.ai:443",
    # DeepSeek (direct API).
    "api.deepseek.com:443",
    # Thinking Machines Tinker (OpenAI- and Anthropic-compatible inference).
    "tinker.thinkingmachines.dev:443",
    # Zhipu / GLM (z.ai is the new domain; open.bigmodel.cn is the legacy one).
    "api.z.ai:443",
    "*.z.ai:443",
    "open.bigmodel.cn:443",
    "*.bigmodel.cn:443",
    # Moonshot / Kimi (CN + intl endpoints).
    "api.moonshot.cn:443",
    "api.moonshot.ai:443",
    "*.moonshot.cn:443",
    "*.moonshot.ai:443",
    # Alibaba / Qwen (DashScope CN + intl, plus newer qwen.ai).
    "dashscope.aliyuncs.com:443",
    "dashscope-intl.aliyuncs.com:443",
    "*.qwen.ai:443",
    # Google Gemini direct + Vertex AI (regional aiplatform hosts + token
    # exchange endpoint for service-account auth).
    "generativelanguage.googleapis.com:443",
    "aiplatform.googleapis.com:443",
    "*-aiplatform.googleapis.com:443",
    "oauth2.googleapis.com:443",
    # Mistral (chat + Codestral).
    "api.mistral.ai:443",
    "codestral.mistral.ai:443",
    # xAI / Grok.
    "api.x.ai:443",
    # Cohere.
    "api.cohere.com:443",
    "api.cohere.ai:443",
    # Together.ai (legacy .xyz + current .ai).
    "api.together.xyz:443",
    "api.together.ai:443",
    # Fireworks.
    "api.fireworks.ai:443",
    # Groq.
    "api.groq.com:443",
    # Perplexity.
    "api.perplexity.ai:443",
    # 01.ai / Yi.
    "api.lingyiwanwu.com:443",
    # MiniMax (CN + intl).
    "api.minimaxi.chat:443",
    "api.minimax.chat:443",
    "api.minimax.io:443",
    # ByteDance / Doubao via Volcano Engine ("ark").
    "*.volces.com:443",
    # StepFun.
    "api.stepfun.com:443",
    # SiliconFlow (CN proxy widely used for OSS models).
    "api.siliconflow.cn:443",
    "api.siliconflow.com:443",
    # Baidu ERNIE / Qianfan.
    "qianfan.baidubce.com:443",
    "aip.baidubce.com:443",
    # Tencent Hunyuan.
    "hunyuan.tencentcloudapi.com:443",
    # Replicate (multi-model gateway).
    "api.replicate.com:443",
    # HuggingFace (inference endpoints + model download CDN).
    "huggingface.co:443",
    "*.huggingface.co:443",
]
