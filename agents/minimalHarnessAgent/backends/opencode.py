"""opencode harness backend."""

import json
import logging
import os
import shutil
from typing import Dict, Tuple

from futuresim_agents.minimalHarnessAgent.backends.base import HarnessBackend
from futuresim_agents.minimalHarnessAgent.config import FULL_PROMPT_MODES

logger = logging.getLogger(__name__)


# opencode providers resolved from opencode's own models.dev catalog; any other
# `model` prefix is routed through the OpenRouter provider block written by
# OpencodeBackend.write_config. "opencode" is OpenCode Zen (opencode.ai): with no
# OPENCODE_API_KEY, opencode keeps only its free models and sends apiKey "public".
# "deepseek" is deliberately not here: `deepseek/*` ids are OpenRouter's, and
# opencode's own DeepSeek provider needs the models.dev catalog, which network
# isolation blocks (ProviderModelNotFoundError, no predictions).
_OPENCODE_NATIVE_PROVIDERS = {"anthropic", "openai", "google", "groq", "xai", "mistral",
                              "together", "github-copilot", "github", "opencode"}


class OpencodeBackend(HarnessBackend):
    """One long-lived `opencode run` process per run, like claude_code.

    No `--variant` is passed: it selects a variant the models.dev catalog
    declares for the model, and no routed model declares one. Reasoning effort
    goes through opencode_reasoning_effort; extra_flags can still carry a
    --variant for a model that has one.
    """

    name = "opencode"
    fresh_session_modes = True

    def __init__(self, agent):
        super().__init__(agent)
        self.session_id = None
        # Where the current session's events start in the appended stdout log
        # (set by start), so a relaunch never picks an earlier day's or job's
        # session.
        self.session_log_offset = 0
        # opencode's SQLite session DB, on node-local scratch (set by start).
        self.data_home = None

    def write_config(self) -> None:
        """Write opencode.json into the workspace.

        Mirrors the Claude Code harness as closely as opencode permits:
        - MCP server key is `mcp__forecast_` so opencode's `<key>_<tool>`
          naming produces `mcp__forecast__search_news` etc., matching CC.
        - The forecasting system prompt is inlined into the custom agent
          `forecast` so the model receives the same instructions as CC.
          (opencode's built-in system prompt always prepends; this is an
          opencode limitation — agent.prompt augments rather than replaces.)
        - Web tools and opencode-only meta tools are disabled so the tool
          surface matches CC's forecasting scaffold as closely as possible.
        """
        mcp_cmd, mcp_args = self.agent._build_mcp_invocation()

        # The fresh-session modes deliver the full task as the user prompt and
        # write no system_prompt.md, but opencode requires a non-empty
        # agent.prompt; use a minimal one-liner.
        if self.config.prompt_mode in FULL_PROMPT_MODES:
            system_prompt = "You are a forecasting agent. Follow the per-day instructions in the user message."
        else:
            system_prompt = (self.internal_dir / "system_prompt.md").read_text()

        # Native opencode providers (github-copilot, anthropic, opencode Zen,
        # etc.) come from opencode's catalog and only need a provider block
        # to carry reasoning effort.
        provider, _, model_name = self.config.model.partition("/")
        config: dict = {"$schema": "https://opencode.ai/config.json"}
        if provider in _OPENCODE_NATIVE_PROVIDERS:
            if self.config.opencode_reasoning_effort:
                # opencode's `reasoningEffort` model option. Verified for Zen's
                # openai-compatible models (opencode/inkling-2-small-free): a
                # loopback capture shows it on the wire as `reasoning_effort`.
                config["provider"] = {provider: {"models": {model_name: {
                    "options": {"reasoningEffort": self.config.opencode_reasoning_effort}
                }}}}
        elif provider == "tinker":
            # Tinker's OpenAI-compatible endpoint, declared as in Tinker's
            # opencode guide. The key is substituted from the env at runtime
            # (see model_env), so it is never written to this file.
            # Tinker IDs carry their context length (`...:peft:262144` is 256K,
            # a bare base-model ID is 64K); opencode needs `limit.context` to
            # auto-compact before the endpoint rejects an over-long prompt.
            context = int(model_name.split(":peft:")[1].split(":")[0]) if ":peft:" in model_name else 65536
            model_opts = {"name": model_name, "tool_call": True, "reasoning": True,
                          "limit": {"context": context, "output": 32768}}
            if self.config.opencode_reasoning_effort:
                model_opts["options"] = {"reasoningEffort": self.config.opencode_reasoning_effort}
            config["provider"] = {
                "tinker": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Tinker",
                    "env": ["TINKER_API_KEY"],
                    "options": {
                        "baseURL": "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
                        "apiKey": "{env:TINKER_API_KEY}",
                    },
                    "models": {model_name: model_opts},
                }
            }
        else:
            # `@openrouter/ai-sdk-provider`, not the generic
            # `@ai-sdk/openai-compatible` this used to declare. Both are bundled
            # in the opencode binary, but only the OpenRouter one forwards the
            # model `options` below onto the wire: openai-compatible drops
            # anything outside its own tiny schema, and the one reasoning key it
            # does keep it emits as camelCase `reasoningEffort`, which OpenRouter
            # ignores outright (verified: a bogus value there returns 200, while
            # a bogus `reasoning.effort` through this package returns a 400
            # naming the valid levels). Under the old declaration no opencode run
            # ever set reasoning effort, whatever the config said.
            model_opts: dict = {"name": self.config.model}
            if self.config.opencode_reasoning_effort:
                model_opts["options"] = {
                    "reasoning": {"effort": self.config.opencode_reasoning_effort}
                }
            config["provider"] = {
                "openrouter": {
                    "npm": "@openrouter/ai-sdk-provider",
                    "name": "OpenRouter",
                    "options": {"baseURL": "https://openrouter.ai/api/v1"},
                    "models": {self.config.model: model_opts},
                }
            }
        config.update({
            "mcp": {
                "mcp__forecast_": {
                    "type": "local",
                    "command": [mcp_cmd] + mcp_args,
                    "enabled": True,
                    # Without this, opencode uses the MCP SDK's 60s request
                    # timeout. The forecast tools are sync and run one at a
                    # time, so parallel subagents' searches queue past 60s;
                    # opencode then cancels them, and a cancelled queued
                    # request ends the mcp 1.25 server's session ("Not
                    # connected" for the rest of the run). 24h, like Claude
                    # Code's effectively unlimited MCP tool timeout.
                    "timeout": 86_400_000,
                }
            },
            # Disable opencode-only meta tools that CC's forecasting harness
            # doesn't expose, plus the web tools CC disallows explicitly
            # (codesearch is Exa web search that opencode adds for opencode/*
            # models). `task` (subagents) stays on, like Claude Code's Agent tool.
            "tools": {
                "webfetch": False,
                "websearch": False,
                "codesearch": False,
                "todowrite": False,
                "todoread": False,
                "question": False,
                "patch": False,
            },
            "agent": {
                "forecast": {
                    "prompt": system_prompt,
                    "mode": "primary",
                }
            },
        })
        with open(self.workspace / "opencode.json", "w") as f:
            json.dump(config, f, indent=2)

    def model_env(self) -> Tuple[str, Dict[str, str]]:
        """opencode `--model` id and subprocess env, shared by start and resume.

        A credential in this env is one `env` call away from the model's
        transcript, so each route gets only its own: OPENROUTER_API_KEY on the
        OpenRouter route, TINKER_API_KEY on the tinker route, GITHUB_TOKEN
        (sourced from .env/~/.bashrc by run_sim.sh) only for github providers.
        """
        provider = self.config.model.split("/")[0]
        env = os.environ.copy()
        if provider == "tinker":
            model_id = self.config.model
            env.pop("OPENROUTER_API_KEY", None)
            env["TINKER_API_KEY"] = self.config.tinker_api_key
        elif provider in _OPENCODE_NATIVE_PROVIDERS:
            model_id = self.config.model
            env.pop("OPENROUTER_API_KEY", None)
        else:
            model_id = f"openrouter/{self.config.model}"
            if self.config.openrouter_api_key:
                env["OPENROUTER_API_KEY"] = self.config.openrouter_api_key
        if not provider.startswith("github"):
            env.pop("GITHUB_TOKEN", None)
        env["XDG_DATA_HOME"] = self.agent._sandbox_path(self.data_home)
        if self.config.network_isolation:
            env.update(self.agent._egress_env_overrides())
        return model_id, env

    def run(self, session_args, prompt: str) -> None:
        model_id, env = self.model_env()
        cli = self.config.opencode_path
        cmd = [
            # A PATH symlink to the binary may not be inside the sandbox.
            os.path.realpath(shutil.which(cli) or cli) if self.config.sandbox else cli,
            "run", *session_args,
            "--model", model_id,
            "--agent", "forecast",
            "--dangerously-skip-permissions",
            "--format", "json",
            "--print-logs",
            "--log-level", "INFO",
            prompt,
            *self.config.extra_flags,
        ]
        self.launch(cmd, env)

    def start(self) -> None:
        self.write_config()
        # SQLite WAL breaks on shared FS (Lustre/NFS: "disk I/O error"). Set
        # before model_env: _sandbox_path maps only the dirs it knows about.
        self.data_home = self.scratch_dir("opencode")
        self.session_log_offset = self.stdout_path.stat().st_size if self.stdout_path.exists() else 0
        self.run([], self.initial_prompt)

    def find_session_id(self):
        """Last sessionID logged since the current session's launch; resumes
        use `--session <id>`. Subagent (`task`) sessions are not in this log."""
        self.session_id = None
        if not self.stdout_path.exists():
            return None
        with open(self.stdout_path, "rb") as f:
            f.seek(self.session_log_offset)
            for line in f:
                try:
                    sid = json.loads(line).get("sessionID")
                except Exception:
                    continue
                if sid:
                    self.session_id = sid
        return self.session_id

    def resume(self, current_date) -> bool:
        sid = self.find_session_id()
        if not sid:
            logger.error("opencode died and no session_id found — cannot resume")
            return False
        logger.warning("opencode exited (rc=%s) — resuming session %s for %s",
                       self.agent._harness_proc.returncode if self.agent._harness_proc else "?",
                       sid, current_date)
        self.run(["--session", sid], "Please continue from where you left.")
        return True

    def sandbox_mounts(self):
        if self.data_home and os.path.exists(self.data_home):
            return [(os.path.realpath(self.data_home), "/run/opencode")]
        return []

    def install_binds(self):
        args = []
        bin_real = os.path.realpath(shutil.which(self.config.opencode_path) or self.config.opencode_path)
        if os.path.exists(bin_real):
            bin_dir = os.path.dirname(bin_real)
            install = os.path.dirname(bin_dir)
            # The ~/.opencode installer tree, else just the binary's own dir.
            keep = install if os.path.basename(install) == ".opencode" else bin_dir
            args.extend(["--ro-bind", keep, keep])
        # opencode's runtime state in the user's home (read + write).
        for sub in (".cache/opencode", ".local/share/opencode", ".config/opencode"):
            p = os.path.realpath(os.path.join(os.path.expanduser("~"), sub))
            if os.path.exists(p):
                args.extend(["--bind-try", p, p])
        return args
