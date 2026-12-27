"""codex harness backend."""

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from futuresim_agents.minimalHarnessAgent.backends.base import HarnessBackend, copy_if_grown
from futuresim_agents.minimalHarnessAgent.config import FULL_PROMPT_MODES
from futuresim_agents.minimalHarnessAgent.warmup import _read_text_file

logger = logging.getLogger(__name__)


_CODEX_MCP_NAME_REPLACEMENTS = (
    (
        "`mcp__forecast__search_news(query, from_date?, to_date?)`",
        "`search_news(query, from_date?, to_date?)` on the Forecast MCP server",
    ),
    (
        "`mcp__forecast__submit_forecasts(question_id, outcomes)`",
        "`submit_forecasts(question_id, outcomes)` on the Forecast MCP server",
    ),
    (
        "`mcp__forecast__next_day()`",
        "`next_day()` on the Forecast MCP server",
    ),
    ("`mcp__forecast__search_news`", "`search_news` on the Forecast MCP server"),
    ("`mcp__forecast__submit_forecasts`", "`submit_forecasts` on the Forecast MCP server"),
    ("`mcp__forecast__next_day`", "`next_day` on the Forecast MCP server"),
)


def _use_codex_mcp_tool_names(prompt: str) -> str:
    for old, new in _CODEX_MCP_NAME_REPLACEMENTS:
        prompt = prompt.replace(old, new)
    return prompt


class CodexBackend(HarnessBackend):
    """`codex exec` runs once and exits, so the agent relaunches it each day.

    - codex_resume=False (default): every day starts a NEW thread that picks
      up workspace state from disk only.
    - codex_resume=True: day 0 starts a fresh thread and later days run
      `codex exec resume <thread_id>`, so the model keeps yesterday's
      reasoning in context (codex auto-compacts when needed).

    Codex auto-loads AGENTS.md from cwd as the system prompt. The MCP server is
    configured via `-c mcp_servers.forecast.command/args`.
    """

    name = "codex"
    returns_immediately = True
    fresh_session_modes = True

    def __init__(self, agent):
        super().__init__(agent)
        if self.config.codex_resume and self.config.prompt_mode in FULL_PROMPT_MODES:
            raise ValueError(
                f"prompt_mode={self.config.prompt_mode!r} starts a fresh session per "
                "day or question and requires codex_resume=False."
            )
        self.thread_id: Optional[str] = None
        # Byte offset of the current fresh launch in the append-only stdout log.
        self.thread_log_offset = 0

    def home(self) -> Path:
        """Per-agent CODEX_HOME on node-local scratch.

        Codex keeps its thread store in SQLite. A shared ~/.codex on NFS gets
        corrupted when parallel jobs and interactive Codex sessions write it
        from different hosts, which breaks `codex exec resume`. Only the login
        (auth.json) and user config are copied from the user's $CODEX_HOME
        (default ~/.codex).
        """
        d = self.scratch_dir("codex_home")
        user_home = Path(os.path.expanduser(os.environ.get("CODEX_HOME") or "~/.codex"))
        for name in ("auth.json", "config.toml"):
            src = user_home / name
            if src.exists() and not (d / name).exists():
                shutil.copy2(src, d / name)
        return d

    def start(self, resume: bool = False) -> None:
        """Launch `codex exec` for the current sim day, or `codex exec resume`
        with codex_resume (or `resume`, after an early exit)."""
        agent, config = self.agent, self.config
        mcp_cmd, mcp_args = agent._build_mcp_invocation()

        if config.prompt_mode in FULL_PROMPT_MODES:
            # The full task is the user prompt; drop any stale AGENTS.md from a
            # prior config so codex can't pick it up.
            (self.workspace / "AGENTS.md").unlink(missing_ok=True)
        else:
            self.write_agents_md()

        # The ~/.local/bin/codex symlink is not inside the sandbox.
        cli = config.codex_path
        codex_bin = os.path.realpath(shutil.which(cli) or cli) if config.sandbox else cli

        common_args = [
            "-m", config.model,
            "-c", f'model_reasoning_effort="{config.reasoning_effort}"',
            # Sims must search only through the date-capped MCP tools.
            "-c", 'web_search="disabled"',
            "-c", f'mcp_servers.forecast.command="{mcp_cmd}"',
            "-c", f"mcp_servers.forecast.args={json.dumps(mcp_args)}",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--json",
        ]
        if config.codex_base_url:
            # Codex resolves the model through a named provider entry. wire_api
            # must be "responses": codex 0.144 dropped "chat" support, so the
            # gateway has to expose an OpenAI Responses endpoint.
            common_args.extend([
                "-c", 'model_provider="fsim_gateway"',
                "-c", 'model_providers.fsim_gateway.name="fsim_gateway"',
                "-c", f'model_providers.fsim_gateway.base_url="{config.codex_base_url}"',
                "-c", f'model_providers.fsim_gateway.env_key="{config.codex_api_key_env}"',
                "-c", 'model_providers.fsim_gateway.wire_api="responses"',
            ])
        if config.network_isolation:
            common_args.extend(["-c", f'network.proxy_url="http://127.0.0.1:{agent._egress_proxy_port}"'])
        if config.prompt_mode == "static_search":
            for feature in ("shell_tool", "shell_snapshot", "apply_patch_freeform", "browser_use",
                            "computer_use", "tool_search", "tool_suggest", "image_generation",
                            "multi_agent"):
                common_args.extend(["--disable", feature])
        elif config.codex_disable_subagents:
            # GPT-6.x gets the sub-agent tools from multi_agent_version in its
            # model-catalog entry, and no --disable or features.* flag removes
            # them (checked on codex 0.163). Hand codex its own catalog without
            # those fields; --disable multi_agent covers v1 models.
            codex_home = self.home()
            catalog = json.loads(subprocess.run(
                [codex_bin, "debug", "models"], capture_output=True, text=True, check=True,
                env={**os.environ, "CODEX_HOME": str(codex_home)},
            ).stdout)
            for m in catalog["models"]:
                m.pop("multi_agent_version", None)
                m.pop("multi_agent_reasoning_effort", None)
            (codex_home / "model_catalog.json").write_text(json.dumps(catalog))
            common_args.extend([
                "-c", f'model_catalog_json="{agent._sandbox_path(codex_home / "model_catalog.json")}"',
                "--disable", "multi_agent",
            ])
        else:
            # GPT-6.x gets spawn_agent, but Codex's default <multi_agent_mode> hint
            # says not to spawn sub-agents unless the user asks. Replace it with a
            # neutral permission, like Claude Code's Agent tool. No-op on gpt-5.5.
            common_args.extend([
                "-c", 'features.multi_agent_v2.multi_agent_mode_hint_text="Sub-agents are '
                'available. You may spawn them whenever you judge it useful; no explicit '
                'request is needed."',
            ])

        if config.codex_resume or resume:
            self.find_thread_id()
        if (config.codex_resume or resume) and self.thread_id:
            if config.prompt_mode in ("warmup", "static_search") and agent._initial_prompt_override:
                prompt = (
                    "The previous per-question warmup session was interrupted. "
                    "Continue the same target question from the current state, "
                    "submit the forecast if needed.\n\n"
                    f"{agent._initial_prompt_override}"
                )
            else:
                prompt = self.day_advanced_prompt()
            # `codex exec resume` takes no -C; it inherits cwd from the spawner.
            cmd = [codex_bin, "exec", "resume", self.thread_id, *common_args,
                   _use_codex_mcp_tool_names(prompt)]
        else:
            # A fresh launch owns a new thread: forget the cached id and limit
            # early-exit recovery to events this launch emits.
            self.thread_id = None
            self.thread_log_offset = self.stdout_path.stat().st_size if self.stdout_path.exists() else 0
            cmd = [codex_bin, "exec", *common_args, "-C", agent._sandbox_path(self.workspace),
                   _use_codex_mcp_tool_names(self.initial_prompt)]
        cmd.extend(config.extra_flags)

        env = os.environ.copy()
        env["CODEX_HOME"] = agent._sandbox_path(self.home())
        if config.openrouter_api_key:
            env["OPENROUTER_API_KEY"] = config.openrouter_api_key
            # codex looks the gateway key up under the provider entry's name.
            env[config.codex_api_key_env] = config.openrouter_api_key
        if config.network_isolation:
            env.update(agent._egress_env_overrides())
        self.launch(cmd, env)

    def write_agents_md(self) -> None:
        (self.workspace / "AGENTS.md").write_text(
            _use_codex_mcp_tool_names((self.internal_dir / "system_prompt.md").read_text()))

    def find_thread_id(self) -> Optional[str]:
        """Thread id from the last thread.started event of the current launch.

        The scan starts at the offset recorded before the current fresh launch,
        so recovery cannot resume a thread from an earlier sim day.
        """
        if self.thread_id or not self.stdout_path.exists():
            return self.thread_id
        with open(self.stdout_path) as f:
            f.seek(self.thread_log_offset)
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") == "thread.started" and ev.get("thread_id"):
                    self.thread_id = ev["thread_id"]
        return self.thread_id

    def resume(self, current_date) -> bool:
        if not self.find_thread_id():
            logger.error("codex died and no thread_id found — cannot resume")
            return False
        # CODEX_HOME is node-local scratch, so a thread's rollout does not
        # survive into a new HTCondor job (e.g. an env-level --resume). Retrying
        # cannot recover it, and advancing would log silent empty days.
        if f"no rollout found for thread id {self.thread_id}" in _read_text_file(self.stderr_path):
            raise RuntimeError(
                f"codex thread {self.thread_id} has no rollout in "
                "CODEX_HOME (node-local scratch does not survive a new job); "
                "relaunch the run, or --restart_from to start a fresh thread."
            )
        rc = self.agent._harness_proc.returncode if self.agent._harness_proc else "?"
        self.start(resume=True)
        logger.warning("codex exited (rc=%s) — resumed thread %s for %s",
                       rc, self.thread_id, current_date)
        return True

    def after_day(self) -> None:
        # `codex exec --json` streams only the root thread; sub-agent threads
        # live only in the rollouts under node-local CODEX_HOME.
        for src in (self.home() / "sessions").rglob("rollout-*.jsonl"):
            copy_if_grown(src, self.internal_dir / "codex_sessions" / src.name)
        if self.config.codex_resume:
            self.find_thread_id()

    def sandbox_mounts(self):
        return [(os.path.realpath(self.home()), "/run/codex")]

    def install_binds(self):
        # The npm install tree (node + vendored binary) beside ~/.local/bin/codex.
        bin_real = os.path.realpath(shutil.which(self.config.codex_path) or self.config.codex_path)
        if not os.path.exists(bin_real):
            return []
        install = os.path.dirname(os.path.dirname(bin_real))
        return ["--ro-bind", install, install]
