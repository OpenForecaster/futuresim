"""claude_code harness backend."""

import json
import logging
import os
import shutil
from typing import Optional

from futuresim_agents.minimalHarnessAgent.backends.base import HarnessBackend
from futuresim_agents.minimalHarnessAgent.config import FULL_PROMPT_MODES
from futuresim_agents.minimalHarnessAgent.warmup import _read_text_file

logger = logging.getLogger(__name__)


class ClaudeCodeBackend(HarnessBackend):
    """One long-lived `claude -p` process per run; its MCP server's next_day
    blocks until the agent writes the next day's continue signal."""

    name = "claude_code"
    fresh_session_modes = True
    exposed_files = (
        ("--ro-bind-try", "mcp_config.json"),
        ("--ro-bind-try", "system_prompt.md"),
        # Per-agent CLAUDE_CONFIG_DIR: config, sessions, cache.
        ("--bind-try", "claude_config"),
    )

    def __init__(self, agent):
        super().__init__(agent)
        if self.config.claude_code_resume and self.config.prompt_mode in FULL_PROMPT_MODES:
            raise ValueError(
                f"prompt_mode={self.config.prompt_mode!r} starts a fresh session per "
                "day or question and requires claude_code_resume=False."
            )
        self.session_id: Optional[str] = None
        # Where the current session's events start in the appended stdout log
        # (moved on every fresh launch), so a relaunch never picks an earlier
        # day's session.
        self.session_log_offset = 0

    def start(self, resume: bool = False) -> None:
        """Launch claude; with claude_code_resume (or `resume`, after an early
        exit) reattach to the logged session via `--resume`."""
        agent, config = self.agent, self.config
        # The server gets the repo root via its --repo-root flag, not the config's
        # 'env' key: Claude Code replaces (rather than merges) the environment
        # when 'env' is set.
        mcp_cmd, mcp_args = agent._build_mcp_invocation()
        with open(self.internal_dir / "mcp_config.json", "w") as f:
            json.dump({"mcpServers": {"forecast": {"command": mcp_cmd, "args": mcp_args}}}, f, indent=2)

        sid = self.find_session_id() if (config.claude_code_resume or resume) else None
        if not sid:
            self.session_log_offset = self.stdout_path.stat().st_size if self.stdout_path.exists() else 0
        # The ~/.local/bin/claude symlink is not inside the sandbox.
        cli = config.claude_code_path
        cmd = [os.path.realpath(shutil.which(cli) or cli) if config.sandbox else cli]
        if sid:
            cmd.extend(["--resume", sid])
        disallowed_tools = "WebSearch,WebFetch"
        if config.prompt_mode == "no_memory":
            disallowed_tools += ",Write,Edit,MultiEdit,NotebookEdit"
        if config.claude_code_disable_subagents:
            disallowed_tools += ",Agent,Workflow"
        # `--effort` does not accept `ultracode`: it is enabled via the
        # CLAUDE_CODE_EFFORT_LEVEL env var (below) plus `enableWorkflows`. The
        # flag sets xhigh, which ultracode resolves to internally.
        ultracode = config.claude_effort == "ultracode"
        cmd.extend([
            "-p", self.interrupted_prompt() if sid else self.initial_prompt,
            "--verbose",
            "--effort", "xhigh" if ultracode else config.claude_effort,
            "--model", config.model,
            "--output-format", "stream-json",
            "--dangerously-skip-permissions",
            "--mcp-config", agent._sandbox_path(self.internal_dir / "mcp_config.json"),
            "--strict-mcp-config",
            "--disallowedTools", disallowed_tools,
        ])
        if ultracode:
            cmd.extend(["--settings", '{"enableWorkflows":true}'])
        # The fresh-session modes deliver the full prompt via -p and write no
        # system_prompt.md.
        if config.prompt_mode not in FULL_PROMPT_MODES:
            cmd.extend(["--system-prompt-file", agent._sandbox_path(self.internal_dir / "system_prompt.md")])
        cmd.extend(["--add-dir", agent._sandbox_path(self.workspace)])
        if config.max_budget_usd is not None:
            cmd.extend(["--max-budget-usd", str(config.max_budget_usd)])
        cmd.extend(config.extra_flags)

        env = os.environ.copy()
        if ultracode:
            env["CLAUDE_CODE_EFFORT_LEVEL"] = "ultracode"
        if config.anthropic_base_url:
            env["ANTHROPIC_BASE_URL"] = config.anthropic_base_url
            # Agent calls may name a sonnet/haiku/opus alias (Explore defaults to
            # haiku), which resolves to a Claude id the gateway can't serve
            # (Tinker: "Sampling is not supported for claude-sonnet-4-6"). Run
            # every subagent on the run's own model instead.
            env["CLAUDE_CODE_SUBAGENT_MODEL"] = "inherit"
        if config.anthropic_auth_token:
            env["ANTHROPIC_AUTH_TOKEN"] = config.anthropic_auth_token
        if config.claude_code_extra_body:
            env["CLAUDE_CODE_EXTRA_BODY"] = json.dumps(config.claude_code_extra_body)
        if config.claude_code_auto_compact_window:
            env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(config.claude_code_auto_compact_window)
        if config.claude_code_oauth_token:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = config.claude_code_oauth_token
        if config.sandbox and not config.anthropic_base_url and not env.get("CLAUDE_CODE_OAUTH_TOKEN"):
            raise RuntimeError(
                "Sandboxed Claude Code no longer sees ~/.claude, so it needs a "
                "long-lived login: run `claude setup-token` and save the token as "
                "CLAUDE_CODE_OAUTH_TOKEN in configs/claude_code_auth_token.py "
                "or the environment."
            )
        openrouter = "openrouter.ai" in config.anthropic_base_url
        if openrouter:
            # Claude Code requires this to be explicitly empty when using an
            # ANTHROPIC_AUTH_TOKEN-backed gateway.
            env["ANTHROPIC_API_KEY"] = ""
        if config.sandbox or openrouter:
            # Per-agent config + cache dirs instead of the shared ~/.claude and
            # ~/.cache/claude-cli-nodejs: keeps parallel warmup workers from
            # racing on writes, and keeps other sessions' transcripts, prompt
            # history and MCP logs out of a sandboxed agent's reach.
            claude_config_dir = self.internal_dir / "claude_config"
            claude_config_dir.mkdir(parents=True, exist_ok=True)
            env["CLAUDE_CONFIG_DIR"] = agent._sandbox_path(claude_config_dir)
            env["XDG_CACHE_HOME"] = agent._sandbox_path(claude_config_dir / "cache")
            if config.claude_code_subagent_thinking:
                global_cfg = claude_config_dir / ".claude.json"
                cfg = json.loads(global_cfg.read_text()) if global_cfg.exists() else {}
                cfg.setdefault("clientDataCache", {}).setdefault("cedar_lagoon", {})[config.model.lower()] = True
                global_cfg.write_text(json.dumps(cfg, indent=2))
        if config.network_isolation:
            env.update(agent._egress_env_overrides())
        self.launch(cmd, env)

    def find_session_id(self) -> Optional[str]:
        """session_id of the last system/init event logged since the current
        session's launch (a new job's claude_code_resume scans the whole log).
        `--resume` keeps the id, and subagents log no init of their own."""
        self.session_id = None
        if not self.stdout_path.exists():
            return None
        with open(self.stdout_path, "rb") as f:
            f.seek(self.session_log_offset)
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") == "system" and ev.get("subtype") == "init" and ev.get("session_id"):
                    self.session_id = ev["session_id"]
        return self.session_id

    def resume(self, current_date) -> bool:
        if not self.find_session_id():
            logger.error("claude_code died and no session_id found — cannot resume")
            return False
        # A session past the model's context window fails every resume
        # instantly (Claude Code does not auto-compact unless
        # claude_code_auto_compact_window is set), so retrying would log silent
        # empty days. Tinker words the error "exceeds the model's context window".
        last = _read_text_file(self.stdout_path).rstrip().rsplit("\n", 1)[-1]
        if (last.startswith('{"type":"result"') and '"is_error":true' in last
                and ("too long" in last or "context window" in last)):
            raise RuntimeError(
                f"claude_code session {self.session_id} exceeds the "
                "model's context window; --restart_from to start a fresh session."
            )
        rc = self.agent._harness_proc.returncode if self.agent._harness_proc else "?"
        self.start(resume=True)
        logger.warning("claude_code exited (rc=%s) — resumed session %s for %s",
                       rc, self.session_id, current_date)
        return True

    def install_binds(self):
        # claude lives at <install>/versions/<v> (<install> = ~/.local/share/claude).
        # The shared ~/.claude holds every other session's transcripts and is
        # never exposed.
        bin_real = os.path.realpath(shutil.which(self.config.claude_code_path) or self.config.claude_code_path)
        if not os.path.exists(bin_real):
            return []
        install = os.path.dirname(os.path.dirname(bin_real))
        return ["--ro-bind", install, install]
