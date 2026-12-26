"""muse harness backend."""

import json
import logging
import os
import shutil
import uuid
from pathlib import Path

from futuresim_agents.minimalHarnessAgent.backends.base import BEGIN_PROMPT, HarnessBackend, copy_if_grown

logger = logging.getLogger(__name__)


class MuseBackend(HarnessBackend):
    """`muse exec` runs one turn and exits, so it is relaunched each day. Every
    launch passes the same --session-id, derived from the agent dir; muse
    resumes that session when it exists, so earlier days stay in context (muse
    compacts as needed).

    System prompt: workspace/AGENTS.md, which muse loads as project rules once
    the workspace is trusted. --yolo trusts it, which is also what unlocks
    subagent delegation, and turns approvals off (bwrap is the sandbox, as with
    codex's --dangerously-bypass-approvals-and-sandbox).
    """

    name = "muse"
    returns_immediately = True

    def home(self) -> Path:
        """Per-agent $HOME on node-local scratch (/run/muse in the sandbox).

        muse keeps settings, auth and sessions under $HOME; its session index
        is SQLite, which fails on noflock Lustre. The binary is copied in once
        (see MinimalHarnessConfig.muse_path). From the login's auth.json only
        the credential fields are copied; the account email and name stay out.
        """
        d = self.scratch_dir("muse_home")
        (d / ".config" / "muse").mkdir(parents=True, exist_ok=True)
        if not (d / "muse").exists():
            shutil.copy2(
                os.path.realpath(shutil.which(self.config.muse_path) or self.config.muse_path),
                d / "muse",
            )
        auth = d / ".config" / "muse" / "auth.json"
        if not auth.exists():
            src = json.loads((Path.home() / ".config" / "muse" / "auth.json").read_text())
            meta = {k: v for k, v in src["providers"]["meta"].items()
                    if k not in ("user_email", "user_full_name")}
            with os.fdopen(os.open(auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                json.dump({"schema_version": src["schema_version"], "providers": {"meta": meta}}, f)
        return d

    def start(self) -> None:
        agent, config = self.agent, self.config
        home = self.home()
        mcp_cmd, mcp_args = agent._build_mcp_invocation()
        settings = {
            "schema_version": 1,
            "contributor_mode_enabled": config.muse_contributor_mode,
            "telemetry": {"enabled": False},
            "local_session_messaging": {"enabled": False},
            # muse imports Codex/Claude Code personal rules and skills by default.
            "context": {"foreign_personal_rules": False, "foreign_personal_skills": False},
            "mcpServers": {"forecast": {"type": "stdio", "command": mcp_cmd, "args": mcp_args}},
        }
        (home / ".config" / "muse" / "settings.json").write_text(json.dumps(settings, indent=2))
        self.write_agents_md()

        session_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(self.internal_dir.resolve())))
        sessions = home / ".local" / "share" / "muse" / "sessions"
        prompt = self.day_advanced_prompt() if any(sessions.glob(f"*/*/*/{session_id}")) else BEGIN_PROMPT
        cmd = [
            agent._sandbox_path(home / "muse"), "exec", "--json",
            "--model", config.model,
            "--effort", config.reasoning_effort,
            "--session-id", session_id,
            "--workspace", agent._sandbox_path(self.workspace),
            "--yolo",
            "--contributor-mode", "on" if config.muse_contributor_mode else "off",
            "--no-foreign-personal-context",
            # Search only through the date-capped MCP search_news tool.
            "--disable-web-tools",
            "--disable-request-user-input",
            *config.extra_flags,
            prompt,
        ]

        env = os.environ.copy()
        # Other harnesses' homes feed muse's personal-context import, and an
        # inherited META_API_KEY would replace the subscription login.
        for var in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "XDG_CONFIG_HOME",
                    "XDG_DATA_HOME", "META_API_KEY"):
            env.pop(var, None)
        env.update({
            "HOME": agent._sandbox_path(home),
            "MUSE_NO_AUTO_UPDATE": "1",
            "MUSE_ENABLE_WEB_TOOLS": "0",
            "MUSE_WEB_SEARCH_MODE": "off",
        })
        if config.network_isolation:
            env.update(agent._egress_env_overrides())
        self.launch(cmd, env)

    def resume(self, current_date) -> bool:
        # Same --session-id, so the relaunch keeps the day's context.
        logger.warning("muse exited (rc=%s) — resuming its session for %s",
                       self.agent._harness_proc.returncode, current_date)
        self.start()
        return True

    def after_day(self) -> None:
        # Subagent sessions sit beside the root one under the scratch HOME.
        # Every file is named session.jsonl, so keep the
        # <yyyy>/<mm>/<dd>/<session-id>/ path.
        sessions = self.home() / ".local" / "share" / "muse" / "sessions"
        for src in sessions.rglob("*.jsonl"):
            copy_if_grown(src, self.internal_dir / "muse_sessions" / src.relative_to(sessions))

    def sandbox_mounts(self):
        # The binary sits in this HOME with its auth and sessions, so no
        # install tree is bound; ~/.config/muse and ~/.local/share/muse are
        # never exposed.
        return [(os.path.realpath(self.home()), "/run/muse")]
