"""agy (Antigravity CLI) harness backend."""

import json
import logging
import os
import shutil
from pathlib import Path

from futuresim_agents.minimalHarnessAgent.backends.base import BEGIN_PROMPT, HarnessBackend, copy_if_grown

logger = logging.getLogger(__name__)


class AgyBackend(HarnessBackend):
    """`agy -p`: one session for the whole run, like claude_code.

    MCP next_day blocks until the driver advances the day, so the one turn
    `agy -p` runs lasts the whole simulation. If agy exits before next_day,
    start() relaunches it: agy picks its own conversation id, so the relaunch
    reads it from the first `init` event in agy_stdout.jsonl and passes
    --conversation (skipped when this HOME doesn't hold it, e.g. after a
    restart on a new node). System prompt: workspace/AGENTS.md, which agy loads
    as workspace rules. --dangerously-skip-permissions turns approvals off
    (bwrap is the sandbox, as with muse's --yolo).
    """

    name = "agy"

    def home(self) -> Path:
        """Per-agent $HOME on node-local scratch (/run/agy in the sandbox).

        agy keeps settings, MCP/hooks config and conversations (SQLite) under
        ~/.gemini. The binary and the login's OAuth token file are copied in
        once. With no D-Bus session agy reads and refreshes the token from
        that file instead of the keyring.
        """
        d = self.scratch_dir("agy_home")
        (d / ".gemini" / "config").mkdir(parents=True, exist_ok=True)
        (d / ".gemini" / "antigravity-cli").mkdir(exist_ok=True)
        if not (d / "agy").exists():
            shutil.copy2(
                os.path.realpath(shutil.which(self.config.agy_path) or self.config.agy_path),
                d / "agy",
            )
        token = d / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
        if not token.exists():
            src = Path.home() / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
            with os.fdopen(os.open(token, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(src.read_bytes())
        return d

    def start(self) -> None:
        agent, config = self.agent, self.config
        home = self.home()
        mcp_cmd, mcp_args = agent._build_mcp_invocation()
        config_dir = home / ".gemini" / "config"
        # next_day blocks for the whole day advance; agy's 3-minute default
        # cut it off ("MCP tool call ... timed out after 3m0s").
        (config_dir / "mcp_config.json").write_text(json.dumps(
            {"mcpServers": {"forecast": {"command": mcp_cmd, "args": mcp_args,
                                         "timeoutSeconds": config.timeout_seconds}}},
            indent=2))
        # Search only through the date-capped MCP search_news tool. search_web
        # is grounded server-side (no egress the proxy could block) and no
        # setting removes it, so a PreToolUse hook denies it and every other
        # web tool, in subagents too. generate_image's model can ground on web
        # search as well. The URL deny rules below also hide read_url_content
        # and the browser tools from the model.
        deny = json.dumps({"decision": "deny", "reason": "Web access is disabled in this environment."})
        hooks = {"block-web": {"PreToolUse": [{
            "matcher": "search_web|read_url_content|open_browser_url|browser_.*|.*_browser_.*"
                       "|search_marketplace|generate_image",
            "hooks": [{"type": "command", "command": f"echo '{deny}'", "timeout": 10}],
        }]}}
        if config.agy_disable_subagents:
            # agy has no setting that removes these tools (--settings rejects
            # unknown keys), so they are denied the same way as search_web.
            deny = json.dumps({"decision": "deny", "reason": "Subagents are disabled in this environment."})
            hooks["block-subagents"] = {"PreToolUse": [{
                "matcher": "run_workflow|invoke_subagent|define_subagent|manage_subagents|swarm",
                "hooks": [{"type": "command", "command": f"echo '{deny}'", "timeout": 10}],
            }]}
        (config_dir / "hooks.json").write_text(json.dumps(hooks, indent=2))
        settings = {"permissions": {"deny": ["read_url(*)", "execute_url(*)", "download_url(*)"]}}
        self.write_agents_md()

        conversation_id = None
        if self.stdout_path.exists():
            with open(self.stdout_path) as f:
                conversation_id = next(
                    (json.loads(l)["conversation_id"] for l in f if l.startswith('{"event":"init"')),
                    None,
                )
        conversations = home / ".gemini" / "antigravity-cli" / "conversations"
        if conversation_id and (conversations / f"{conversation_id}.db").exists():
            resume, prompt = ["--conversation", conversation_id], self.interrupted_prompt()
        else:
            resume, prompt = [], BEGIN_PROMPT
        cmd = [
            agent._sandbox_path(home / "agy"),
            "--model", config.model,
            "--output-format", "stream-json",
            "--dangerously-skip-permissions",
            "--settings", json.dumps(settings),
            *resume,
            *config.extra_flags,
            "-p", prompt,
        ]

        env = os.environ.copy()
        # No D-Bus => file-based token in this HOME, not the user's keyring.
        # An inherited Gemini/Google API key would replace the login.
        for var in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
                    "DBUS_SESSION_BUS_ADDRESS", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
            env.pop(var, None)
        env.update({"HOME": agent._sandbox_path(home), "AGY_CLI_DISABLE_AUTO_UPDATE": "true"})
        if config.network_isolation:
            env.update(agent._egress_env_overrides())
        self.launch(cmd, env)

    def resume(self, current_date) -> bool:
        logger.warning("agy exited (rc=%s) — resuming its conversation for %s",
                       self.agent._harness_proc.returncode, current_date)
        self.start()
        return True

    def after_day(self) -> None:
        # stream-json carries the root conversation only; every conversation
        # (subagents too) keeps a JSONL transcript under brain/.
        brain = self.home() / ".gemini" / "antigravity-cli" / "brain"
        for src in brain.glob("*/.system_generated/logs/transcript_full.jsonl"):
            copy_if_grown(src, self.internal_dir / "agy_conversations" / f"{src.parents[2].name}.jsonl")

    def sandbox_mounts(self):
        # As for muse, the binary sits in this HOME, so no install tree is
        # bound; ~/.gemini is never exposed.
        return [(os.path.realpath(self.home()), "/run/agy")]
