"""Base class for the harness CLI backends.

A backend wraps one coding-agent CLI. MinimalHarnessAgent owns the day loop,
the MCP server and the sandbox; a backend knows how to launch its CLI for a
day, relaunch it after an early exit, what the sandbox must expose for it, and
which transcripts to copy out of node-local scratch.
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import weakref
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

BEGIN_PROMPT = (
    "Begin forecasting. Read market.csv to see your questions, "
    "then research and submit predictions."
)


def copy_if_grown(src: Path, dst: Path) -> None:
    """Copy a transcript that is new or has grown since the last copy."""
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


class HarnessBackend:
    name = ""
    # The CLI exits after each sim day (MCP next_day returns at once), so the
    # agent relaunches it daily instead of signalling one long-lived session.
    returns_immediately = False
    # Supports the prompt modes that give each day or question a fresh session
    # with the full task as the user prompt (active_memory{,2}, warmup,
    # static_search).
    fresh_session_modes = False
    # Reaches the MCP server over loopback HTTP instead of a stdio command.
    mcp_over_http = False
    # The sandbox binds the whole agent dir at its host path instead of
    # exposing a few entries of it at the neutral /agent.
    agent_dir_at_host_path = False
    # Extra (bwrap flag, name) entries of the agent dir the sandbox exposes.
    exposed_files: Tuple[Tuple[str, str], ...] = ()

    def __init__(self, agent):
        # Weak, so agent <-> backend is not a reference cycle: the agent must
        # still be freed (and __del__ -> cleanup() run) as soon as it is
        # dropped, e.g. each finished warmup worker.
        self.agent = weakref.proxy(agent)
        self.config = agent.config
        self.internal_dir = agent._internal_dir
        self.workspace = agent.workspace

    @property
    def stdout_path(self) -> Path:
        return self.internal_dir / f"{self.name}_stdout.jsonl"

    @property
    def stderr_path(self) -> Path:
        return self.internal_dir / f"{self.name}_stderr.log"

    def start(self) -> None:
        """Launch the CLI for the current sim day."""
        raise NotImplementedError

    def resume(self, current_date) -> bool:
        """Relaunch after the CLI exited before next_day. False: cannot resume."""
        return False

    def after_day(self) -> None:
        """Copy transcripts kept outside the run dir once the day is over."""

    def sandbox_mounts(self) -> List[Tuple[str, str]]:
        """(host realpath, in-sandbox path) of per-agent dirs on scratch."""
        return []

    def install_binds(self) -> List[str]:
        """bwrap args exposing the CLI's install tree (and any state dirs)."""
        return []

    def scratch_dir(self, prefix: str) -> Path:
        """Per-agent dir on node-local scratch.

        SQLite and uv's flock fail on Lustre (mounted noflock), so state that
        needs them lives here. The hash of the agent dir keeps parallel sims
        with the same agent_id apart.
        """
        scratch = os.path.realpath(os.environ.get("_CONDOR_SCRATCH_DIR") or tempfile.gettempdir())
        run_tag = hashlib.sha1(str(self.internal_dir.resolve()).encode()).hexdigest()[:8]
        d = Path(scratch) / f"{prefix}_{self.agent.agent_id}_{run_tag}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def launch(self, cmd: List[str], env: Dict[str, str]) -> None:
        """Spawn `cmd` (sandboxed if configured), appending to this backend's logs."""
        agent = self.agent
        for f in (agent._stdout_log, agent._stderr_log):
            if f and not f.closed:
                f.close()
        launch_cmd = agent._maybe_sandbox(cmd)
        popen_cwd = None if self.config.sandbox else str(self.workspace)
        # Debug record of the exact launch. Keys live only in env, never in
        # argv, so env is deliberately left out of this file.
        with open(agent._internal_dir / f"{self.name}_launch.json", "w") as f:
            json.dump({
                "cmd": launch_cmd,
                "cwd": popen_cwd,
                "codex_home": env.get("CODEX_HOME", ""),
                "sandbox": bool(self.config.sandbox),
                "network_isolation": bool(self.config.network_isolation),
                "sandbox_proc_mode": self.config.sandbox_proc_mode,
            }, f, indent=2)
        # Prompts (and prime_agent's inlined system prompt) run to kilobytes.
        logger.info("Starting %s%s%s: %s", self.name,
                    " [sandboxed]" if self.config.sandbox else "",
                    " [net-isolated]" if self.config.network_isolation else "",
                    " ".join(a if len(a) <= 300 else a[:300] + "..." for a in launch_cmd))
        # Append mode so per-day relaunches keep earlier days' output.
        agent._stdout_log = open(self.stdout_path, "a")
        agent._stderr_log = open(self.stderr_path, "a")
        agent._harness_proc = subprocess.Popen(
            launch_cmd,
            stdin=subprocess.DEVNULL,
            stdout=agent._stdout_log,
            stderr=agent._stderr_log,
            # bwrap sets cwd via --chdir; cwd= here would chdir on the host first.
            cwd=popen_cwd,
            env=env,
            # Own process group, so reaping a straggler can signal the whole
            # tree without also killing this driver.
            start_new_session=True,
        )

    # ── prompts ────────────────────────────────────────────────────────

    @property
    def day_iso(self) -> str:
        return self.agent._current_date.isoformat() if self.agent._current_date else ""

    @property
    def initial_prompt(self) -> str:
        """First prompt of a fresh session: the full task in the fresh-session
        modes (set by the active-memory or warmup prompt builder), else BEGIN."""
        return self.agent._initial_prompt_override or BEGIN_PROMPT

    def day_advanced_prompt(self) -> str:
        return (
            f"Simulation advanced to {self.day_iso}. Re-read market.csv "
            "for the new day's questions, resolutions, "
            "and your existing predictions; update predictions where "
            "new info changes your view, then call next_day."
            + self.agent._next_day_suffix()
        )

    def interrupted_prompt(self) -> str:
        return (
            f"Simulation resumed at {self.day_iso}. The previous session was "
            "interrupted; re-read market.csv for the "
            "current day's questions, resolutions, and your existing "
            "predictions, then continue research, update predictions "
            "where new info changes your view, and call next_day."
        )

    def write_agents_md(self) -> None:
        """Copy system_prompt.md to workspace/AGENTS.md, which the CLI loads as
        project instructions."""
        (self.workspace / "AGENTS.md").write_text(
            (self.internal_dir / "system_prompt.md").read_text())
