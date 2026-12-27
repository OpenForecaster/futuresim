"""prime_agent harness backend."""

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Tuple

from futuresim_agents.minimalHarnessAgent.backends.base import BEGIN_PROMPT, HarnessBackend
from futuresim_agents.minimalHarnessAgent.sandbox import _find_uv

logger = logging.getLogger(__name__)

# The forecast skill package, copied into each agent's prime-agent dir.
SKILL_DIR = Path(__file__).parent / "prime_agent_skill"


class PrimeAgentBackend(HarnessBackend):
    """prime-agent runs one turn and exits, so it is relaunched each day, in a
    fresh session. It reaches the forecast tools through a Python skill that
    calls the MCP server over loopback HTTP."""

    name = "prime_agent"
    returns_immediately = True
    mcp_over_http = True
    # Its kernel venv is prewarmed on the host with an editable install of the
    # forecast skill under the agent dir, so the sandbox keeps the host path.
    agent_dir_at_host_path = True

    def __init__(self, agent):
        super().__init__(agent)
        if self.config.prompt_mode != "default":
            raise ValueError(
                "harness_backend='prime_agent' supports prompt_mode='default' only "
                f"(got {self.config.prompt_mode!r})."
            )
        self.warmed = False

    def paths(self) -> Tuple[str, str, Path]:
        """(bundled node, cli.js, per-agent PRIME_AGENT_CODING_AGENT_DIR).

        prime_agent_path points at <install>/bin/prime-agent, a symlink to the
        bundled cli.js. We exec the bundled node explicitly because cli.js uses
        syntax the system node on this cluster cannot parse.
        """
        cli = shutil.which(self.config.prime_agent_path) or self.config.prime_agent_path
        install = os.path.realpath(os.path.dirname(os.path.dirname(cli)))
        return (
            os.path.join(install, "bin", "node"),
            os.path.realpath(cli),
            self.internal_dir / "prime_agent",
        )

    def mcp_url(self) -> str:
        return f"http://127.0.0.1:{self.agent._mcp_http_port}/mcp"

    def uv_dir(self) -> Path:
        """Scratch dir for uv's cache, Python installs and the kernel venv: uv
        takes flock on these paths, which Lustre does not implement."""
        return self.scratch_dir("prime_agent")

    def write_config(self) -> None:
        """Write prime-agent's per-agent config dir.

        Contains settings.json declaring the forecast MCP server plus the Python
        skill package that imports it into the kernel, copied from SKILL_DIR.
        Living under _internal_dir (rather than the shared ~/.prime/agent) keeps
        parallel agents from racing on sessions and auth, and confines a
        kernel-venv rebuild to this agent.

        The MCP port changes every run, so the skill reads FORECAST_MCP_URL from
        the environment — the installed package never needs rebuilding.
        """
        _, _, pa_dir = self.paths()
        skill = pa_dir / "skills" / "forecast"
        (pa_dir / "home").mkdir(parents=True, exist_ok=True)

        (pa_dir / "settings.json").write_text(json.dumps({
            "mcpServers": {
                "forecast": {
                    "type": "http",
                    "url": self.mcp_url(),
                    # The server is a private loopback endpoint and ignores the
                    # header, but prime-agent treats an integration with no
                    # credentials as disabled.
                    "bearerTokenEnvVar": "FORECAST_MCP_TOKEN",
                }
            },
            # Match the other backends, which disallow WebSearch/WebFetch.
            "bundledSkills": {"websearch": False},
        }, indent=2))

        # Skip any __pycache__ a local import of the skill left in SKILL_DIR.
        shutil.copytree(SKILL_DIR, skill, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        skill_md = skill / "SKILL.md"
        skill_md.write_text(skill_md.read_text().replace(
            "{max_outcomes}", str(self.config.max_outcomes_per_question)))

    def env(self, pa_dir: Path) -> Dict[str, str]:
        """Base environment shared by the host prewarm and the sandboxed run.

        Egress-proxy overrides are added by the caller only for the sandboxed
        run — the in-sandbox proxy port does not exist on the host.
        """
        env = os.environ.copy()
        env["PRIME_AGENT_CODING_AGENT_DIR"] = str(pa_dir)
        # The venv lives beside uv's cache on local scratch (see below); only
        # prime-agent's own state — settings, skills, sessions — stays on the
        # shared FS where it survives the job as a run artifact.
        env["PRIME_AGENT_KERNEL_VENV"] = str(self.uv_dir() / "kernel-venv")
        env["HOME"] = str(pa_dir / "home")
        env["PI_SKIP_VERSION_CHECK"] = "1"
        # prime-agent bootstraps its kernel venv by shelling out to uv, which
        # HTCondor's bare PATH does not include.
        uv_bin = _find_uv()
        if uv_bin:
            env["PATH"] = os.path.dirname(uv_bin) + os.pathsep + env.get("PATH", "")
        # uv locks its cache and Python-install dirs with flock, which Lustre
        # does not implement (os error 38) — so keep them on local scratch even
        # though HOME points at the run dir.
        uv_dir = self.uv_dir()
        env["UV_CACHE_DIR"] = str(uv_dir / "cache")
        env["UV_PYTHON_INSTALL_DIR"] = str(uv_dir / "python")
        env["FORECAST_MCP_TOKEN"] = "local"
        env["FORECAST_MCP_URL"] = self.mcp_url()
        # The MCP server is on loopback; without this the cluster's http_proxy
        # intercepts the request and squid answers 403. Append rather than
        # replace so the cluster's own no_proxy entries survive.
        no_proxy = ",".join(
            x for x in ("127.0.0.1", "localhost", env.get("no_proxy", "")) if x
        )
        env["NO_PROXY"] = no_proxy
        env["no_proxy"] = no_proxy
        if self.config.prime_agent_api_key and self.config.prime_agent_api_key_env:
            env[self.config.prime_agent_api_key_env] = self.config.prime_agent_api_key
        return env

    def prewarm(self, node_bin: str, cli_js: str, env: Dict[str, str]) -> None:
        """Build prime-agent's IPython kernel venv on the host, once.

        The bootstrap downloads Python, ipykernel, and the forecast skill's
        dependencies with uv, which needs PyPI. That is unreachable from inside
        the sandbox, and prime-agent deletes the venv before discovering it
        cannot rebuild it — so the venv is built here, unsandboxed, first.

        `--no-session` keeps this throwaway turn out of the run's sessions.
        """
        if self.warmed:
            return
        venv_python = Path(env["PRIME_AGENT_KERNEL_VENV"]) / "bin" / "python"
        cmd = [
            node_bin, cli_js,
            "--print", "--no-session", "--thinking", "off",
            "--cwd", str(self.workspace),
            "--model", self.config.model,
        ]
        if self.config.prime_agent_provider:
            cmd.extend(["--provider", self.config.prime_agent_provider])
        cmd.extend([
            "--",
            "Run exactly this in the ipython kernel and report its output: "
            "`import forecast; print(1 + 1)`",
        ])
        log_path = self.internal_dir / "prime_agent_kernel_warmup.log"
        logger.info("Prewarming prime-agent kernel venv (host-side)")
        with open(log_path, "a") as log_f:
            subprocess.run(
                cmd, stdin=subprocess.DEVNULL, stdout=log_f, stderr=log_f,
                env=env, timeout=1800,
            )
        if not venv_python.exists():
            raise RuntimeError(
                f"prime-agent kernel venv missing at {venv_python.parent} after "
                f"prewarm; see {log_path}"
            )
        self.warmed = True

    @staticmethod
    def reclaim_dead_leases(pa_dir: Path) -> None:
        """Drop session leases whose owner is gone or is a zombie.

        prime-agent guards each session file with a lease recording the owner's
        pid, and refuses to reopen that session while the owner looks alive. Its
        liveness test is kill(pid, 0) plus a /proc start-time match, and a
        SIGKILLed-but-unreaped process passes both: a zombie keeps its /proc
        entry and its start time unchanged. So a group kill at day end can
        leave a zombie holding the lease, and every later day then dies with
        "Session is already active" (4 launches per day, no predictions).

        A zombie holds no file descriptors and cannot write the session, so
        dropping its lease is safe. Leases whose owner is genuinely running are
        left alone — that is the case the lease exists to protect.
        """
        for lock in sorted((pa_dir / "session-leases").glob("*.lock")):
            try:
                pid = json.loads((lock / "owner.json").read_text())["pid"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
            except OSError:
                stat = ""  # owner is gone entirely
            # State is the field after the parenthesised comm, which may itself
            # contain spaces and ")".
            state = stat[stat.rfind(")") + 2:].split(" ")[0] if stat else ""
            if state and state != "Z":
                continue
            shutil.rmtree(lock, ignore_errors=True)
            logger.warning(
                "reclaimed prime_agent session lease %s held by %s pid %s",
                lock.name, "zombie" if state == "Z" else "dead", pid,
            )

    def start(self, resume: bool = False) -> None:
        node_bin, cli_js, pa_dir = self.paths()
        self.write_config()
        env = self.env(pa_dir)
        self.prewarm(node_bin, cli_js, env)
        self.reclaim_dead_leases(pa_dir)

        if resume:
            prompt = (
                f"Session interrupted and resumed at {self.day_iso}. Re-read "
                "market.csv for today's questions and your existing predictions, "
                "finish any remaining questions, then call "
                "`await forecast.next_day()`."
            )
        elif self.agent._started:
            prompt = (
                f"Day advanced to {self.day_iso}. Re-read market.csv for today's "
                "questions, resolutions, and your existing predictions, then "
                "research, submit updated forecasts, and call "
                "`await forecast.next_day()`."
                + self.agent._next_day_suffix()
            )
        else:
            prompt = BEGIN_PROMPT

        # Every launch opens its own session. `--continue` used to carry one
        # session across all days, but prime-agent leases a session to a live
        # daemon worker that outlives the day's process, so later days died
        # with "Session is already active" and stopped revising forecasts
        # while keeping day-0 coverage — silent, and it cost two full seeds.
        # See notes/prime_agent_session_lease.md. The workspace (market.csv,
        # memory) persists and the day prompt says to re-read it.
        cmd = [
            node_bin, cli_js,
            "--mode", "json",
            "--cwd", str(self.workspace),
            "--thinking", self.config.prime_agent_thinking,
            "--model", self.config.model,
            "--no-context-files",
            "--append-system-prompt", (self.internal_dir / "system_prompt.md").read_text(),
        ]
        if self.config.prime_agent_provider:
            cmd.extend(["--provider", self.config.prime_agent_provider])
        cmd.extend([*self.config.extra_flags, "--", prompt])
        # The in-sandbox proxy port does not exist on the host, so the prewarm
        # env above goes without these.
        if self.config.network_isolation:
            env.update(self.agent._egress_env_overrides())
        self.launch(cmd, env)

    def resume(self, current_date) -> bool:
        """Relaunch after an early exit; the prompt points the new session at
        what was already submitted today."""
        rc = self.agent._harness_proc.returncode if self.agent._harness_proc else "?"
        self.start(resume=True)
        logger.warning("prime_agent exited (rc=%s) — relaunched for %s", rc, current_date)
        return True

    def install_binds(self):
        # prime-agent ships its own node runtime: <install>/bin/{node,
        # prime-agent} + <install>/lib/node_modules/prime-agent. Its state
        # (settings, skills, sessions, HOME) is under the agent dir, bound rw;
        # the shared ~/.prime/agent is never exposed.
        args = []
        cli = shutil.which(self.config.prime_agent_path) or self.config.prime_agent_path
        install = os.path.realpath(os.path.dirname(os.path.dirname(cli)))
        if os.path.exists(install):
            args.extend(["--ro-bind", install, install])
        # uv builds the kernel venv. It is prewarmed on the host, but bind it
        # ro so a rebuild attempt fails cleanly instead of half-way.
        uv_bin = _find_uv()
        if uv_bin:
            args.extend(["--ro-bind", uv_bin, uv_bin])
        # The prewarmed kernel venv, its interpreter and uv's cache. rw because
        # the kernel writes __pycache__ under the venv on import.
        uv_dir = str(self.uv_dir())
        args.extend(["--bind", uv_dir, uv_dir])
        return args
