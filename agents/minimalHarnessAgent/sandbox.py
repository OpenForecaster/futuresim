"""bwrap sandbox, egress proxy and MCP relay plumbing for MinimalHarnessAgent."""

import hashlib
import logging
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from futuresim_agents.minimalHarnessAgent.config import DEFAULT_EGRESS_ALLOWLIST
from futuresim_agents.minimalHarnessAgent.sandbox_common import (
    egress_bridge_command,
    proxy_env,
    resolve_socat_cmd,
    terminate_process,
    write_mcp_connector,
)

logger = logging.getLogger(__name__)


def _find_uv() -> str:
    """Absolute path to uv, or "" if absent.

    prime-agent shells out to uv to build its kernel venv. HTCondor jobs start
    with a bare PATH that omits ~/.local/bin, so `which` alone is not enough.
    """
    uv = shutil.which("uv") or os.path.expanduser("~/.local/bin/uv")
    return os.path.realpath(uv) if os.path.exists(uv) else ""


class SandboxMixin:
    def _detect_embedding_server(self) -> str:
        """Locate the vLLM embedding server started by the driver.

        Prefers $FSIM_EMBEDDING_URL (set by scripts/run_forecast_sim.py after the
        driver-owned vLLMInference is warm) so parallel sims with multiple
        vLLMs on the same host don't grab a sibling sim's server. Falls back
        to scanning 127.0.0.1:8001-8009 for a /v1/models 200 if the env var
        is unset (legacy callers / external launchers).
        Uses 127.0.0.1 to bypass any HTTP proxy that intercepts 'localhost'.
        Returns the server URL or empty string."""
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        env_url = os.environ.get("FSIM_EMBEDDING_URL", "").strip()
        if env_url:
            try:
                req = urllib.request.Request(f"{env_url}/v1/models", method="GET")
                with opener.open(req, timeout=2) as resp:
                    if resp.status == 200:
                        logger.info("Using embedding server from FSIM_EMBEDDING_URL: %s", env_url)
                        return env_url
            except Exception as e:
                logger.warning(
                    "FSIM_EMBEDDING_URL=%s set but unreachable (%s); falling back to port scan",
                    env_url, e)

        for port in range(8001, 8010):
            url = f"http://127.0.0.1:{port}"
            try:
                req = urllib.request.Request(f"{url}/v1/models", method="GET")
                with opener.open(req, timeout=2) as resp:
                    if resp.status == 200:
                        logger.info("Found running embedding server at %s (scan)", url)
                        return url
            except Exception:
                continue
        return ""

    # ── egress proxy (network_isolation) ───────────────────────────────

    def _start_egress_proxy(self) -> None:
        """Start the host-side allowlist proxy daemon on a per-agent unix socket.

        Idempotent — second call is a no-op if the daemon is already running.
        Sockets live on local scratch (Condor scratch / /tmp) since unix-domain
        sockets aren't reliable on shared FS (Lustre/NFS), and are bind-mounted
        into the sandbox at /run/egress (see _sandbox_mounts).
        """
        if self._egress_proc is not None and self._egress_proc.poll() is None:
            return
        scratch = os.path.realpath(os.environ.get("_CONDOR_SCRATCH_DIR") or tempfile.gettempdir())
        # Name the dir after a hash of this agent's internal dir alone: that path
        # already contains both the run (sim_name/timestamp) and the agent_id, so
        # parallel sims can't collide. Spelling out agent_id here too would only
        # be cosmetic, and long model names ("deepseek_deepseek-v4-pro-0813")
        # pushed the socket past the ~108-byte AF_UNIX limit.
        run_tag = hashlib.sha1(
            str(Path(self._internal_dir).resolve()).encode()
        ).hexdigest()[:12]
        d = Path(scratch) / f"egress_{run_tag}"
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        self._egress_dir = d
        self._egress_proxy_sock = d / "proxy.sock"

        # Detect a running embedding server so we can raw-forward it. Detection
        # runs on the host (where loopback works); the resulting URL is
        # rewritten so the in-sandbox bridge port matches.
        host_embed_url = self._detect_embedding_server()
        raw_forwards: List[str] = []
        if host_embed_url:
            self._egress_embed_port = int(host_embed_url.rsplit(":", 1)[1])
            self._egress_embed_sock = d / "embed.sock"
            raw_forwards.append(f"{self._egress_embed_sock}=127.0.0.1:{self._egress_embed_port}")

        allow = list(self.config.egress_allowlist) or list(DEFAULT_EGRESS_ALLOWLIST)

        proxy_script = str(Path(__file__).resolve().parent / "egress_proxy.py")
        repo_root = str(Path(__file__).resolve().parents[2])
        venv_python = os.path.join(repo_root, ".venv", "bin", "python")
        python_cmd = venv_python if os.path.exists(venv_python) else sys.executable

        cmd = [python_cmd, proxy_script,
               "--proxy-socket", str(self._egress_proxy_sock)]
        for a in allow:
            cmd.extend(["--allow", a])
        for rf in raw_forwards:
            cmd.extend(["--raw-forward", rf])

        # ready_fd: the proxy writes "ready\n" once both servers are listening.
        r_fd, w_fd = os.pipe()
        cmd.extend(["--ready-fd", str(w_fd)])

        log_path = self._internal_dir / "egress_proxy.log"
        log_f = open(log_path, "a")
        logger.info("Starting egress proxy: %s", " ".join(cmd))
        self._egress_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            pass_fds=(w_fd,),
        )
        os.close(w_fd)
        # Block until the proxy reports ready (or dies / 5s timeout).
        ready = b""
        try:
            os.set_blocking(r_fd, False)
            deadline = time.time() + 5.0
            while time.time() < deadline:
                try:
                    chunk = os.read(r_fd, 16)
                    if chunk:
                        ready += chunk
                        if b"ready" in ready:
                            break
                except BlockingIOError:
                    pass
                if self._egress_proc.poll() is not None:
                    break
                time.sleep(0.05)
        finally:
            os.close(r_fd)
        if b"ready" not in ready:
            raise RuntimeError(
                f"egress proxy failed to become ready (rc={self._egress_proc.poll()}); "
                f"see {log_path}"
            )

    def _stop_egress_proxy(self) -> None:
        terminate_process(self._egress_proc)
        self._egress_proc = None

    # ── MCP relay (sandbox=True) ───────────────────────────────────────

    def _mcp_search_budget_args(self) -> List[str]:
        backend = str(self.config.search_backend).strip().lower()
        if backend in ("exa", "perplexity", "parallel") and self.config.max_exa_searches is not None:
            return ["--max-exa-searches", str(self.config.max_exa_searches)]
        return []

    def _mcp_tool_filter_args(self) -> List[str]:
        if self.config.prompt_mode == "static_search":
            return ["--enabled-tools", "submit_forecasts"]
        if self.config.prompt_mode == "warmup":
            return ["--enabled-tools", "search_news,submit_forecasts"]
        return []

    def _mcp_server_cmd(self) -> Tuple[str, List[str]]:
        """(python, args) that run this agent's mcp_server.py on the host."""
        repo_root = str(Path(__file__).resolve().parents[2])
        venv_python = os.path.join(repo_root, ".venv", "bin", "python")
        python_cmd = venv_python if os.path.exists(venv_python) else sys.executable
        embed_server_url = self._detect_embedding_server()
        mcp_args = [
            str(Path(__file__).resolve().parent / "mcp_server.py"),
            "--workspace", str(self.workspace),
            "--internal-dir", str(self._internal_dir),
            "--repo-root", repo_root,
            "--search-db", self.config.search_db or "",
            "--search-backend", self.config.search_backend or "",
            "--embedding-model", self.config.embedding_model or "",
            "--openreward-search-url", self.config.openreward_search_url or "",
            "--openreward-fetch-url", self.config.openreward_fetch_url or "",
            "--handholding-version", self.config.handholding_version,
            "--agent-id", self.agent_id,
        ]
        mcp_args.extend(self._mcp_tool_filter_args())
        mcp_args.extend(self._mcp_search_budget_args())
        if embed_server_url:
            mcp_args.extend(["--embedding-server-url", embed_server_url])
        if self.config.prompt_mode == "active_memory2":
            mcp_args.append("--enable-memory-tools")
        return python_cmd, mcp_args

    def _build_mcp_invocation(self) -> Tuple[str, List[str]]:
        """Return (command, args) for the harness' MCP config.

        sandbox=False: the harness spawns mcp_server.py as a child process
        directly. The MCP server runs alongside the harness with full repo
        access — this is the pre-refactor behavior.

        sandbox=True: the MCP server runs on the host (started via
        _start_mcp_relay) and the harness reaches it through a per-agent
        unix socket. The harness invokes `socat - UNIX-CONNECT:<sock>` as
        its MCP child; socat bridges Claude Code's stdio to the host's
        socat, which forks a fresh mcp_server.py per connection. Keeping
        the MCP server (and therefore search_db, lancedb, and the
        embedding model) on the host prevents the sandboxed harness from
        bypassing date-capping by querying the index directly.
        """
        if self.config.sandbox:
            if self._mcp_relay_sock is None:
                raise RuntimeError(
                    "MCP relay socket not initialized; "
                    "_start_mcp_relay must run before _build_mcp_invocation"
                )
            if self._mcp_bridge_wrapper is not None:
                return (self._sandbox_path(self._mcp_bridge_wrapper), [])
            return (resolve_socat_cmd(),
                    ["-", f"UNIX-CONNECT:{self._sandbox_path(self._mcp_relay_sock)}"])

        return self._mcp_server_cmd()

    def _start_mcp_relay(self) -> None:
        """Spawn host-side MCP server bridged via a unix socket. Idempotent.

        Only used when sandbox=True. The host listener is `socat
        UNIX-LISTEN:<sock>,fork EXEC:<wrapper.sh>`; each new connection
        from inside the sandbox forks a fresh mcp_server.py wired through
        the wrapper script's stdio. The wrapper exists so paths with
        spaces don't trip socat's whitespace-split EXEC parser.
        """
        if self._mcp_relay_proc is not None and self._mcp_relay_proc.poll() is None:
            return

        scratch = os.path.realpath(os.environ.get("_CONDOR_SCRATCH_DIR") or tempfile.gettempdir())
        run_tag = hashlib.sha1(
            str(Path(self._internal_dir).resolve()).encode()
        ).hexdigest()[:8]
        # AF_UNIX caps the whole socket path at 108 bytes, and socat silently
        # truncates past that — it binds the short path while we wait for the
        # full one, so the run dies with "socket did not appear within 5s".
        # run_tag alone makes this directory unique (it hashes the per-agent
        # internal dir); the agent_id is here only to stay readable on the
        # execute node, so trim it to the budget the longest socket filename
        # leaves. deepseek-v4-flash-0731 is what first blew past the limit.
        budget = 107 - len(scratch) - len("/mcp__") - len(run_tag) - len("/mcp_http.sock")
        d = Path(scratch) / f"mcp_{self.agent_id[:max(budget, 0)]}_{run_tag}"
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        self._mcp_relay_dir = d
        self._mcp_relay_sock = d / "mcp.sock"

        # Stale socket from a prior run will block bind; remove it.
        if self._mcp_relay_sock.exists() or self._mcp_relay_sock.is_symlink():
            self._mcp_relay_sock.unlink()

        python_cmd, mcp_args = self._mcp_server_cmd()

        if self.backend.mcp_over_http:
            self._start_mcp_http_relay(d, python_cmd, mcp_args)
            return

        wrapper = d / "launch_mcp.sh"
        wrapper.write_text(
            "#!/bin/sh\nexec " + shlex.join([python_cmd, *mcp_args]) + "\n"
        )
        wrapper.chmod(0o755)

        # Runs inside the sandbox, so it names the socket by its sandbox path.
        bridge_wrapper = d / "connect_mcp.sh"
        write_mcp_connector(bridge_wrapper, self._sandbox_path(self._mcp_relay_sock))
        self._mcp_bridge_wrapper = bridge_wrapper

        # NOTE: do NOT add `stderr` to the EXEC option — that dup2's the
        # subprocess's stderr onto stdout, which corrupts the JSON-RPC
        # stream the harness reads back over the unix socket. Leaving it
        # off keeps mcp_server.py stderr on socat's parent stderr (which
        # we redirect into mcp_relay.log below).
        cmd = [
            resolve_socat_cmd(prefer_path=True),
            f"UNIX-LISTEN:{self._mcp_relay_sock},fork",
            f"EXEC:{wrapper}",
        ]
        log_path = self._internal_dir / "mcp_relay.log"
        log_f = open(log_path, "a")
        logger.info("Starting MCP relay: %s", " ".join(cmd))
        self._mcp_relay_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
        )

        # Wait for socat to bind. socat creates the socket synchronously
        # before accepting; 5s is generous.
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if self._mcp_relay_sock.exists():
                return
            if self._mcp_relay_proc.poll() is not None:
                raise RuntimeError(
                    f"MCP relay died before listening (rc={self._mcp_relay_proc.returncode}); "
                    f"see {log_path}"
                )
            time.sleep(0.05)
        raise RuntimeError(
            f"MCP relay socket {self._mcp_relay_sock} did not appear within 5s; see {log_path}"
        )

    def _start_mcp_http_relay(
        self, relay_dir: Path, python_cmd: str, mcp_args: List[str]
    ) -> None:
        """Serve MCP over loopback HTTP for the prime_agent backend.

        prime-agent reaches MCP from inside its IPython kernel and its host
        drops non-HTTP server entries, so streamable-http replaces the
        per-connection socat stdio bridge. The server still runs host-side, so
        search_db and the embedding model stay out of the sandbox as before.

        With network_isolation the sandbox has its own netns and cannot see the
        host's 127.0.0.1, so a unix socket in the bind-mounted relay dir bridges
        the two loopbacks. Both sides listen on the same port number, which
        keeps the URL in settings.json correct in every configuration.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self._mcp_http_port = s.getsockname()[1]

        log_path = self._internal_dir / "mcp_relay.log"
        log_f = open(log_path, "a")
        cmd = [
            python_cmd, *mcp_args,
            "--transport", "streamable-http",
            "--http-port", str(self._mcp_http_port),
        ]
        logger.info("Starting MCP HTTP server: %s", " ".join(cmd))
        self._mcp_relay_proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log_f, stderr=log_f,
        )

        deadline = time.time() + 30.0
        while time.time() < deadline:
            if self._mcp_relay_proc.poll() is not None:
                raise RuntimeError(
                    f"MCP HTTP server died before listening "
                    f"(rc={self._mcp_relay_proc.returncode}); see {log_path}"
                )
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.5)
                if probe.connect_ex(("127.0.0.1", self._mcp_http_port)) == 0:
                    break
            time.sleep(0.2)
        else:
            raise RuntimeError(
                f"MCP HTTP server did not listen on 127.0.0.1:{self._mcp_http_port} "
                f"within 30s; see {log_path}"
            )

        if not self.config.network_isolation:
            return

        self._mcp_http_sock = relay_dir / "mcp_http.sock"
        if self._mcp_http_sock.exists() or self._mcp_http_sock.is_symlink():
            self._mcp_http_sock.unlink()
        bridge_cmd = [
            resolve_socat_cmd(prefer_path=True),
            f"UNIX-LISTEN:{self._mcp_http_sock},fork",
            f"TCP-CONNECT:127.0.0.1:{self._mcp_http_port}",
        ]
        logger.info("Starting MCP HTTP unix bridge: %s", " ".join(bridge_cmd))
        self._mcp_http_bridge_proc = subprocess.Popen(
            bridge_cmd, stdin=subprocess.DEVNULL, stdout=log_f, stderr=log_f,
        )
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if self._mcp_http_sock.exists():
                return
            if self._mcp_http_bridge_proc.poll() is not None:
                raise RuntimeError(
                    f"MCP HTTP unix bridge died before listening "
                    f"(rc={self._mcp_http_bridge_proc.returncode}); see {log_path}"
                )
            time.sleep(0.05)
        raise RuntimeError(
            f"MCP HTTP unix bridge socket {self._mcp_http_sock} did not appear "
            f"within 5s; see {log_path}"
        )

    def _stop_mcp_relay(self) -> None:
        terminate_process(self._mcp_http_bridge_proc)
        self._mcp_http_bridge_proc = None
        if self._mcp_http_sock and self._mcp_http_sock.exists():
            self._mcp_http_sock.unlink(missing_ok=True)
        terminate_process(self._mcp_relay_proc)
        self._mcp_relay_proc = None
        if self._mcp_relay_sock and self._mcp_relay_sock.exists():
            try:
                self._mcp_relay_sock.unlink()
            except OSError:
                pass
        self._mcp_bridge_wrapper = None

    def _wrap_for_egress_bridge(self, cmd: List[str]) -> List[str]:
        """Prefix `cmd` with a /bin/sh wrapper that starts socat sidecars
        (TCP-listen on sandbox loopback → unix-connect to bind-mounted host
        socket) and then exec's the harness. Only applied when
        network_isolation=True."""
        raw_bridges = []
        if self._egress_embed_sock and self._egress_embed_port:
            raw_bridges.append((self._sandbox_path(self._egress_embed_sock), self._egress_embed_port))
        # prime_agent reaches MCP over HTTP rather than stdio, so its loopback
        # port needs the same treatment (NO_PROXY keeps it off the egress proxy).
        if self._mcp_http_sock and self._mcp_http_port:
            raw_bridges.append((self._sandbox_path(self._mcp_http_sock), self._mcp_http_port))
        return egress_bridge_command(
            cmd,
            proxy_sock=self._sandbox_path(self._egress_proxy_sock),
            proxy_port=self._egress_proxy_port,
            raw_bridges=raw_bridges,
            socat_cmd=resolve_socat_cmd(),
        )

    def _egress_env_overrides(self) -> Dict[str, str]:
        """Env vars to set in the harness subprocess so SDK clients route
        through the in-sandbox bridge to the host proxy. NO_PROXY keeps
        loopback calls (embedding server via its raw-forward bridge) local."""
        return proxy_env(self._egress_proxy_port)

    def _sandbox_mounts(self) -> List[Tuple[str, str]]:
        """(host realpath, in-sandbox path) for each per-agent dir.

        The run dir spells out the sim name, model, split and launch
        timestamp, so it appears inside the sandbox as a neutral /agent
        (workspace at /agent/workspace) and the scratch socket/state dirs
        under /run. Paths handed to the harness go through _sandbox_path.
        _build_bwrap_cmd binds the /run dirs whole but only a few entries
        of the agent dir.
        Backends with agent_dir_at_host_path (prime_agent) keep the realpath:
        its kernel venv is prewarmed on the host with an editable install of
        the forecast skill under this dir.
        """
        internal = os.path.realpath(str(self._internal_dir))
        agent_dir = internal if self.backend.agent_dir_at_host_path else "/agent"
        mounts = [(internal, agent_dir), *self.backend.sandbox_mounts()]
        for host, inner in ((self._egress_dir, "/run/egress"), (self._mcp_relay_dir, "/run/mcp")):
            if host and os.path.exists(host):
                mounts.append((os.path.realpath(str(host)), inner))
        return mounts

    def _sandbox_path(self, path: Any) -> str:
        """Where a host path appears inside the sandbox (unchanged without one)."""
        if not self.config.sandbox:
            return str(path)
        real = os.path.realpath(str(path))
        for host, inner in self._sandbox_mounts():
            if real == host or real.startswith(host + "/"):
                return inner + real[len(host):]
        return real

    def _build_bwrap_cmd(self, inner_cmd: List[str]) -> List[str]:
        """Wrap `inner_cmd` in bwrap for filesystem isolation.

        The sandbox hides everything by default and only exposes the
        absolute minimum the harness binary needs to run:
          - workspace (rw, /agent/workspace) — harness cwd; articles/,
            memory/, market.csv, plus any files the model writes
          - mcp_relay_dir (rw, /run/mcp) — per-agent unix socket for the
            host-side MCP server (the only path through which retrieval is
            reachable)
          - harness binary install tree (ro), harness state dirs (rw):
              codex:       per-agent CODEX_HOME on local scratch (/run/codex)
              claude_code: /agent/{claude_config (rw), mcp_config.json,
                           system_prompt.md (ro)}
              dsh:         /agent/{dsh_home (rw), dsh_patch.json (ro)}
              prime_agent: the whole _internal_dir (rw, at its realpath)
              opencode:    ~/.cache|.local|.config/opencode plus an
                           XDG_DATA_HOME scratch for its SQLite session DB
                           (/run/opencode)
          - /usr, /etc, /lib, /lib64, /bin, /sbin (ro) — OS tools/libs
            (provides /usr/bin/python3, socat, sh, curl, etc.)
          - /proc (fresh procfs by default, or host read-only with
            sandbox_proc_mode="host_ro"; private PID namespace either way),
            /dev (stripped), /tmp (tmpfs)

        NOT bound (stays invisible to the model):
          - the rest of _internal_dir — state.json (resolution events carry
            the dataset split name), signals/, and the driver's logs
          - the forecast-sim repo itself — the harness binary is
            self-contained and the MCP server runs host-side; binding the
            repo would expose analysis/reports/ ground-truth tables,
            prior-run logs under logs/sims/, and other sim state
          - .venv / sys.base_prefix — no Python is invoked inside the
            sandbox; system /usr/bin/python3 is sufficient when needed
          - search_db / lancedb / embedding_model — retrieval lives on the
            host behind the MCP relay, so the harness can only search via
            `mcp__forecast__search_news`, where date-capping is enforced
          - articles_base — date-gating is enforced by hardlinks we placed in
            workspace/articles; articles_base itself is unreachable
          - FSIM_DATASET_PATH — HF dataset with resolution labels
          - sibling sim dirs, daily_metrics.csv, test_daily_metrics.csv,
            actions.jsonl, matcher.jsonl in parent output dir
          - ~/.claude, ~/.claude.json, ~/.cache/claude-cli-nodejs — other
            sessions' transcripts, prompt history and MCP logs
          - /home outside explicitly bound harness subdirs

        The per-agent dirs are mounted at neutral paths (see _sandbox_mounts)
        so the run dir's name (sim, model, split, timestamp) never reaches the
        model through cwd, tool output or config paths. /proc/self/mountinfo
        still lists bind sources; only a private procfs would hide that.
        Install trees are bound at their realpath, and top-level symlink
        aliases (/fast, /is/cluster/fast) are recreated via --symlink so code
        using aliased paths still resolves.

        By default, network is kept via --share-net so OpenRouter + the local
        vLLM embedding server at 127.0.0.1:800x remain reachable. When
        network_isolation=True, --share-net is replaced with --unshare-net
        and outbound traffic is funnelled through the host-side allowlist
        proxy (see _start_egress_proxy + _wrap_for_egress_bridge).
        """
        args = [
            "bwrap",
            "--unshare-net" if self.config.network_isolation else "--share-net",
            "--die-with-parent",
            "--unshare-ipc",
            "--unshare-uts",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/etc", "/etc",
            "--ro-bind-try", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/bin", "/bin",
            "--ro-bind-try", "/sbin", "/sbin",
        ]
        # Private PID namespace in both proc modes: bwrap is its init, so
        # background children (the egress socat bridges) die with the harness
        # instead of outliving it and pinning the sandbox's mounts.
        args.append("--unshare-pid")
        if self.config.sandbox_proc_mode == "new":
            args.extend(["--proc", "/proc"])
        else:
            # Some Condor execution environments forbid mounting a new procfs,
            # so expose the host/job one read-only instead.
            args.extend(["--ro-bind", "/proc", "/proc"])

        # Recreate top-level path aliases BEFORE any binds whose DEST would
        # implicitly create the alias dir as tmpfs. Each alias only resolves
        # to paths we separately bind below, so this leaks no data.
        # (e.g. on this cluster /home -> /lustre/home, /fast -> /lustre/fast/fast.)
        for alias in ("/home", "/fast", "/is/cluster/fast"):
            if os.path.islink(alias):
                target = os.readlink(alias)
                if not os.path.isabs(target):
                    target = os.path.normpath(os.path.join(os.path.dirname(alias), target))
                # Strip any trailing slash that readlink may return.
                target = target.rstrip("/") or "/"
                args.extend(["--symlink", target, alias])

        # Per-agent scratch dirs (MCP relay, egress, harness state) at their
        # neutral in-sandbox paths. Of the agent dir itself only what the
        # harness reads is exposed: state.json (its resolution events name
        # the dataset split), signals/ and the driver logs stay host-side.
        # prime_agent keeps the whole dir (kernel venv, HOME live there).
        internal = os.path.realpath(str(self._internal_dir))
        whole_dir = self.backend.agent_dir_at_host_path
        for host, inner in self._sandbox_mounts():
            if host != internal or whole_dir:
                args.extend(["--bind", host, inner])
        if not whole_dir:
            exposed = [("--bind-try", "workspace"), *self.backend.exposed_files]
            for flag, name in exposed:
                host = os.path.join(internal, name)
                args.extend([flag, host, self._sandbox_path(host)])

        # Overlay workspace/articles as read-only. Articles are hardlinked from
        # articles_base — since hardlinks share permissions with the source,
        # a write through the hardlink would corrupt articles_base. The ro
        # overlay blocks writes regardless. Driver writes on the host side are
        # unaffected (they go straight to the filesystem, not through bwrap).
        articles = os.path.realpath(str(self.workspace / "articles"))
        if os.path.exists(articles):
            args.extend(["--ro-bind", articles, self._sandbox_path(articles)])

        # The forecast-sim repo is intentionally NOT bound. Earlier the
        # MCP server ran inside the sandbox and needed agents/, environment/,
        # and the repo's .venv. The MCP server now runs host-side over the
        # unix-socket relay (see _start_mcp_relay), and the harness binaries
        # (codex/claude/opencode) are self-contained — none of them import
        # repo Python. Binding the repo would re-expose analysis/reports/
        # ground-truth tables, sibling-run logs under logs/sims/, prior-run
        # state.json, and the YAML configs themselves, all of
        # which would let the model recover answers without any retrieval.

        # LanceDB search_db and the embedding_model are intentionally NOT
        # bound when sandbox=True. They live on the host alongside the
        # MCP relay (see _start_mcp_relay); the harness reaches search via
        # the MCP `search_news` tool only, where date-capping is enforced.
        # Binding the index here would let the harness open lancedb
        # directly and bypass the date filter.

        # Harness binary install tree (ro) and any state dirs it needs.
        args.extend(self.backend.install_binds())

        args.extend(["--chdir", self._sandbox_path(self.workspace)])
        args.append("--")
        # When network_isolation is on, prefix the harness with a tiny shell
        # that brings up TCP→Unix-socket bridges before exec'ing the harness.
        if self.config.network_isolation:
            inner_cmd = self._wrap_for_egress_bridge(list(inner_cmd))
        args.extend(inner_cmd)
        return args

    def _maybe_sandbox(self, cmd: List[str]) -> List[str]:
        """Return cmd wrapped in bwrap when sandbox is enabled, else unchanged."""
        if self.config.sandbox:
            return self._build_bwrap_cmd(cmd)
        return cmd
