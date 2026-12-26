"""
MinimalHarnessAgent — forecasting agent that delegates each simulation day to a
harness CLI (see ``backends/`` for the supported harnesses).

The first call to act() spawns the harness + its MCP server.  Later calls
either signal the MCP server (via a file-based continue signal) so a still-running
session moves on to the next day, or relaunch the harness when its backend
exits after each day.
"""
import json
import logging
import os
import shutil
import signal
import subprocess
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from futuresim_agents.base import BaseAgent
from futuresim_agents.minimalHarnessAgent.backends import BACKENDS
from futuresim_agents.minimalHarnessAgent.config import FULL_PROMPT_MODES, MinimalHarnessConfig
from futuresim_agents.minimalHarnessAgent.sandbox import SandboxMixin
from futuresim_agents.minimalHarnessAgent.warmup import WarmupMixin
from futuresim_agents.minimalHarnessAgent.workspace import WorkspaceMixin
from futuresim_agents.minimalHarnessAgent.prompts.prompt import build_feedback_recap, build_handholding_reminders
from environment.interfaces import PredictionSubmission

logger = logging.getLogger(__name__)


class MinimalHarnessAgent(SandboxMixin, WorkspaceMixin, WarmupMixin, BaseAgent):
    """Forecasting agent backed by a native coding-agent harness (self.backend)."""

    def __init__(
        self,
        agent_id: str,
        config: MinimalHarnessConfig,
        search_tool: Any = None,
        agent_dir: str = "",
        articles_base: str = "",
    ):
        super().__init__(agent_id)
        self.config = config
        if not self.config.search_backend and str(self.config.search_db).strip().lower() == "brave":
            self.config.search_backend = "brave"
        self.search_tool = search_tool
        # agent_dir is the top-level agent directory.
        # _internal_dir: driver/MCP coordination (signals, mcp_config, logs) — CC doesn't see this.
        # workspace: CC's working directory (--add-dir) — only what CC needs.
        self._internal_dir = Path(agent_dir)
        self.workspace = self._internal_dir / "workspace"
        self.articles_base = Path(articles_base or config.articles_base)
        self._harness_proc: Optional[subprocess.Popen] = None
        self._stdout_log = None
        self._stderr_log = None
        self._started = False
        self._current_date: Optional[date] = None
        # Last session's date and the running totals behind the results recap
        # that _next_day_suffix gives respawned backends.
        self._previous_date: Optional[date] = None
        self._feedback_cumulative: dict = {}
        self._resume_attempts: Dict[date, int] = {}
        self._bootstrap_applied: bool = False

        # Egress proxy state (network_isolation=True). Started lazily on first act().
        self._egress_proc: Optional[subprocess.Popen] = None
        self._egress_dir: Optional[Path] = None
        self._egress_proxy_sock: Optional[Path] = None
        self._egress_embed_sock: Optional[Path] = None
        self._egress_embed_port: Optional[int] = None
        # In-sandbox loopback port the bridge sidecar listens on for the proxy.
        self._egress_proxy_port = 9080

        # MCP relay state (sandbox=True). Started lazily on first act() — keeps
        # the MCP server (and thus search_db / lancedb / embedding_model) on
        # the host so the sandboxed harness can't bypass date-capping by
        # querying the index directly. The harness reaches MCP via a socat
        # stdio bridge to a per-agent unix socket.
        self._mcp_relay_proc: Optional[subprocess.Popen] = None
        self._mcp_relay_dir: Optional[Path] = None
        self._mcp_relay_sock: Optional[Path] = None
        self._mcp_bridge_wrapper: Optional[Path] = None

        # prime_agent backend: the MCP server speaks HTTP on a loopback port
        # instead of stdio. Under network_isolation the sandbox has its own
        # netns, so mcp_http.sock bridges the two loopbacks at the same port.
        self._mcp_http_port: Optional[int] = None
        self._mcp_http_sock: Optional[Path] = None
        self._mcp_http_bridge_proc: Optional[subprocess.Popen] = None

        if self.config.harness_backend not in BACKENDS:
            raise ValueError(
                f"harness_backend must be one of {sorted(BACKENDS)} "
                f"(got {self.config.harness_backend!r})."
            )
        self.backend = BACKENDS[self.config.harness_backend](self)
        if self.config.dsh_persistent and self.config.harness_backend != "dsh":
            raise ValueError("dsh_persistent=True requires harness_backend='dsh'.")
        if self.config.dsh_persistent and self.config.prompt_mode != "default":
            raise ValueError(
                "dsh_persistent=True supports prompt_mode='default' only; "
                f"got {self.config.prompt_mode!r}."
            )
        if self.config.network_isolation and not self.config.sandbox:
            raise ValueError("network_isolation=True requires sandbox=True.")
        if self.config.sandbox_proc_mode not in {"new", "host_ro"}:
            raise ValueError(
                "sandbox_proc_mode must be 'new' or 'host_ro' "
                f"(got {self.config.sandbox_proc_mode!r})."
            )

        # Full task prompt for the fresh-session modes, set per day by
        # _build_active_memory_prompt and per question by the warmup.
        self._initial_prompt_override: Optional[str] = None

        if self.config.prompt_mode not in ("default", "no_memory", "max_search", *FULL_PROMPT_MODES):
            raise ValueError(
                f"Unknown prompt_mode={self.config.prompt_mode!r}; "
                "expected 'default', 'no_memory', 'max_search', 'active_memory', 'warmup', 'static_search', or 'active_memory2'."
            )
        if self.config.prompt_mode in FULL_PROMPT_MODES and not self.backend.fresh_session_modes:
            fresh = sorted(name for name, b in BACKENDS.items() if b.fresh_session_modes)
            raise ValueError(
                f"prompt_mode={self.config.prompt_mode!r} requires harness_backend in "
                f"{fresh} (got {self.config.harness_backend!r})."
            )
        self._feedback_handler = None
        if self.config.prompt_mode in ("active_memory", "active_memory2"):
            # Stateful feedback aggregator (shared across days, dedups on qid).
            from futuresim_agents.basicAgent.feedback import FeedbackHandler
            self._feedback_handler = FeedbackHandler(self.agent_id)
        self.warmed_up = False

        if self.config.handholding_version is None:
            # Per-model default. deepseek/qwen/glm need the v3 nudges (TW-update
            # reminder + imminent-resolution callout) to keep submitting; without
            # them they drift into "no new evidence, skip" silence (e.g. glm-5.1
            # only submitted on 33/95 days under v1). Other models keep v1.
            model_lc = (self.config.model or "").lower()
            if any(fam in model_lc for fam in ("deepseek", "qwen", "glm")):
                self.config.handholding_version = "v3"
            else:
                self.config.handholding_version = "v1"
        if self.config.handholding_version not in ("v1", "v2", "v3"):
            raise ValueError(
                f"Unknown handholding_version={self.config.handholding_version!r}; "
                "expected one of 'v1', 'v2', 'v3'."
            )
        # Active memory's prompt builder hardcodes the maximal-handholding
        # shared sections (TW nudge + imminent reminder). Force the field to
        # v3 so the runtime stays consistent everywhere it's read (mcp server,
        # logs, build_system_prompt fallbacks, future audits).
        if (
            self.config.prompt_mode in ("active_memory", "active_memory2")
            and self.config.handholding_version != "v3"
        ):
            print(
                f"[minimalHarness] prompt_mode={self.config.prompt_mode!r} coerces "
                f"handholding_version {self.config.handholding_version!r} -> 'v3'."
            )
            self.config.handholding_version = "v3"

    def article_workspace_config(self) -> Dict[str, Any]:
        """Describe this agent's article workspace for environment-owned staging."""
        if not self.config.stage_articles:
            return {}
        return {
            "articles_base": str(self.articles_base) if self.articles_base else "",
            "articles_dir": str(self.workspace / "articles"),
            "mode": "hardlink" if self.config.sandbox else "symlink",
            "search_cutoff_days": self.config.search_cutoff_days,
            "freeze_after_start": self.config.freeze_search_after_start,
            "start_date": self.config.start_date,
        }

    # ── BaseAgent contract ─────────────────────────────────────────────

    def act(
        self,
        doc_interface: Any,
        forecast_interface: Any,
        current_date: date,
    ) -> List[Dict[str, Any]]:
        self._previous_date, self._current_date = self._current_date, current_date

        if (
            self.config.prompt_mode in {"warmup", "static_search"}
            and self.warmed_up
            and self.config.start_date == current_date
        ):
            print(f"[{self.agent_id}] Skipping standard act() on Day 0 (Warmup already completed).")
            forecast_interface.next_day()
            return []

        # Internal dirs (driver/MCP coordination — harness doesn't see these).
        signal_dir = self._internal_dir / "signals"
        signal_dir.mkdir(parents=True, exist_ok=True)
        # The MCP server's submissions backup covers a single day; a day re-run
        # after a resume starts without it.
        for old in signal_dir.glob("submissions_*.json"):
            old.unlink(missing_ok=True)

        # Workspace dirs (harness' working directory — only what the harness needs).
        (self.workspace / "memory").mkdir(parents=True, exist_ok=True)
        articles_dir = self.workspace / "articles"
        if self.config.stage_articles:
            # The env stages date-visible files here in begin_day.
            articles_dir.mkdir(parents=True, exist_ok=True)
        elif articles_dir.is_symlink() or articles_dir.is_file():
            # A resumed run may contain files staged before search-only mode was
            # enabled. Remove only this run-local view; never touch articles_base.
            articles_dir.unlink()
        elif articles_dir.exists():
            shutil.rmtree(articles_dir)

        # 0. Bootstrap from fixedWarmup only on the true first sim day.
        # Env-level resumes may start mid-run with copied memory already present.
        if (
            self.config.bootstrap_dir
            and not self._bootstrap_applied
            and (self.config.start_date is None or current_date == self.config.start_date)
        ):
            self._apply_bootstrap(forecast_interface, current_date)
            self._bootstrap_applied = True

        # 1. Write state.json for MCP server to read.
        search_current_date = (
            self.config.start_date
            if self.config.freeze_search_after_start
            else None
        )
        self._write_state(
            forecast_interface,
            current_date,
            search_current_date=search_current_date,
        )

        # 2. chmod market.csv read-only so the harness can't corrupt it.
        self._protect_market_csv(forecast_interface)

        # 3. If network_isolation is on, ensure the host-side egress proxy is
        # running before we spawn (or re-spawn) the harness. Idempotent.
        if self.config.network_isolation:
            self._start_egress_proxy()

        # 3c. If sandboxed, start the host-side MCP relay so search_db and
        # the embedding model stay out of the sandbox. The harness reaches
        # MCP only via the bind-mounted unix socket. Idempotent.
        # An HTTP-MCP backend (prime_agent) always needs the relay: it has no
        # stdio MCP path, so the server runs over HTTP even unsandboxed.
        if self.config.sandbox or self.backend.mcp_over_http:
            self._start_mcp_relay()

        # Backends whose CLI exits after each day (codex, muse, prime_agent,
        # non-persistent dsh) are relaunched every day, with a fresh MCP server.
        # claude_code, opencode, agy and dsh_persistent keep one long-lived
        # process whose next_day blocks until the continue signal below. In
        # active_memory{,2} and no_memory modes the fresh-session backends also
        # relaunch per day so each day starts with a fresh conversation:
        # active_memory bridges state through structured memory files,
        # active_memory2 through MCP memory tools backed by the same files, and
        # no_memory has no bridge.
        respawn_per_day = self.backend.returns_immediately or (
            self.backend.fresh_session_modes
            and self.config.prompt_mode in ("active_memory", "active_memory2", "no_memory")
        )

        if not self._started or respawn_per_day:
            if respawn_per_day and self._started:
                # Reap the previous day's harness if still alive (should have
                # exited after writing next_day, but be defensive). Signal the
                # whole group, not just the tracked process: the CLI is not
                # necessarily the process holding day-scoped resources (for
                # prime_agent it is not the session-lease owner), so killing it
                # alone leaves those behind — the same reason
                # _wait_for_next_day's drain path uses the group.
                if self._harness_proc and self._harness_proc.poll() is None:
                    self._terminate_harness_group()
                # Clear stale next_day signals so _wait_for_next_day blocks
                # until the freshly-spawned harness writes a new one.
                signal_dir = self._internal_dir / "signals"
                signal_dir.mkdir(parents=True, exist_ok=True)
                for old in signal_dir.glob("next_day_*.json"):
                    old.unlink(missing_ok=True)

            if self.config.prompt_mode in ("active_memory", "active_memory2"):
                # active_memory{,2} mode replaces AGENTS.md + 2-line per-day prompt
                # with a full daily user prompt (mirroring AllQAgent). Skip the
                # system_prompt.md write entirely.
                self._build_active_memory_prompt(forecast_interface, current_date)
            else:
                self._write_system_prompt(forecast_interface)
            self.backend.start()
            self._started = True
        else:
            # Subsequent days for persistent backends — unblock the MCP
            # server's next_day poll.
            self._write_continue_signal(current_date)

        # 4. Wait for the harness to call next_day (MCP server writes signal).
        predictions = self._wait_for_next_day(current_date)

        # Copy transcripts kept on node-local scratch into the run dir.
        self.backend.after_day()

        # 5. Submit predictions to the environment.
        actions: List[Dict[str, Any]] = []
        for pred in predictions:
            try:
                forecast_interface.submit_prediction(PredictionSubmission(
                    question_id=pred["question_id"],
                    outcomes=pred["outcomes"],
                ))
                actions.append(pred)
            except Exception as e:
                logger.warning("Failed to submit prediction %s: %s", pred, e)

        # 6. Restore market.csv write permission so the env can overwrite next day.
        self._unprotect_market_csv()

        # 7. Signal day complete.
        forecast_interface.next_day()
        return actions

    # ── state / config writers ─────────────────────────────────────────

    @staticmethod
    def _to_iso(d) -> str:
        """Convert a date, datetime, or string to ISO date string."""
        if d is None:
            return ""
        if hasattr(d, "isoformat"):
            return d.isoformat()
        return str(d)

    def _write_state(
        self,
        forecast_interface: Any,
        current_date: date,
        questions_override: Optional[List[Any]] = None,
        search_current_date: Optional[date] = None,
    ) -> None:
        """Serialize simulation state for the MCP server."""
        questions = []
        visible_questions = (
            questions_override
            if questions_override is not None
            else forecast_interface.list_questions()
        )
        for q in visible_questions:
            questions.append({
                "qid": q.qid,
                "title": q.title,
                "background": q.background,
                "resolution_criteria": q.resolution_criteria,
                "answer_type": q.answer_type,
                "resolution_date": str(q.resolution_date) if q.resolution_date else None,
                "options": q.options,
            })

        # Include agent's prediction distributions so the MCP server can show
        # the full distribution in resolution feedback (matching BasicAgent).
        agent_predictions = {}
        get_preds = getattr(forecast_interface, "get_agent_predictions", None)
        if callable(get_preds):
            try:
                raw = get_preds(self.agent_id) or {}
                for qid, record in raw.items():
                    if isinstance(record, dict) and record.get("outcomes"):
                        agent_predictions[qid] = record["outcomes"]
            except Exception:
                pass

        # Count total active predictions.
        total_predictions = len(agent_predictions)

        state = {
            "current_date": current_date.isoformat(),
            "search_current_date": (
                self._to_iso(search_current_date)
                if search_current_date is not None
                else current_date.isoformat()
            ),
            "start_date": self._to_iso(self.config.start_date or current_date),
            "end_date": self._to_iso(self.config.end_date or current_date),
            # The per-agent copy the model reads (_protect_market_csv), not the
            # env's shared file, whose path names the run dir.
            "market_csv": self._sandbox_path(self.workspace / "market.csv"),
            "search_db": self.config.search_db,
            "search_backend": self.config.search_backend,
            "openreward_search_url": self.config.openreward_search_url,
            "openreward_fetch_url": self.config.openreward_fetch_url,
            "embedding_model": self.config.embedding_model,
            "search_type": self.config.search_type,
            "search_cutoff_days": self.config.search_cutoff_days,
            "stage_articles": self.config.stage_articles,
            "timeout_seconds": self.config.timeout_seconds,
            "questions": questions,
            "resolution_events": forecast_interface.resolution_events,
            "agent_predictions": agent_predictions,
            "total_predictions": total_predictions,
            "prompt_mode": self.config.prompt_mode,
            "submit_ends_session": self.config.prompt_mode in {"warmup", "static_search"},
            "next_day_returns_immediately": self.backend.returns_immediately,
            "max_outcomes_per_question": int(self.config.max_outcomes_per_question),
        }
        state_path = self._internal_dir / "state.json"
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2, default=str)

    def _next_day_suffix(self) -> str:
        """v2/v3 day-advance reminders + results recap for the respawn-per-day backends.

        Backends that block inside next_day() receive these as that call's
        return value. codex, muse, prime_agent, and default (fresh-per-day)
        dsh return early and are respawned, so nothing ever reads them out of the
        MCP server — the text has to ride along in the new day's prompt instead.
        Reads back the state.json this driver just wrote so the question list
        matches exactly what the agent will see.
        """
        state_path = self._internal_dir / "state.json"
        if not state_path.exists():
            return ""
        state = json.loads(state_path.read_text())
        parts = build_handholding_reminders(
            self.config.handholding_version,
            state.get("questions", []),
            self._current_date,
        )
        label = (
            f"{self._previous_date} -> {self._current_date}"
            if self._previous_date else str(self._current_date)
        )
        recap = build_feedback_recap(state, self._feedback_cumulative, label, mutate=True)
        return ("\n\n" + "\n".join(parts) if parts else "") + ("\n\n" + recap if recap else "")

    # ── signal coordination ────────────────────────────────────────────

    def _wait_for_next_day(self, current_date: date) -> List[Dict[str, Any]]:
        """Poll for the MCP server's next_day signal, then return predictions.

        The signal file is the authoritative snapshot from _today_predictions
        at the moment next_day was called. A day that ends without one (the
        harness died or timed out) records the MCP server's submissions backup.
        """
        signal_path = self._internal_dir / "signals" / f"next_day_{current_date.isoformat()}.json"
        backup_path = self._internal_dir / "signals" / f"submissions_{current_date.isoformat()}.json"
        poll_interval = 1.0
        timeout = self.config.timeout_seconds
        start = time.time()

        MAX_RESUMES_PER_DAY = 3

        while not signal_path.exists():
            # Check if harness process died.
            if self._harness_proc and self._harness_proc.poll() is not None:
                if self.config.dsh_persistent:
                    terminal_date = self.config.end_date
                    if isinstance(terminal_date, str):
                        terminal_date = date.fromisoformat(terminal_date)
                    if (
                        self._harness_proc.returncode == 0
                        and terminal_date is not None
                        and current_date >= terminal_date
                    ):
                        logger.warning(
                            "Persistent dsh exited cleanly on terminal day %s "
                            "without a final next_day signal; recording the "
                            "forecasts it submitted.",
                            current_date,
                        )
                        return self._read_predictions(backup_path)
                    raise RuntimeError(
                        "Persistent dsh exited before signaling next_day on "
                        f"{current_date} (rc={self._harness_proc.returncode}); "
                        "headless sessions cannot be resumed without changing "
                        "the experiment's single-session semantics."
                    )
                attempts = self._resume_attempts.get(current_date, 0)
                if attempts < MAX_RESUMES_PER_DAY and self.backend.resume(current_date):
                    self._resume_attempts[current_date] = attempts + 1
                    continue
                logger.error(
                    "%s exited with code %d before signaling next_day "
                    "(resume attempts=%d); recording the forecasts it submitted",
                    self.backend.name, self._harness_proc.returncode, attempts,
                )
                return self._read_predictions(backup_path)
            if time.time() - start > timeout:
                if self.config.dsh_persistent:
                    raise TimeoutError(
                        "Persistent dsh timed out before signaling next_day on "
                        f"{current_date}; refusing to advance with a missing day."
                    )
                logger.error(
                    "Timeout waiting for next_day signal on %s; recording the "
                    "forecasts submitted so far", current_date,
                )
                return self._read_predictions(backup_path)
            time.sleep(poll_interval)

        # Backends that exit after next_day get a short drain so the day's
        # session/transcript files are fully written before the next launch.
        if (
            self.backend.returns_immediately
            and self._harness_proc
            and self._harness_proc.poll() is None
        ):
            drain_timeout = min(30.0, max(0.0, timeout - (time.time() - start)))
            try:
                self._harness_proc.wait(timeout=drain_timeout)
            except subprocess.TimeoutExpired:
                # The day is already over — the signal holds its predictions —
                # so a straggler has no work left to do, and for prime_agent it
                # is harmful: whatever still runs keeps its session lease and
                # its sandbox kernel, which the next day's launch then fights over.
                #
                # Signal the whole process group, not just the process we
                # spawned: prime-agent's CLI is not the session owner, and
                # killing the CLI alone leaves the owner running (which is how
                # run 17440720 wedged on 2026-03-31 even after the CLI died).
                # The group exists because the backends are launched with
                # start_new_session=True.
                logger.warning(
                    "%s did not exit within %.1fs after next_day signal on %s; "
                    "terminating its process group and reading the next_day "
                    "signal anyway",
                    self.backend.name,
                    drain_timeout,
                    current_date,
                )
                self._terminate_harness_group()
        return self._read_predictions(signal_path)

    @staticmethod
    def _read_predictions(path: Path) -> List[Dict[str, Any]]:
        """Predictions from a next_day signal or submissions backup ([] if absent)."""
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read %s: %s", path.name, exc)
            return []
        preds = data.get("predictions", [])
        if not isinstance(preds, list):
            return []
        for p in preds:
            if isinstance(p, dict) and "qid" in p and "question_id" not in p:
                p["question_id"] = p["qid"]
        return [p for p in preds if isinstance(p, dict)]

    def _terminate_harness_group(self) -> None:
        """SIGTERM then SIGKILL the harness's whole process group.

        Deliberately does NOT touch prime-agent's session leases: prime-agent
        already reclaims a lease whose owner is gone (it checks the recorded pid
        with kill(pid, 0) and matches /proc/<pid>/stat start-time before
        honoring it). Deleting the lock ourselves would only ever remove one a
        *live* owner still holds — which is the unsafe direction, since the
        lease is what stops two processes writing the same session file.
        """
        pgid = os.getpgid(self._harness_proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            self._harness_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            self._harness_proc.wait(timeout=10)
        # The tracked child is reaped, but group members it left behind are not.
        # A second SIGKILL to the group clears them; ESRCH means it is empty.
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _write_continue_signal(self, current_date: date) -> None:
        """Tell the MCP server's next_day poll that a new day is ready."""
        signal_dir = self._internal_dir / "signals"
        # Clean up old signals to avoid confusion.
        for old in signal_dir.glob("continue_*.json"):
            old.unlink(missing_ok=True)
        for old in signal_dir.glob("next_day_*.json"):
            old.unlink(missing_ok=True)

        signal_path = signal_dir / f"continue_{current_date.isoformat()}.json"
        # Write then rename. The MCP server polls continue_*.json every 0.5s, and
        # a plain open("w") let it read the file while still empty: next_day
        # errored without reloading state, so the next day's submissions were
        # filed under the old date and dropped (13 of 36 Q3v8 Claude Code runs).
        # The .tmp name doesn't match the server's glob.
        tmp_path = signal_path.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump({"status": "day_advanced", "date": current_date.isoformat()}, f)
        os.replace(tmp_path, signal_path)

    def signal_complete(self) -> None:
        """Write a simulation_complete continue signal so the MCP server's
        next_day poll unblocks and tells the harness the sim is over."""
        if not self._started:
            return
        signal_dir = self._internal_dir / "signals"
        signal_dir.mkdir(parents=True, exist_ok=True)
        # Clean old signals.
        for old in signal_dir.glob("continue_*.json"):
            old.unlink(missing_ok=True)
        for old in signal_dir.glob("next_day_*.json"):
            old.unlink(missing_ok=True)
        # Write a terminal state.json so the MCP server can read it.
        end_state = {
            "current_date": self._to_iso(self._current_date or date.today()),
            "start_date": self._to_iso(self.config.start_date or date.today()),
            "end_date": self._to_iso(self.config.end_date or date.today()),
            "stage_articles": self.config.stage_articles,
            "questions": [],
            "resolution_events": [],
        }
        with open(self._internal_dir / "state.json", "w") as f:
            json.dump(end_state, f, default=str)
        cur = self._to_iso(self._current_date or date.today())
        signal_path = signal_dir / f"continue_{cur}.json"
        # Write then rename, as in _write_continue_signal.
        tmp_path = signal_path.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump({"status": "simulation_complete", "date": cur}, f)
        os.replace(tmp_path, signal_path)

    # ── cleanup ────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        """Signal simulation complete and terminate the harness process."""
        self.signal_complete()
        if self._harness_proc and self._harness_proc.poll() is None:
            logger.info(
                "Terminating %s process (pid=%d)",
                self.backend.name, self._harness_proc.pid,
            )
            self._harness_proc.terminate()
            try:
                self._harness_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._harness_proc.kill()

        self._stop_egress_proxy()
        self._stop_mcp_relay()

        for f in (self._stdout_log, self._stderr_log):
            if f and not f.closed:
                f.close()

    def __del__(self):
        self.cleanup()
