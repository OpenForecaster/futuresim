"""
MCP server for MinimalHarnessAgent backends.

Provides core forecast tools (search_news, submit_forecasts, next_day) plus
optional active_memory2 memory tools. Communicates with the driver via
file-based signals.

IMPORTANT: All heavy imports (lancedb, pandas, torch, etc.) are deferred to
first use. The MCP handshake must complete quickly or the CLI backend may give
up before tools are available.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP


# ── helpers ────────────────────────────────────────────────────────────

def _read_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _write_json(path: Path, data: dict) -> None:
    # Write-then-rename: the driver reads a signal as soon as it exists, and the
    # next_day signal and the submissions backup are its only records of the
    # day's predictions.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=str))
    tmp.replace(path)


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%d").date()


# ── server ─────────────────────────────────────────────────────────────

def _current_submission_snapshot() -> list:
    by_qid = {}
    for pred in _today_predictions:
        qid = pred.get("question_id", pred.get("qid", ""))
        if qid:
            by_qid[str(qid)] = pred
    return list(by_qid.values())


# ── server ─────────────────────────────────────────────────────────────

mcp = FastMCP("futuresim")

# Global state — set in main(), lazily initialized on first tool call.
_state: dict = {}
_workspace: Path = Path(".")     # CLI workspace (market.csv, articles/, memory/)
_internal_dir: Path = Path(".")  # Driver coordination (state.json, signals/)
_search_handler = None       # Set by _ensure_search()
_search_tool = None           # Set by _ensure_search()
_today_predictions: list = []
_state_mtime: float = 0.0    # state.json mtime at last load; see _reload_state_if_new_day
_search_cutoff_days: int = 0
_search_initialized: bool = False
_cli_args = None              # Parsed CLI args, used by _ensure_search()
_max_exa_searches: Optional[int] = None  # Run-wide search_news budget; None = unlimited
# Handholding version controls how much "stay-on-it" guidance next_day appends.
# - "v1": minimal (no extra reminders)
# - "v2": adds "questions still active, revise stale forecasts" message
# - "v3": v2 + "questions resolving tomorrow" reminder
# Default "v1" matches state before commit dadfc2f.
_handholding_version: str = "v1"
_HANDHOLDING_VERSIONS = ("v1", "v2", "v3")

# active_memory2 mode: server-side memory store. Lazily instantiated on first
# memory tool call or next_day, then persisted read-only for that session date.
_memory_tools_enabled: bool = False
_agent_id: str = "agent"
_active_memory = None  # type: ignore[assignment]
_memory_phase_active: bool = False
_session_touched_qids: set[str] = set()
_session_forecast_qids: set[str] = set()

# Cumulative scoring tracker (mirrors BasicAgent's FeedbackHandler); filled by
# prompt.build_feedback_recap.
_cumulative: dict = {}


def _reload_state() -> None:
    """Re-read state.json from internal dir and update search handler date."""
    global _state, _today_predictions, _session_touched_qids, _session_forecast_qids
    global _state_mtime
    _state = _read_json(_internal_dir / "state.json")
    _state_mtime = (_internal_dir / "state.json").stat().st_mtime
    # A server restarted mid-day (harness relaunch or resume) picks up the
    # day's earlier submissions from the backup submit_forecasts writes.
    backup = _internal_dir / "signals" / f"submissions_{_state.get('current_date')}.json"
    _today_predictions = _read_json(backup)["predictions"] if backup.exists() else []
    _session_touched_qids = set()
    _session_forecast_qids = set()
    if _search_handler is not None:
        search_date = _state.get("search_current_date") or _state["current_date"]
        _search_handler.set_date(_parse_date(search_date))


def _reload_state_if_new_day() -> None:
    """Pick up the driver's per-day state.json rewrite.

    Only for the respawn-per-day backends. prime_agent talks to a single
    long-lived http server, so without this it serves day-1 state for the whole
    run — writing signals/ under the first day's date, where
    the driver never looks again, and rejecting questions that opened later.
    (codex respawns the server itself each day, so this is a no-op there.)

    Backends that block inside next_day() must NOT reload here: their driver
    writes the new state.json while that call is still parked, and the correct
    synchronization point is the continue signal it is waiting on.
    """
    global _state_mtime
    if not _state.get("next_day_returns_immediately"):
        return
    state_path = _internal_dir / "state.json"
    if not state_path.exists():
        return
    mtime = state_path.stat().st_mtime
    if mtime == _state_mtime:
        return
    _state_mtime = mtime
    if _read_json(state_path).get("current_date") != _state.get("current_date"):
        _reload_state()


def _build_new_articles_message(previous_date: Optional[date], current_date: Optional[date]) -> str:
    """Match BasicAgent's article-count wording when search can provide a count."""
    stage_articles = bool(_state.get("stage_articles", True))
    if previous_date is None or current_date is None:
        if stage_articles:
            return "New articles are available in articles/ or via the search_news MCP tool."
        return "New evidence is available only via the search_news MCP tool; no local article files are staged."

    search_date = _parse_date(_state.get("search_current_date")) or current_date
    max_date = search_date - timedelta(days=_search_cutoff_days)
    if search_date < current_date or previous_date > max_date:
        access = "search_news and articles/ remain" if stage_articles else "search_news remains"
        return (
            f"No new articles are available beyond the current search date "
            f"{max_date.isoformat()}; {access} capped there."
        )

    with contextlib.redirect_stdout(sys.stderr):
        _ensure_search()
    if _search_handler is not None and _search_handler.is_available:
        with contextlib.redirect_stdout(sys.stderr):
            count = _search_handler.count_articles(
                min_date=previous_date,
                max_date=max_date,
            )
        if count is not None:
            local_note = (
                " New date directories are also now present in articles/."
                if stage_articles
                else " No local article files are staged."
            )
            return (
                f"{count:,} new articles have been published since your last update "
                f"and are available via the search_news tool.{local_note}"
            )

    if stage_articles:
        return (
            f"New articles are available for {current_date.isoformat()} in articles/ "
            "or via the search_news tool."
        )
    return (
        f"New evidence for {current_date.isoformat()} is available only via the "
        "search_news tool; no local article files are staged."
    )


def _ensure_search() -> None:
    """Lazily initialize the search backend on first use.

    This keeps the heavy imports (lancedb, sentence-transformers, etc.) out of
    the startup path so the MCP handshake completes quickly.
    """
    global _search_initialized, _search_handler, _search_tool

    if _search_initialized:
        return
    _search_initialized = True

    args = _cli_args
    if args is None:
        return

    # Add repo root to path (may not have been done if --repo-root was given).
    if args.repo_root and args.repo_root not in sys.path:
        sys.path.insert(0, args.repo_root)

    search_db = args.search_db or os.environ.get("FSIM_SEARCH_DB", _state.get("search_db", ""))
    search_backend = str(
        args.search_backend
        or os.environ.get("FSIM_SEARCH_BACKEND", "")
        or _state.get("search_backend", "")
        or ""
    ).strip().lower()
    if not search_backend and str(search_db).strip().lower() == "brave":
        search_backend = "brave"
    embedding_model_path = args.embedding_model or os.environ.get("FSIM_EMBEDDING_MODEL", _state.get("embedding_model", ""))

    from futuresim_agents.search_tools.handler import SearchHandler

    if search_backend == "openreward":
        from futuresim_agents.search_tools.openreward import OpenRewardSearchTool

        _search_tool = OpenRewardSearchTool.from_env(
            search_url=(
                args.openreward_search_url
                or os.environ.get("FSIM_OPENREWARD_SEARCH_URL", "")
                or _state.get("openreward_search_url", "")
                or "https://search.openreward.ai/search"
            ),
            fetch_url=(
                args.openreward_fetch_url
                or os.environ.get("FSIM_OPENREWARD_FETCH_URL", "")
                or _state.get("openreward_fetch_url", "")
                or "https://search.openreward.ai/fetch"
            ),
        )
    elif search_backend == "brave":
        from futuresim_agents.search_tools.brave import BraveSearchTool

        _search_tool = BraveSearchTool()
    elif search_backend == "exa":
        from futuresim_agents.search_tools.exa import ExaSearchTool

        _search_tool = ExaSearchTool()
    elif search_backend == "perplexity":
        from futuresim_agents.search_tools.perplexity import PerplexitySearchTool

        _search_tool = PerplexitySearchTool()
    elif search_backend == "parallel":
        from futuresim_agents.search_tools.parallel import ParallelSearchTool

        _search_tool = ParallelSearchTool()
    else:
        if not search_db or not os.path.exists(search_db):
            return

        from futuresim_agents.search_tools.lancedb.store import LanceDBSearchTool

        embedding_model = None
        if args.embedding_server_url:
            embedding_model = _VLLMEmbeddingClient(args.embedding_server_url, embedding_model_path)

        _search_tool = LanceDBSearchTool(
            search_db,
            embedding_model=embedding_model,
            model_path=embedding_model_path if not embedding_model else None,
        )
    _search_handler = SearchHandler(
        search_tool=_search_tool,
        search_cutoff_days=_search_cutoff_days,
    )
    search_date = _state.get("search_current_date") or _state["current_date"]
    _search_handler.set_date(_parse_date(search_date))


# ── embedding client ───────────────────────────────────────────────────

class _EmbeddingOutput:
    """Mimics vLLM EmbeddingRequestOutput for LanceDBSearchTool compatibility."""
    def __init__(self, embedding):
        self.outputs = type("obj", (), {"embedding": embedding})()


class _VLLMEmbeddingClient:
    """Lightweight client that connects to an already-running vLLM embedding server."""

    def __init__(self, server_url: str, model_name: str = ""):
        self._url = server_url.rstrip("/")
        if self._url.endswith("/v1"):
            self._url = self._url[:-3].rstrip("/")
        self._model = model_name

    def embed(self, texts: list, use_tqdm: bool = False) -> list:
        import urllib.request
        import json as _json
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        payload = _json.dumps({"input": texts, "model": self._model}).encode()
        req = urllib.request.Request(
            f"{self._url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=30) as resp:
            data = _json.loads(resp.read())
        return [_EmbeddingOutput(item["embedding"]) for item in data["data"]]


# ── active_memory2 helpers ─────────────────────────────────────────────

def _ensure_active_memory():
    """Lazy-init the server-side ActiveMemory and load the prior day's snapshot.

    Called from every memory tool and from next_day before saving. Returns the
    instance, or None when memory tools aren't enabled.
    """
    global _active_memory
    if not _memory_tools_enabled:
        return None
    if _active_memory is not None:
        return _active_memory

    from futuresim_agents.utils.memory import ActiveMemory

    _active_memory = ActiveMemory(_agent_id, memory_dir=str(_workspace), max_entries=500)
    cur = _parse_date(_state.get("current_date"))
    if cur is not None:
        _active_memory.set_date(cur)
    return _active_memory


def _save_active_memory_for_today() -> None:
    """Persist mem.csv + meta.yaml for the current sim date and chmod read-only.

    No-op when memory tools are disabled.
    Files are written to workspace/memory/{current_date}/{mem.csv,meta.yaml};
    after writing, both files are chmod'd to 0o444 and the date directory to
    0o555 so the harness physically can't overwrite or delete the snapshot.
    """
    am = _ensure_active_memory()
    if am is None:
        return
    cur = _parse_date(_state.get("current_date"))
    if cur is None:
        return
    am.save(cur)
    date_dir = Path(_workspace) / "memory" / str(cur)
    if not date_dir.exists():
        return
    for fname in ("mem.csv", "meta.yaml"):
        f = date_dir / fname
        if f.exists():
            try:
                os.chmod(f, 0o444)
            except OSError:
                pass
    try:
        os.chmod(date_dir, 0o555)
    except OSError:
        pass


def _charge_search(delta: int) -> Optional[int]:
    """Add `delta` to today's count in internal_dir/search_usage.json and return the run total.

    Returns None, and changes nothing, when charging one more search would go
    past `_max_exa_searches`. The counts live in a file because the sandbox
    relay forks a fresh server per harness launch, and the file is keyed by sim
    date so --restart_from can keep the days before the restart day. The lock
    is node-local because Lustre run dirs have no flock; every MCP server of a
    run sits on the driver's node.
    """
    path = _internal_dir / "search_usage.json"
    lock_name = f"fsim_search_usage_{hashlib.sha1(str(path).encode()).hexdigest()[:12]}.lock"
    with open(Path(tempfile.gettempdir()) / lock_name, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        usage = _read_json(path) if path.exists() else {}
        total = sum(usage.values())
        if delta > 0 and total >= _max_exa_searches:
            return None
        day = _state["current_date"]
        usage[day] = usage.get(day, 0) + delta
        tmp = path.with_suffix(".tmp")
        _write_json(tmp, usage)
        os.replace(tmp, path)  # never leave a half-written file behind
        return total + delta


# ── tools ──────────────────────────────────────────────────────────────

@mcp.tool()
def search_news(
    query: str,
    max_results: int = 5,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> str:
    """Search news articles (semantic + keyword hybrid). Results are date-capped to the current simulation date.

    Args:
        query: Search query string.
        max_results: Maximum number of article chunks to return (default 5, max 10).
        from_date: Optional earliest article date (YYYY-MM-DD).
        to_date: Optional latest article date (YYYY-MM-DD). Capped to sim date.
    """
    _reload_state_if_new_day()
    with contextlib.redirect_stdout(sys.stderr):
        _ensure_search()

    if _search_handler is None or not _search_handler.is_available:
        return "Search is not available for this simulation run."

    max_results = min(max_results, 10)
    search_type = _state.get("search_type", "hybrid")
    # Reserve a search before calling the backend so concurrent callers cannot
    # overshoot the budget; refund it if the backend returns an error.
    budget = _max_exa_searches
    if budget is not None:
        used = _charge_search(1)
        if used is None:
            return f"You have exhausted your search quota ({budget:,} searches)."
    with contextlib.redirect_stdout(sys.stderr):
        result_text, err = _search_handler.search(
            query,
            max_results=max_results,
            search_type=search_type,
            min_date=_parse_date(from_date),
            max_date=_parse_date(to_date),
        )
    if err:
        if budget is not None:
            _charge_search(-1)
        return f"Search error: {err}"
    result_text = result_text or "No articles found matching your query."
    if budget is not None:
        result_text += f"\n\nSearches remaining: {budget - used:,} of {budget:,}"
    return result_text


@mcp.tool()
def submit_forecasts(question_id: str, outcomes: dict[str, float]) -> str:
    """Submit a probabilistic prediction for a forecasting question.

    Args:
        question_id: The qid of the question to predict on.
        outcomes: A dict mapping outcome strings to probabilities, e.g. {"Yes": 0.7, "No": 0.3}. Must sum to <= 1.0.
    """
    _reload_state_if_new_day()
    if _memory_tools_enabled and _memory_phase_active:
        return (
            "Error: you are in the memory-update phase. Do not submit more forecasts now; "
            "update memory and call next_day() again to advance."
        )

    question_id = str(question_id).strip()
    active_qids = {
        str(q.get("qid"))
        for q in _state.get("questions", [])
        if isinstance(q, dict) and q.get("qid") is not None
    }
    if active_qids and question_id not in active_qids:
        return f"Error: question_id {question_id!r} is not an active question in market.csv."

    if not isinstance(outcomes, dict) or not outcomes:
        return "Error: outcomes must be a non-empty object mapping outcome names to probabilities."

    try:
        max_outcomes = int(_state.get("max_outcomes_per_question", 5) or 5)
    except (TypeError, ValueError):
        max_outcomes = 5
    if len(outcomes) > max_outcomes:
        return f"Error: {len(outcomes)} outcomes exceeds maximum of {max_outcomes} per question."

    normalized_outcomes = {}
    for outcome, prob in outcomes.items():
        try:
            value = float(prob)
        except (TypeError, ValueError):
            return f"Error: probability for {outcome!r} must be numeric."
        if value < 0 or value > 1:
            return f"Error: probability {value} for '{outcome}' is out of [0, 1] range."
        normalized_outcomes[str(outcome)] = value

    total = sum(normalized_outcomes.values())
    if total > 1.0 + 1e-6:
        return f"Error: probabilities sum to {total:.4f} which exceeds 1.0."

    pred = {"question_id": question_id, "outcomes": normalized_outcomes}
    _today_predictions.append(pred)
    _session_touched_qids.add(question_id)
    _session_forecast_qids.add(question_id)

    # Driver-side backup of the day's submissions, in signals/ outside the
    # workspace. A restarted server reloads it, and the driver records it if
    # the day ends without next_day.
    cur_date = _state["current_date"]
    signal_dir = _internal_dir / "signals"
    _write_json(signal_dir / f"submissions_{cur_date}.json", {
        "predictions": _current_submission_snapshot(),
        "date": cur_date,
    })

    if _state.get("submit_ends_session"):
        _write_json(signal_dir / f"next_day_{cur_date}.json", {
            "predictions": _current_submission_snapshot(),
            "date": cur_date,
            "reason": "submit_ends_session",
        })
        return f"Prediction recorded for question {question_id}: {normalized_outcomes}. Session complete."

    return f"Prediction recorded for question {question_id}: {normalized_outcomes}"


@mcp.tool()
def next_day() -> str:
    """Signal that you are done with the current day. Blocks until the simulation advances.

    Returns context for the new day: new date, resolution events, and whether the simulation is complete.
    You may call this after submitting forecasts, or with zero forecasts if you choose not to update today.
    """
    global _memory_phase_active
    _reload_state_if_new_day()
    cur_date = _state["current_date"]

    if _memory_tools_enabled and not _memory_phase_active:
        from futuresim_agents.minimalHarnessAgent.prompts.prompt import build_feedback_recap
        from futuresim_agents.minimalHarnessAgent.prompts.prompt_active_memory2 import (
            build_memory_update_prompt,
        )

        am = _ensure_active_memory()
        _memory_phase_active = True
        if am is None:
            return (
                "Entered memory-update phase. Use memory tools to update notes, then "
                "call next_day() again to advance."
            )
        return build_memory_update_prompt(
            current_date=_parse_date(cur_date) or date.today(),
            mem_summary=am.mem_summary(expanded_qids=_session_touched_qids),
            meta_index=am.get_index() or "",
            mem_count=am.mem_count,
            meta_count=am.entry_count,
            max_meta_entries=am._max_entries,
            resolution_recap=build_feedback_recap(_state, _cumulative, cur_date, mutate=False),
            touched_qids=sorted(_session_touched_qids),
        )

    # active_memory2: persist the day's mem.csv + meta.yaml (and chmod read-only)
    # before the driver advances. No-op when memory tools aren't enabled.
    _save_active_memory_for_today()

    signal_dir = _internal_dir / "signals"
    signal_dir.mkdir(parents=True, exist_ok=True)
    _write_json(signal_dir / f"next_day_{cur_date}.json", {
        "predictions": _current_submission_snapshot(),
        "date": cur_date,
    })

    if _state.get("next_day_returns_immediately"):
        return "Day complete. The simulator will advance after this session exits."

    # Poll for continue signal, consuming it so the next next_day call blocks.
    poll_interval = 0.5
    timeout = float(_state.get("timeout_seconds", 3600))
    start = time.time()
    while True:
        for p in signal_dir.glob("continue_*.json"):
            cont = _read_json(p)
            p.unlink(missing_ok=True)
            _reload_state()
            _memory_phase_active = False
            status = cont.get("status", "day_advanced")
            new_date = _state.get("current_date", "unknown")
            new_date_obj = _parse_date(new_date)

            response_parts = [
                f"Day advanced to {new_date}.",
                _build_new_articles_message(_parse_date(cur_date), new_date_obj),
            ]

            # Handholding: v2/v3 append a "still-active" reminder; v3 also
            # appends an "imminent (resolves-tomorrow)" reminder.
            from futuresim_agents.minimalHarnessAgent.prompts.prompt import (
                build_feedback_recap,
                build_handholding_reminders,
            )
            response_parts.extend(build_handholding_reminders(
                _handholding_version, _state.get("questions", []), new_date_obj,
            ))

            feedback_recap = build_feedback_recap(_state, _cumulative, f"{cur_date} -> {new_date}", mutate=True)
            if feedback_recap:
                response_parts.append("\n" + feedback_recap)

            if status == "simulation_complete":
                response_parts.append("\nSimulation is complete. No more days to process.")

            return "\n".join(response_parts)

        if time.time() - start > timeout:
            return "Error: timed out waiting for simulation to advance."
        time.sleep(poll_interval)


# ── active_memory2 memory tools ────────────────────────────────────────

def _register_memory_tools() -> None:
    """Register the 7 ActiveMemory MCP tools. Called from main() only when
    --enable-memory-tools is set, so the tool list stays minimal otherwise.

    Mirrors the chat-tool surface that AllQAgent uses with ActiveMemory:
      mem_add / mem_update / mem_delete           — per-question mem_df rows
      memory_retrieve / memory_new / memory_update / memory_delete — meta-insights
    All mutations stay in-memory until next_day, when the day's snapshot is
    written to workspace/memory/{date}/{mem.csv,meta.yaml} and chmod'd 0o444.
    """

    @mcp.tool()
    def mem_add(qid: str, question: str, memory: str, category: str = "") -> str:
        """Add or upsert a per-question memory entry in mem_df.

        Args:
            qid: Question ID.
            question: Short question title for context.
            memory: Reasoning, evidence, or prediction rationale (truncated to 1000 chars).
            category: Optional topic category (e.g. 'politics', 'sports').
        """
        am = _ensure_active_memory()
        if am is None:
            return "Error: memory tools are not enabled for this run."
        am.mem_add(qid=qid, question=question, memory=memory, category=category or "")
        _session_touched_qids.add(str(qid).strip())
        return f"mem_df row {qid!r}: added/updated."

    @mcp.tool()
    def mem_update(qid: str, memory: str, category: str = "") -> str:
        """Update an existing mem_df entry's memory (and optionally category).

        If the qid doesn't exist yet, this falls back to an add with an empty question.
        """
        am = _ensure_active_memory()
        if am is None:
            return "Error: memory tools are not enabled for this run."
        am.mem_update(qid=qid, memory=memory, category=(category or None))
        _session_touched_qids.add(str(qid).strip())
        return f"mem_df row {qid!r}: updated."

    @mcp.tool()
    def mem_delete(qid: str) -> str:
        """Delete a per-question mem_df entry by qid."""
        am = _ensure_active_memory()
        if am is None:
            return "Error: memory tools are not enabled for this run."
        _session_touched_qids.add(str(qid).strip())
        if am.mem_delete(qid):
            return f"mem_df row {qid!r}: deleted."
        return f"mem_df row {qid!r}: not found."

    @mcp.tool()
    def memory_retrieve(name: str) -> str:
        """Fetch the full content of a meta-insight entry by name."""
        am = _ensure_active_memory()
        if am is None:
            return "Error: memory tools are not enabled for this run."
        result = am.retrieve(name)
        if result is None:
            return f"Meta-insight {name!r}: not found."
        return result

    @mcp.tool()
    def memory_new(name: str, description: str, content: str) -> str:
        """Create a new meta-insight entry (cross-question lessons / patterns).

        Args:
            name: Short, lowercase-hyphenated name (primary key).
            description: One-line summary shown in the index.
            content: Full insight, reasoning chain, or pattern.
        """
        am = _ensure_active_memory()
        if am is None:
            return "Error: memory tools are not enabled for this run."
        try:
            stored = am.add_entry(name=name, description=description, content=content)
            return f"Meta-insight {stored!r}: created."
        except ValueError as e:
            return f"Error: {e}"

    @mcp.tool()
    def memory_update(name: str, description: str = "", content: str = "") -> str:
        """Update an existing meta-insight entry. Provide only the fields you want to change."""
        am = _ensure_active_memory()
        if am is None:
            return "Error: memory tools are not enabled for this run."
        kwargs = {}
        if description:
            kwargs["description"] = description
        if content:
            kwargs["content"] = content
        if not kwargs:
            return "Error: provide at least one of description or content."
        if not am.update_entry(name, **kwargs):
            return f"Meta-insight {name!r}: not found."
        return f"Meta-insight {name!r}: updated."

    @mcp.tool()
    def memory_delete(name: str) -> str:
        """Delete a meta-insight entry by name."""
        am = _ensure_active_memory()
        if am is None:
            return "Error: memory tools are not enabled for this run."
        if not am.delete_entry(name):
            return f"Meta-insight {name!r}: not found."
        return f"Meta-insight {name!r}: deleted."


# ── main ───────────────────────────────────────────────────────────────

def main():
    global _workspace, _internal_dir, _search_cutoff_days, _cli_args, _handholding_version
    global _memory_tools_enabled, _agent_id, _max_exa_searches

    parser = argparse.ArgumentParser(description="Forecast-sim MCP server")
    parser.add_argument("--config-file", default="",
                        help="JSON file containing MCP server CLI options.")
    parser.add_argument("--workspace", default="", help="Path to CLI workspace")
    parser.add_argument("--internal-dir", default="", help="Path to internal dir (state.json, signals/)")
    parser.add_argument("--repo-root", default="", help="Repo root to add to sys.path")
    parser.add_argument("--search-db", default="", help="Path to LanceDB search index, or 'brave'")
    parser.add_argument("--search-backend", default="", help="Search backend override: lancedb, openreward, brave, exa, perplexity or parallel")
    parser.add_argument("--embedding-model", default="", help="Path to embedding model")
    parser.add_argument("--openreward-search-url", default="", help="OpenReward search endpoint override")
    parser.add_argument("--openreward-fetch-url", default="", help="OpenReward fetch endpoint override")
    parser.add_argument("--embedding-server-url", default="",
                        help="URL of an already-running vLLM embedding server (e.g. http://127.0.0.1:8001)")
    parser.add_argument(
        "--handholding-version",
        choices=_HANDHOLDING_VERSIONS,
        default="v1",
        help="How much guidance next_day appends: v1 (minimal), v2 (adds still-active nudge), v3 (v2 + imminent reminder).",
    )
    parser.add_argument("--enabled-tools", default="",
                        help="Comma-separated MCP tools to expose. Empty exposes all tools.")
    parser.add_argument("--agent-id", default="agent",
                        help="Agent ID, used as the ActiveMemory owner label when --enable-memory-tools is set.")
    parser.add_argument("--enable-memory-tools", action="store_true",
                        help="Register MCP memory tools (mem_add/update/delete + memory_retrieve/new/update/delete) "
                             "for prompt_mode='active_memory2'. Persists workspace/memory/{date}/{mem.csv,meta.yaml} "
                             "on next_day and chmods the snapshot read-only.")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio",
                        help="MCP transport. stdio is the default (claude_code/opencode/codex spawn the "
                             "server as a child). streamable-http serves over HTTP for harnesses that only "
                             "accept remote MCP servers (prime_agent).")
    parser.add_argument("--http-port", type=int, default=0,
                        help="Port to bind when --transport streamable-http.")
    parser.add_argument("--max-exa-searches", type=int, default=None,
                        help="Cap on search_news calls the backend answers, over the whole run "
                             "(counted in <internal-dir>/search_usage.json). The driver passes it "
                             "only for search_backend=exa, perplexity or parallel; omitted means unlimited.")
    args = parser.parse_args()
    if args.config_file:
        config_path = Path(args.config_file)
        try:
            config_data = json.loads(config_path.read_text())
        except Exception as exc:
            parser.error(f"could not read --config-file {config_path}: {exc}")
        for key, value in config_data.items():
            if hasattr(args, key):
                setattr(args, key, value)
    if not args.workspace:
        parser.error("--workspace is required unless supplied by --config-file")
    _cli_args = args
    _max_exa_searches = args.max_exa_searches
    _handholding_version = args.handholding_version
    _memory_tools_enabled = args.enable_memory_tools
    _agent_id = args.agent_id

    # Only set repo-root on sys.path here (lightweight).
    # All heavy imports (lancedb etc.) are deferred to _ensure_search().
    if args.repo_root and args.repo_root not in sys.path:
        sys.path.insert(0, args.repo_root)

    _workspace = Path(args.workspace).resolve()
    # Internal dir for state.json and signals — defaults to workspace for backward compat.
    _internal_dir = Path(args.internal_dir).resolve() if args.internal_dir else _workspace
    _internal_dir.mkdir(parents=True, exist_ok=True)

    # Load state (lightweight — just reads a JSON file).
    _reload_state()
    _search_cutoff_days = _state.get("search_cutoff_days", 0)

    # Register the optional memory tools BEFORE mcp.run() so they appear in the
    # initial tool-list handshake.
    if _memory_tools_enabled:
        _register_memory_tools()

    enabled_tools = {name.strip() for name in args.enabled_tools.split(",") if name.strip()}
    if enabled_tools:
        for tool_name in list(mcp._tool_manager._tools.keys()):
            if tool_name not in enabled_tools:
                mcp.remove_tool(tool_name)

    # Start the MCP server IMMEDIATELY — heavy init happens on first tool call.
    if args.transport == "streamable-http":
        mcp.settings.host = "127.0.0.1"
        mcp.settings.port = args.http_port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
