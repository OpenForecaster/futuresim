"""Warmup / static_search modes: one fresh harness run per question, plus codex log aggregation."""

import json
import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from futuresim_agents.utils.output_logger import AgentOutputLogger
from environment.interfaces import PredictionSubmission

logger = logging.getLogger(__name__)


def _read_json_file(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def _read_text_file(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text()
    except OSError:
        return ""


def _read_jsonl_file(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    if not path.exists():
        return events
    try:
        with open(path) as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    events.append({
                        "type": "parse_error",
                        "line_no": line_no,
                        "text": line,
                    })
    except OSError:
        return events
    return events


def _render_codex_response(events: List[Dict[str, Any]], predictions: List[Dict[str, Any]]) -> str:
    messages: List[str] = []
    for ev in events:
        item = ev.get("item") if isinstance(ev, dict) else None
        if not isinstance(item, dict):
            continue
        if ev.get("type") == "item.completed" and item.get("type") == "agent_message":
            text = item.get("text")
            if text:
                messages.append(str(text))

    if predictions:
        messages.append("Submitted predictions: " + json.dumps(predictions, sort_keys=True))
    return "\n\n".join(messages)


def _rewrite_warmup_index_for_aggregated_logs(agent_dir: Path) -> None:
    index_path = agent_dir / "warmup_logs" / "index.jsonl"
    if not index_path.exists():
        return
    records = _read_jsonl_file(index_path)
    with open(index_path, "w") as f:
        for record in records:
            record.pop("log_dir", None)
            record["processed_output_log"] = str(agent_dir / "model_outputs.jsonl")
            record["raw_output_log"] = str(agent_dir / "model_raw_warmup.jsonl")
            f.write(json.dumps(record) + "\n")


def aggregate_codex_warmup_logs(
    agent_id: str,
    agent_dir: Any,
    *,
    remove_per_question_logs: bool = True,
    append: bool = False,
) -> int:
    """Aggregate per-question Codex warmup transcripts into standard agent logs."""
    agent_dir = Path(agent_dir)
    warmup_logs_dir = agent_dir / "warmup_logs"
    if not warmup_logs_dir.exists():
        return 0

    log_dirs = sorted(p for p in warmup_logs_dir.iterdir() if p.is_dir())
    if not log_dirs:
        _rewrite_warmup_index_for_aggregated_logs(agent_dir)
        return 0

    output_logger = AgentOutputLogger(agent_id, str(agent_dir), append=append)
    written = 0
    try:
        for log_dir in log_dirs:
            state = _read_json_file(log_dir / "state.json", {}) or {}
            questions = state.get("questions") or []
            qid = str((questions[0] or {}).get("qid") if questions else log_dir.name)
            sim_date = state.get("current_date", "")
            prompt = _read_text_file(log_dir / "prompt.md")
            predictions = (_read_json_file(log_dir / "next_day.json", {}) or {}).get("predictions") or []
            events = _read_jsonl_file(log_dir / "codex_stdout.jsonl")
            stderr_text = _read_text_file(log_dir / "codex_stderr.log")
            prompt_mode = state.get("prompt_mode", "warmup")
            raw_stream = "warmup"
            thread_id = next(
                (
                    ev.get("thread_id")
                    for ev in events
                    if ev.get("type") == "thread.started" and ev.get("thread_id")
                ),
                None,
            )
            tool_calls = [
                ev.get("item", {})
                for ev in events
                if isinstance(ev.get("item"), dict)
                and ev.get("item", {}).get("type") == "mcp_tool_call"
                and ev.get("type") == "item.completed"
            ]
            response = _render_codex_response(events, predictions)
            metadata = {
                "backend": "codex",
                "harness_backend": "codex",
                "prompt_mode": prompt_mode,
                "raw_stream": raw_stream,
                "qid": qid,
                "current_date": sim_date,
                "search_current_date": state.get("search_current_date", sim_date),
                "thread_id": thread_id,
                "predictions": predictions,
                "codex_event_count": len(events),
                "codex_tool_call_count": len(tool_calls),
                "codex_submit_call_count": sum(
                    1 for item in tool_calls if item.get("tool") == "submit_forecasts"
                ),
                "_logger_raw_input_delta": prompt,
                "_logger_raw_response": events,
                "_logger_raw_metadata": {
                    "backend": "codex",
                    "harness_backend": "codex",
                    "prompt_mode": prompt_mode,
                    "raw_stream": raw_stream,
                    "qid": qid,
                    "current_date": sim_date,
                    "search_current_date": state.get("search_current_date", sim_date),
                    "thread_id": thread_id,
                    "predictions": predictions,
                    "codex_stderr": stderr_text,
                    "mcp_relay_log": _read_text_file(log_dir / "mcp_relay.log"),
                    "state": state,
                },
            }
            output_logger.log_model_output(sim_date, prompt, response, metadata)
            written += 1
            if remove_per_question_logs:
                shutil.rmtree(log_dir, ignore_errors=True)
        output_logger.flush_warmup_raw()
    finally:
        output_logger.close()

    _rewrite_warmup_index_for_aggregated_logs(agent_dir)
    return written


class WarmupMixin:
    def _get_warmup_current_date(self, current_date: date, q: Any) -> date:
        resolution_guard = self.config.resolution_guard
        resolution_date = getattr(q, "resolution_date", None)
        if resolution_guard is None or resolution_date is None:
            return current_date
        return resolution_date - timedelta(days=resolution_guard)

    def _build_warmup_prompt(
        self,
        forecast_interface: Any,
        q: Any,
        effective_current_date: date,
    ) -> str:
        from futuresim_agents.minimalHarnessAgent.prompts.prompt import build_warmup_prompt

        source_context = getattr(forecast_interface, "source_context", "") or ""
        source_name = getattr(forecast_interface, "source_name", "openforesight")
        static_search_text = None
        if self.config.prompt_mode == "static_search":
            _, static_search_text = self._ensure_static_search_file(q, effective_current_date)
        prompt = build_warmup_prompt(
            current_date=effective_current_date,
            q=q,
            source_context=source_context,
            source_name=source_name,
            max_outcomes_per_question=self.config.max_outcomes_per_question,
            search_cutoff_days=self.config.search_cutoff_days,
            static_search_text=static_search_text,
            search_backend=self.config.search_backend,
            max_exa_searches=self.config.max_exa_searches,
        )
        prompt_path = self._internal_dir / "warmup_prompts" / f"{self._safe_qid(q.qid)}.md"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(prompt_path, "w") as f:
            f.write(prompt)
        return prompt

    def _terminate_harness_process(self) -> None:
        if self._harness_proc and self._harness_proc.poll() is None:
            self._harness_proc.terminate()
            try:
                self._harness_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._harness_proc.kill()
        self._harness_proc = None
        for f in (self._stdout_log, self._stderr_log):
            if f and not f.closed:
                f.close()

    def _warmup_runtime_dir(self, safe_qid: str) -> Path:
        return self._internal_dir / "warmup_runtime" / safe_qid

    def _warmup_log_dir(self, safe_qid: str) -> Path:
        return self._internal_dir / "warmup_logs" / safe_qid

    @staticmethod
    def _safe_qid(qid: Any) -> str:
        return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(qid))

    def _static_search_root(self) -> Path:
        if self.config.static_search_dir:
            return Path(os.path.expanduser(os.path.expandvars(self.config.static_search_dir)))
        return self._internal_dir / "static_search"

    def _ensure_static_search_file(self, q: Any, effective_current_date: date) -> Tuple[Path, str]:
        from futuresim_agents.minimalHarnessAgent.static_search import ensure_static_search_file

        return ensure_static_search_file(
            output_dir=self._static_search_root(),
            search_tool=self.search_tool,
            q=q,
            search_date=effective_current_date,
            search_type=self.config.search_type,
            search_cutoff_days=self.config.search_cutoff_days,
            max_results=int(self.config.static_search_max_results or 5),
        )

    def _prepare_static_search_files(self, questions: List[Any], current_date: date) -> None:
        root = self._static_search_root()
        root.mkdir(parents=True, exist_ok=True)
        index_path = root / "index.jsonl"
        index_path.unlink(missing_ok=True)

        total = len(questions)
        print(f"[{self.agent_id}] Preparing static title-search cache in {root}...")
        with open(index_path, "a") as index_f:
            for i, q in enumerate(questions, start=1):
                effective_current_date = self._get_warmup_current_date(current_date, q)
                path, _ = self._ensure_static_search_file(q, effective_current_date)
                index_f.write(json.dumps({
                    "qid": str(q.qid),
                    "title": str(q.title),
                    "resolution_date": self._to_iso(getattr(q, "resolution_date", "")),
                    "search_date": effective_current_date.isoformat(),
                    "query": str(q.title),
                    "path": str(path),
                }) + "\n")
                if i % 10 == 0 or i == total:
                    print(f"[{self.agent_id}] Static Search Progress: {i}/{total}", flush=True)

    def _copy_warmup_runtime_logs(
        self,
        runtime_dir: Path,
        log_dir: Path,
        qid: str,
        current_date: date,
    ) -> None:
        """Preserve per-question raw logs, then allow the runtime dir to be deleted."""
        log_dir.mkdir(parents=True, exist_ok=True)
        copy_map = {
            runtime_dir / "codex_stdout.jsonl": log_dir / "codex_stdout.jsonl",
            runtime_dir / "codex_stderr.log": log_dir / "codex_stderr.log",
            runtime_dir / "claude_code_stdout.jsonl": log_dir / "claude_code_stdout.jsonl",
            runtime_dir / "claude_code_stderr.log": log_dir / "claude_code_stderr.log",
            runtime_dir / "opencode_stdout.jsonl": log_dir / "opencode_stdout.jsonl",
            runtime_dir / "opencode_stderr.log": log_dir / "opencode_stderr.log",
            runtime_dir / "mcp_relay.log": log_dir / "mcp_relay.log",
            runtime_dir / "state.json": log_dir / "state.json",
            runtime_dir / "signals" / f"next_day_{current_date.isoformat()}.json": log_dir / "next_day.json",
            runtime_dir / "warmup_prompts" / f"{self._safe_qid(qid)}.md": log_dir / "prompt.md",
        }
        for src, dst in copy_map.items():
            if src.exists():
                shutil.copy2(src, dst)

    def _stop_warmup_worker(self, worker: "MinimalHarnessAgent") -> None:
        worker._terminate_harness_process()
        worker._stop_egress_proxy()
        worker._stop_mcp_relay()
        worker._started = False

    def _run_single_warmup_question(
        self,
        q: Any,
        current_date: date,
        forecast_interface: Any,
    ) -> Tuple[str, date, List[Dict[str, Any]]]:
        qid = str(q.qid)
        safe_qid = self._safe_qid(qid)
        runtime_dir = self._warmup_runtime_dir(safe_qid)
        log_dir = self._warmup_log_dir(safe_qid)

        if runtime_dir.exists():
            shutil.rmtree(runtime_dir)
        if log_dir.exists():
            shutil.rmtree(log_dir)
        runtime_dir.mkdir(parents=True, exist_ok=True)

        worker_config = replace(self.config, warmup_parallelism=1)
        worker = type(self)(
            agent_id=self.agent_id,
            config=worker_config,
            search_tool=self.search_tool,
            agent_dir=str(runtime_dir),
            articles_base=str(self.articles_base),
        )

        effective_current_date = self._get_warmup_current_date(current_date, q)
        try:
            (worker._internal_dir / "signals").mkdir(parents=True, exist_ok=True)
            (worker.workspace / "memory").mkdir(parents=True, exist_ok=True)
            if worker.config.stage_articles:
                (worker.workspace / "articles").mkdir(parents=True, exist_ok=True)

            if worker.config.network_isolation:
                worker._start_egress_proxy()
            if worker.config.sandbox:
                worker._start_mcp_relay()

            worker._current_date = current_date
            worker._write_state(
                forecast_interface,
                current_date,
                questions_override=[q],
                search_current_date=effective_current_date,
            )
            worker._initial_prompt_override = worker._build_warmup_prompt(
                forecast_interface,
                q,
                effective_current_date,
            )

            worker.backend.start()
            worker._started = True
            predictions = worker._wait_for_next_day(current_date)
            predictions = [
                pred for pred in predictions
                if str(pred.get("question_id", pred.get("qid", ""))) == qid
            ]
            return qid, effective_current_date, predictions
        finally:
            self._stop_warmup_worker(worker)
            self._copy_warmup_runtime_logs(runtime_dir, log_dir, qid, current_date)
            shutil.rmtree(runtime_dir, ignore_errors=True)

    def _append_warmup_log_index(
        self,
        qid: str,
        effective_current_date: date,
        predictions: List[Dict[str, Any]],
        error: Optional[str] = None,
    ) -> None:
        index_path = self._internal_dir / "warmup_logs" / "index.jsonl"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "qid": qid,
            "search_current_date": effective_current_date.isoformat(),
            "num_predictions": len(predictions),
            "error": error,
            "processed_output_log": str(self._internal_dir / "model_outputs.jsonl"),
            "raw_output_log": str(self._internal_dir / "model_raw_warmup.jsonl"),
        }
        with open(index_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def warmup(self, forecast_interface: Any, current_date: date) -> None:
        """Run AllQ-style per-question warmup with one fresh Codex session per question."""
        if self.config.prompt_mode not in {"warmup", "static_search"}:
            return

        mode_label = self.config.prompt_mode.upper()
        print(f"[{self.agent_id}] Starting MinimalHarness {mode_label} phase on {current_date}")

        forecast_interface.current_agent_id = self.agent_id

        questions = list(forecast_interface.questions.values())
        questions.sort(key=lambda q: (self._get_warmup_current_date(current_date, q), str(q.qid)))
        if self.config.warmup_qids:
            requested_qids = {str(qid) for qid in self.config.warmup_qids}
            questions = [q for q in questions if str(q.qid) in requested_qids]
            missing_qids = requested_qids - {str(q.qid) for q in questions}
            if missing_qids:
                raise ValueError(
                    f"warmup_qids not found in active questions: {sorted(missing_qids)}"
                )
        total = len(questions)
        if self.config.prompt_mode == "static_search":
            self._prepare_static_search_files(questions, current_date)

        max_workers = max(1, min(int(self.config.warmup_parallelism or 1), total or 1))
        print(f"[{self.agent_id}] Parallelizing MinimalHarness warmup with {max_workers} worker(s)...")

        runtime_root = self._internal_dir / "warmup_runtime"
        runtime_root.mkdir(parents=True, exist_ok=True)
        index_path = self._internal_dir / "warmup_logs" / "index.jsonl"
        index_path.unlink(missing_ok=True)

        completed = 0
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_q = {
                    executor.submit(
                        self._run_single_warmup_question,
                        q,
                        current_date,
                        forecast_interface,
                    ): q
                    for q in questions
                }
                for future in as_completed(future_to_q):
                    q = future_to_q[future]
                    qid = str(q.qid)
                    effective_current_date = self._get_warmup_current_date(current_date, q)
                    error = None
                    try:
                        _, effective_current_date, predictions = future.result()
                    except Exception as e:
                        logger.warning("Warmup question %s failed: %s", qid, e)
                        predictions = []
                        error = str(e)

                    submitted = False
                    for pred in predictions:
                        try:
                            forecast_interface.submit_prediction(PredictionSubmission(
                                question_id=pred["question_id"],
                                outcomes=pred["outcomes"],
                            ))
                            submitted = True
                        except Exception as e:
                            logger.warning("Failed to submit warmup prediction %s: %s", pred, e)

                    self._append_warmup_log_index(qid, effective_current_date, predictions, error=error)
                    if not submitted:
                        logger.warning("No warmup prediction submitted for qid %s", qid)

                    completed += 1
                    if completed % 10 == 0 or completed == total:
                        print(f"[{self.agent_id}] Warmup Progress: {completed}/{total}", flush=True)
        finally:
            shutil.rmtree(runtime_root, ignore_errors=True)

        aggregated = aggregate_codex_warmup_logs(
            self.agent_id,
            self._internal_dir,
            remove_per_question_logs=True,
        )
        if aggregated:
            print(f"[{self.agent_id}] Aggregated {aggregated} Codex warmup transcript(s).", flush=True)

        self._initial_prompt_override = None
        self.warmed_up = True
        print(f"[{self.agent_id}] MinimalHarness {self.config.prompt_mode} complete.")
