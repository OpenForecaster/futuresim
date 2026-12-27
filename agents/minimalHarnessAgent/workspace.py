"""Workspace setup for MinimalHarnessAgent: bootstrap, system prompt, market.csv."""

import json
import logging
import os
import shutil
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from futuresim_agents.minimalHarnessAgent.prompts.prompt import build_system_prompt

logger = logging.getLogger(__name__)


class WorkspaceMixin:
    # ── bootstrap ──────────────────────────────────────────────────────

    def _apply_bootstrap(self, forecast_interface: Any, current_date: date) -> None:
        """Seed Day-1 state from a fixedWarmup directory.

        Copies bootstrap_dir/{mem.csv, meta.yaml} into workspace/memory/<prev>/,
        then injects each prediction from bootstrap_dir/prediction.json into
        env.histories with day=<prev> so the workspace market.csv shows
        my_prediction filled on Day 1.
        """
        from environment.scoring.base import DailyPrediction

        bdir = Path(self.config.bootstrap_dir)
        if not bdir.is_dir():
            raise FileNotFoundError(f"bootstrap_dir not found: {bdir}")

        prev_date = current_date - timedelta(days=1)
        prev_iso = prev_date.isoformat()

        mem_dst = self.workspace / "memory" / prev_iso
        mem_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("mem.csv", "meta.yaml"):
            src = bdir / fname
            if src.exists():
                shutil.copy2(src, mem_dst / fname)

        pred_src = bdir / "prediction.json"

        injected = skipped = 0
        if pred_src.exists():
            preds = json.loads(pred_src.read_text())
            histories = forecast_interface.histories
            lock = forecast_interface._histories_lock
            with lock:
                for p in preds:
                    qid = str(p.get("question_id"))
                    outcomes = p.get("outcomes")
                    if not qid or not outcomes:
                        skipped += 1
                        continue
                    history = histories.get(qid)
                    if history is None:
                        skipped += 1
                        continue
                    history.add_prediction(DailyPrediction(
                        agent_id=self.agent_id,
                        question_id=qid,
                        day=prev_date,
                        outcomes=dict(outcomes),
                    ))
                    injected += 1
            for p in preds:
                qid = str(p.get("question_id"))
                outcomes = p.get("outcomes")
                if qid and outcomes and histories.get(qid) is not None:
                    forecast_interface.logger.log_prediction(
                        prev_date, self.agent_id, qid, dict(outcomes)
                    )

        print(
            f"[{self.agent_id}] Bootstrap from {bdir}: "
            f"copied memory/{prev_iso}; "
            f"injected {injected} predictions ({skipped} skipped)."
        )

    def _protect_market_csv(self, forecast_interface: Any) -> None:
        """Materialize a per-agent market.csv in the workspace.

        The env's shared market.csv (MarketWriter) has no per-agent columns,
        but our prompt advertises `my_prediction` / `my_prediction_date`. We
        read the shared csv, stamp those columns from this agent's history
        (mirroring what DfInterface does in-memory for other scaffolds), and
        write a per-agent copy into the workspace. The shared file is also
        chmod'd read-only as a sanity lock against accidental writes.
        """
        csv_path = forecast_interface.get_market_csv_path()
        if not (csv_path and os.path.exists(csv_path)):
            return
        self._market_csv_path = csv_path
        os.chmod(csv_path, 0o444)

        if (
            self.config.prompt_mode == "no_memory"
            and self.config.bootstrap_dir
            and self._bootstrap_applied
            and not getattr(self, "_bootstrap_market_csv_used", False)
        ):
            bootstrap_market_csv = Path(self.config.bootstrap_dir) / "market.csv"
            if bootstrap_market_csv.exists():
                workspace_csv = self.workspace / "market.csv"
                if workspace_csv.is_symlink() or workspace_csv.exists():
                    workspace_csv.unlink()
                shutil.copy2(bootstrap_market_csv, workspace_csv)
                self._bootstrap_market_csv_used = True
                return

        df = pd.read_csv(csv_path, dtype={"qid": str})
        get_preds = getattr(forecast_interface, "get_agent_predictions", None)
        agent_preds = get_preds(self.agent_id) if callable(get_preds) else {}
        agent_preds = agent_preds or {}

        df["my_prediction"] = df["qid"].apply(
            lambda qid: json.dumps(agent_preds[qid]["outcomes"])
            if qid in agent_preds and agent_preds[qid].get("outcomes") else None
        )
        df["my_prediction_date"] = df["qid"].apply(
            lambda qid: str(agent_preds[qid]["date"])
            if qid in agent_preds and agent_preds[qid].get("date") else None
        )

        workspace_csv = self.workspace / "market.csv"
        if workspace_csv.is_symlink() or workspace_csv.exists():
            workspace_csv.unlink()
        df.to_csv(workspace_csv, index=False)

    def _unprotect_market_csv(self) -> None:
        """Restore write permission so the env can overwrite on the next day."""
        csv_path = getattr(self, "_market_csv_path", None)
        if csv_path and os.path.exists(csv_path):
            os.chmod(csv_path, 0o644)

    def _write_system_prompt(self, forecast_interface: Any = None) -> None:
        source_context = ""
        source_name = "openforesight"
        num_questions = 0
        num_active = 0
        num_resolved = 0
        new_articles_count = None
        last_active_date = None
        next_active_date = None
        if forecast_interface is not None:
            source_context = getattr(forecast_interface, "source_context", "")
            source_name = getattr(forecast_interface, "source_name", "openforesight")
            questions = forecast_interface.list_questions()
            num_active = len(questions)
            num_resolved = len(getattr(forecast_interface, "resolved_questions", []))
            num_questions = num_active + num_resolved
            last_active_date = getattr(forecast_interface, "last_active_date", None)
            next_active_date = getattr(forecast_interface, "next_active_date", None)
            prompt_date = self._current_date or self.config.start_date
            new_articles_count = self._count_new_articles(last_active_date, prompt_date)
        mode_kwargs = {}
        if self.config.prompt_mode == "no_memory":
            from futuresim_agents.minimalHarnessAgent.prompts.prompt_no_memory import (
                build_system_prompt as _build_system_prompt,
            )
        else:
            _build_system_prompt = build_system_prompt
            mode_kwargs["prompt_mode"] = self.config.prompt_mode
            mode_kwargs["predictions_files_available"] = False
        prompt = _build_system_prompt(
            workspace=str(self.workspace),
            current_date=self._current_date or self.config.start_date,
            start_date=self.config.start_date or self._current_date,
            end_date=self.config.end_date or self._current_date,
            source_context=source_context,
            source_name=source_name,
            num_questions=num_questions,
            num_active=num_active,
            num_resolved=num_resolved,
            max_outcomes_per_question=self.config.max_outcomes_per_question,
            search_cutoff_days=self.config.search_cutoff_days,
            timegap_days=self.config.timegap_days,
            new_articles_count=new_articles_count,
            last_active_date=last_active_date,
            next_active_date=next_active_date,
            handholding_version=self.config.handholding_version,
            search_backend=self.config.search_backend,
            max_exa_searches=self.config.max_exa_searches,
            stage_articles=self.config.stage_articles,
            **mode_kwargs,
        )
        prompt_path = self._internal_dir / "system_prompt.md"
        with open(prompt_path, "w") as f:
            f.write(prompt)

    def _build_active_memory_prompt(
        self, forecast_interface: Any, current_date: date
    ) -> None:
        """Compose the per-day active_memory{,2} user prompt and stash it for the backend launch.

        Mirrors BasicAgent / AllQAgent daily prompt construction:
          - feedback aggregated via FeedbackHandler (cumulative across days),
          - prior day's meta-insight index loaded from disk via ActiveMemory,
          - AllQ "already-predicted" reminder with current predicted/active counts.

        prompt_mode="active_memory2" routes to prompt_active_memory2.build_daily_prompt,
        which advertises the MCP memory tools instead of native filesystem reads/writes.
        """
        if self.config.prompt_mode == "active_memory2":
            from futuresim_agents.minimalHarnessAgent.prompts.prompt_active_memory2 import build_daily_prompt
        else:
            from futuresim_agents.minimalHarnessAgent.prompts.prompt_active_memory import build_daily_prompt
        from futuresim_agents.utils.memory import ActiveMemory

        source_context = getattr(forecast_interface, "source_context", "") or ""
        source_name = getattr(forecast_interface, "source_name", "openforesight")
        questions = forecast_interface.list_questions()
        num_active = len(questions)
        num_resolved = len(getattr(forecast_interface, "resolved_questions", []))
        num_questions = num_active + num_resolved
        last_active_date = getattr(forecast_interface, "last_active_date", None)
        if last_active_date is None:
            last_active_date = self._find_latest_memory_date_before(current_date)
        next_active_date = getattr(forecast_interface, "next_active_date", None)
        new_articles_count = self._count_new_articles(last_active_date, current_date)

        # Feedback (consumes resolution_events from the env; dedups on qid).
        assert self._feedback_handler is not None
        feedback_data = self._feedback_handler.generate_feedback(
            forecast_interface, current_date, inference_provider=None
        )
        feedback_text = self._feedback_handler.format_feedback(
            feedback_data, show_tw_peer=False
        )

        # Prior-day meta-insight index from memory/{prev}/meta.yaml on disk.
        meta_index = ""
        am = ActiveMemory(self.agent_id, memory_dir=str(self.workspace))
        am.set_date(current_date)
        meta_index = am.get_index() or ""

        # Predicted / active counts for the AllQ reminder.
        active_qids = {q.qid for q in questions}
        predicted_count = 0
        get_preds = getattr(forecast_interface, "get_agent_predictions", None)
        if callable(get_preds):
            preds = get_preds(self.agent_id) or {}
            predicted_count = sum(1 for qid in preds.keys() if qid in active_qids)

        # Questions resolving tomorrow — surfaced inline in the cadence section.
        tomorrow = current_date + timedelta(days=1)
        imminent_qids = [
            q.qid for q in questions
            if getattr(q, "resolution_date", None) == tomorrow
        ]

        prompt = build_daily_prompt(
            current_date=current_date,
            start_date=self.config.start_date or current_date,
            end_date=self.config.end_date or current_date,
            last_active_date=last_active_date,
            next_active_date=next_active_date,
            source_context=source_context,
            source_name=source_name,
            feedback_text=feedback_text,
            meta_index=meta_index,
            num_questions=num_questions,
            num_active=num_active,
            num_resolved=num_resolved,
            predicted_count=predicted_count,
            active_count=num_active,
            max_outcomes_per_question=self.config.max_outcomes_per_question,
            search_cutoff_days=self.config.search_cutoff_days,
            timegap_days=self.config.timegap_days,
            new_articles_count=new_articles_count,
            imminent_qids=imminent_qids,
            search_backend=self.config.search_backend,
            max_exa_searches=self.config.max_exa_searches,
            stage_articles=self.config.stage_articles,
        )
        # Persist for debugging / offline review.
        prompt_path = (
            self._internal_dir
            / f"{self.config.prompt_mode}_prompt_{current_date.isoformat()}.md"
        )
        with open(prompt_path, "w") as f:
            f.write(prompt)
        self._initial_prompt_override = prompt

    def _find_latest_memory_date_before(self, current_date: date) -> Optional[date]:
        """Return the latest persisted ActiveMemory snapshot before current_date."""
        memory_root = self.workspace / "memory"
        if not memory_root.exists():
            return None

        latest: Optional[date] = None
        for entry in memory_root.iterdir():
            if not entry.is_dir():
                continue
            try:
                entry_date = date.fromisoformat(entry.name)
            except ValueError:
                continue
            if entry_date >= current_date:
                continue
            if not ((entry / "mem.csv").exists() or (entry / "meta.yaml").exists()):
                continue
            if latest is None or entry_date > latest:
                latest = entry_date
        return latest

    def _count_new_articles(
        self,
        last_active_date: Optional[date],
        current_date: Optional[date],
    ) -> Optional[int]:
        """Match BasicAgent's article-count window when search supports it."""
        if (
            self.search_tool is None
            or not getattr(self.search_tool, "is_available", False)
            or last_active_date is None
            or current_date is None
        ):
            return None
        effective_current_date = current_date
        if self.config.freeze_search_after_start and self.config.start_date is not None:
            effective_current_date = min(current_date, self.config.start_date)
        max_date = effective_current_date - timedelta(days=self.config.search_cutoff_days)
        if last_active_date > max_date:
            return 0
        try:
            return self.search_tool.count_articles(
                min_date=last_active_date,
                max_date=max_date,
            )
        except Exception:
            return None
