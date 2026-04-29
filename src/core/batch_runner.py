"""
Batch experiment runner.

Queues and executes multiple experiments sequentially,
with progress tracking, ETA estimation, and optional checkpointing.

Designed for running large experiment suites overnight:
  - Multiple models x multiple tasks x multiple prompt sets
  - Automatic result collection and comparison
  - Resume from last checkpoint on failure

Usage:
    batch = BatchRunner(output_dir="outputs/batch_001")
    batch.add_experiment(exp1)
    batch.add_experiment(exp2)
    results = batch.run_all()
"""

from __future__ import annotations

import os
import json
import time
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.experiment import Experiment, ExperimentResult
from src.core.pipeline import Pipeline
from src.core.multi_run import MultiRunRunner, MultiRunExperimentResult
from src.core.checkpoint import CheckpointManager

logger = logging.getLogger(__name__)


@dataclass
class BatchExperimentEntry:
    """A single experiment in the batch queue."""

    experiment: Experiment
    n_runs: int = 1
    model_key: str = ""
    status: str = "pending"  # pending | running | completed | failed
    result: Optional[Any] = None
    error: Optional[str] = None
    duration_seconds: float = 0.0


@dataclass
class BatchResult:
    """Complete result of a batch experiment run."""

    batch_id: str = ""
    started_at: str = ""
    completed_at: str = ""
    total_duration_seconds: float = 0.0
    entries: List[BatchExperimentEntry] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dataframe(self) -> pd.DataFrame:
        """Create a summary DataFrame of all experiments in the batch."""
        rows = []
        for entry in self.entries:
            row = {
                "experiment": entry.experiment.name,
                "model": entry.model_key or entry.experiment.model_key,
                "task": entry.experiment.task,
                "n_prompts": len(entry.experiment.prompts),
                "n_runs": entry.n_runs,
                "status": entry.status,
                "duration_s": f"{entry.duration_seconds:.1f}",
            }
            if entry.status == "completed" and entry.result:
                if hasattr(entry.result, "aggregate_statistics"):
                    agg = entry.result.aggregate_statistics
                    row["stability"] = f"{agg.get('overall_stability_score', 0):.4f}"
                    row["total_variants"] = agg.get("total_variants_evaluated", 0)
            rows.append(row)
        return pd.DataFrame(rows)


class BatchRunner:
    """
    Batch experiment runner with progress tracking and checkpointing.

    Supports both single-run and multi-run experiments. Automatically
    determines which to use based on n_runs setting.

    Usage:
        batch = BatchRunner(
            pipeline_factory=create_pipeline,
            output_dir="outputs/batch",
        )
        batch.add_experiment(exp1, n_runs=5)
        batch.add_experiment(exp2, n_runs=3)
        result = batch.run_all()
    """

    def __init__(
        self,
        pipeline_factory: Callable[[str], Pipeline],
        output_dir: str = "outputs/batch",
        enable_checkpoints: bool = True,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ):
        """
        Args:
            pipeline_factory: Callable that takes a model_key and returns
                              a configured Pipeline instance.
            output_dir: Directory for batch results.
            enable_checkpoints: Whether to save checkpoints after each run.
            progress_callback: Optional progress reporting callback.
        """
        self.pipeline_factory = pipeline_factory
        self.output_dir = output_dir
        self.enable_checkpoints = enable_checkpoints
        self.progress_callback = progress_callback
        self._queue: List[BatchExperimentEntry] = []

    def add_experiment(
        self,
        experiment: Experiment,
        n_runs: int = 1,
    ) -> None:
        """Add an experiment to the batch queue."""
        entry = BatchExperimentEntry(
            experiment=experiment,
            n_runs=n_runs,
            model_key=experiment.model_key,
        )
        self._queue.append(entry)
        logger.info(
            f"Queued: {experiment.name} "
            f"(model={experiment.model_key}, n_runs={n_runs})"
        )

    def _report(self, message: str, fraction: float) -> None:
        if self.progress_callback:
            self.progress_callback(message, fraction)
        logger.info(f"[BATCH {fraction:.0%}] {message}")

    def run_all(self) -> BatchResult:
        """Execute all queued experiments sequentially."""
        batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_dir = os.path.join(self.output_dir, f"batch_{batch_id}")
        os.makedirs(batch_dir, exist_ok=True)

        batch_result = BatchResult(
            batch_id=batch_id,
            started_at=datetime.now().isoformat(),
            entries=self._queue.copy(),
        )

        total_experiments = len(self._queue)
        start_time = time.time()
        completed_durations = []

        self._report(
            f"Starting batch: {total_experiments} experiments queued",
            0.0,
        )

        for idx, entry in enumerate(batch_result.entries):
            exp_fraction = idx / total_experiments
            eta = self._estimate_eta(completed_durations, total_experiments - idx)

            self._report(
                f"Experiment {idx + 1}/{total_experiments}: "
                f"{entry.experiment.name} "
                f"(model={entry.model_key})"
                f"{f' | ETA: {eta}' if eta else ''}",
                exp_fraction,
            )

            entry.status = "running"
            exp_start = time.time()

            try:
                # Create a pipeline for this experiment's model
                pipeline = self.pipeline_factory(entry.model_key)
                exp_dir = os.path.join(batch_dir, entry.experiment.name)
                os.makedirs(exp_dir, exist_ok=True)

                if entry.n_runs > 1:
                    # Multi-run mode
                    runner = MultiRunRunner(
                        pipeline=pipeline,
                        n_runs=entry.n_runs,
                        progress_callback=self.progress_callback,
                    )
                    result = runner.run(entry.experiment)
                    result.save(exp_dir)
                else:
                    # Single-run mode
                    result = pipeline.run(entry.experiment)
                    result.save(exp_dir)

                entry.result = result
                entry.status = "completed"

            except Exception as e:
                entry.status = "failed"
                entry.error = str(e)
                logger.error(f"Experiment failed: {entry.experiment.name}: {e}")

            entry.duration_seconds = time.time() - exp_start
            completed_durations.append(entry.duration_seconds)

            # Checkpoint after each experiment
            if self.enable_checkpoints:
                self._save_batch_checkpoint(batch_result, batch_dir)

        batch_result.completed_at = datetime.now().isoformat()
        batch_result.total_duration_seconds = time.time() - start_time

        # Generate summary
        batch_result.summary = self._generate_summary(batch_result)

        # Save final results
        self._save_batch_results(batch_result, batch_dir)

        self._report(
            f"Batch complete! {total_experiments} experiments in "
            f"{batch_result.total_duration_seconds:.1f}s",
            1.0,
        )

        return batch_result

    @staticmethod
    def _estimate_eta(
        completed_durations: List[float],
        remaining: int,
    ) -> str:
        """Estimate remaining time based on completed run durations."""
        if not completed_durations or remaining <= 0:
            return ""

        avg_duration = np.mean(completed_durations)
        eta_seconds = avg_duration * remaining

        if eta_seconds < 60:
            return f"{eta_seconds:.0f}s"
        elif eta_seconds < 3600:
            return f"{eta_seconds / 60:.1f}m"
        else:
            return f"{eta_seconds / 3600:.1f}h"

    @staticmethod
    def _generate_summary(batch: BatchResult) -> Dict[str, Any]:
        """Generate batch summary statistics."""
        completed = [e for e in batch.entries if e.status == "completed"]
        failed = [e for e in batch.entries if e.status == "failed"]

        stability_scores = []
        for e in completed:
            if hasattr(e.result, "aggregate_statistics"):
                s = e.result.aggregate_statistics.get("overall_stability_score", 0)
                stability_scores.append(s)

        return {
            "total_experiments": len(batch.entries),
            "completed": len(completed),
            "failed": len(failed),
            "total_duration_seconds": batch.total_duration_seconds,
            "mean_stability": (
                float(np.mean(stability_scores)) if stability_scores else 0
            ),
            "errors": [
                {"experiment": e.experiment.name, "error": e.error} for e in failed
            ],
        }

    @staticmethod
    def _save_batch_checkpoint(batch: BatchResult, batch_dir: str) -> None:
        """Save batch progress checkpoint."""
        checkpoint = {
            "batch_id": batch.batch_id,
            "started_at": batch.started_at,
            "entries": [
                {
                    "name": e.experiment.name,
                    "model": e.model_key,
                    "status": e.status,
                    "duration_seconds": e.duration_seconds,
                    "error": e.error,
                }
                for e in batch.entries
            ],
        }

        path = os.path.join(batch_dir, "batch_checkpoint.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2)

    @staticmethod
    def _save_batch_results(batch: BatchResult, batch_dir: str) -> None:
        """Save batch summary to file."""
        path = os.path.join(batch_dir, "batch_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(batch.summary, f, indent=2)

        # Also save summary table as CSV
        df = batch.to_summary_dataframe()
        df.to_csv(os.path.join(batch_dir, "batch_summary.csv"), index=False)

        print(f"\nBatch results saved to: {batch_dir}/")
        print(f"\n{df.to_string(index=False)}")
