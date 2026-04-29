"""
Checkpoint and resume support for long-running experiments.

Saves intermediate state after each run so experiments can be
interrupted and resumed without losing progress.

Usage:
    # With checkpointing enabled:
    runner = MultiRunRunner(pipeline, n_runs=10)
    checkpoint = CheckpointManager("outputs/checkpoints", experiment.id)
    result = run_with_checkpoints(runner, experiment, checkpoint)

    # Resumes automatically if checkpoint exists.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Manages checkpoint files for experiment state persistence.

    Stores completed run indices and their results so that
    interrupted experiments can resume from the last checkpoint.
    """

    def __init__(self, checkpoint_dir: str, experiment_id: str):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.experiment_id = experiment_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @property
    def checkpoint_path(self) -> Path:
        return self.checkpoint_dir / f"checkpoint_{self.experiment_id}.json"

    @property
    def has_checkpoint(self) -> bool:
        return self.checkpoint_path.exists()

    def save_run_checkpoint(
        self,
        run_index: int,
        seed: int,
        result_path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save checkpoint after a completed run."""
        data = self._load_checkpoint_data()

        data["completed_runs"].append({
            "run_index": run_index,
            "seed": seed,
            "result_path": result_path,
            "completed_at": datetime.now().isoformat(),
            "metadata": metadata or {},
        })
        data["last_completed_run"] = run_index
        data["last_updated"] = datetime.now().isoformat()

        with open(self.checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(
            f"Checkpoint saved: run {run_index + 1} complete "
            f"({self.checkpoint_path})"
        )

    def get_completed_runs(self) -> List[int]:
        """Return list of completed run indices."""
        data = self._load_checkpoint_data()
        return [r["run_index"] for r in data["completed_runs"]]

    def get_completed_result_paths(self) -> List[str]:
        """Return paths to saved results for completed runs."""
        data = self._load_checkpoint_data()
        return [r["result_path"] for r in data["completed_runs"]]

    def get_resume_index(self) -> int:
        """Return the index to resume from (next uncompleted run)."""
        completed = self.get_completed_runs()
        return max(completed) + 1 if completed else 0

    def clear(self) -> None:
        """Remove checkpoint file."""
        if self.checkpoint_path.exists():
            os.remove(self.checkpoint_path)
            logger.info(f"Checkpoint cleared: {self.checkpoint_path}")

    def _load_checkpoint_data(self) -> Dict[str, Any]:
        """Load existing checkpoint data or create empty structure."""
        if self.has_checkpoint:
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, KeyError):
                logger.warning("Corrupted checkpoint, starting fresh")

        return {
            "experiment_id": self.experiment_id,
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "last_completed_run": -1,
            "completed_runs": [],
        }

    def __repr__(self) -> str:
        completed = len(self.get_completed_runs()) if self.has_checkpoint else 0
        return (
            f"<CheckpointManager(id={self.experiment_id}, "
            f"completed={completed}, path={self.checkpoint_path})>"
        )
