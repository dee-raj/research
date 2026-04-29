"""
Experiment data model and result tracking.

Provides structured experiment definition, execution state,
and result serialization for reproducible research.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any

import pandas as pd


@dataclass
class VariantResult:
    """Result for a single prompt variant."""
    variant_type: str
    prompt: str
    response: str
    metrics: Dict[str, float] = field(default_factory=dict)
    generation_time_ms: float = 0.0


@dataclass
class PromptExperimentResult:
    """Results for all variants of a single base prompt."""
    base_prompt: str
    task: str
    variant_results: List[VariantResult] = field(default_factory=list)
    variance: Dict[str, float] = field(default_factory=dict)
    statistical_analysis: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """
    Complete experiment result with all prompt results and metadata.
    
    Supports serialization to JSON and DataFrame for analysis.
    """
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    experiment_name: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    model_name: str = ""
    model_type: str = ""
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    prompt_results: List[PromptExperimentResult] = field(default_factory=list)
    aggregate_statistics: Dict[str, Any] = field(default_factory=dict)
    total_duration_seconds: float = 0.0

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all variant results to a flat DataFrame."""
        rows = []
        for pr in self.prompt_results:
            for vr in pr.variant_results:
                row = {
                    "experiment_id": self.experiment_id,
                    "model": self.model_name,
                    "task": pr.task,
                    "base_prompt": pr.base_prompt,
                    "variant_type": vr.variant_type,
                    "prompt": vr.prompt,
                    "response": vr.response,
                    "generation_time_ms": vr.generation_time_ms,
                    **vr.metrics,
                }
                rows.append(row)
        return pd.DataFrame(rows)

    def save(self, output_dir: str) -> str:
        """Save experiment result to JSON file. Returns the file path."""
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        filename = f"experiment_{self.experiment_id}_{self.timestamp[:10]}.json"
        filepath = path / filename

        # Convert to serializable dict
        data = {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "timestamp": self.timestamp,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "config_snapshot": self.config_snapshot,
            "total_duration_seconds": self.total_duration_seconds,
            "aggregate_statistics": self.aggregate_statistics,
            "prompt_results": [
                {
                    "base_prompt": pr.base_prompt,
                    "task": pr.task,
                    "variance": pr.variance,
                    "statistical_analysis": pr.statistical_analysis,
                    "variant_results": [
                        {
                            "variant_type": vr.variant_type,
                            "prompt": vr.prompt,
                            "response": vr.response,
                            "metrics": vr.metrics,
                            "generation_time_ms": vr.generation_time_ms,
                        }
                        for vr in pr.variant_results
                    ],
                }
                for pr in self.prompt_results
            ],
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return str(filepath)

    @classmethod
    def load(cls, filepath: str) -> "ExperimentResult":
        """Load experiment result from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        result = cls(
            experiment_id=data["experiment_id"],
            experiment_name=data.get("experiment_name", ""),
            timestamp=data["timestamp"],
            model_name=data["model_name"],
            model_type=data.get("model_type", ""),
            config_snapshot=data.get("config_snapshot", {}),
            total_duration_seconds=data.get("total_duration_seconds", 0.0),
            aggregate_statistics=data.get("aggregate_statistics", {}),
        )

        for pr_data in data.get("prompt_results", []):
            pr = PromptExperimentResult(
                base_prompt=pr_data["base_prompt"],
                task=pr_data.get("task", "question_answering"),
                variance=pr_data.get("variance", {}),
                statistical_analysis=pr_data.get("statistical_analysis", {}),
            )
            for vr_data in pr_data.get("variant_results", []):
                vr = VariantResult(
                    variant_type=vr_data["variant_type"],
                    prompt=vr_data["prompt"],
                    response=vr_data["response"],
                    metrics=vr_data.get("metrics", {}),
                    generation_time_ms=vr_data.get("generation_time_ms", 0.0),
                )
                pr.variant_results.append(vr)
            result.prompt_results.append(pr)

        return result


class Experiment:
    """
    Experiment definition that can be executed by the Pipeline.
    
    Encapsulates the full specification of what to run, while
    Pipeline handles the actual execution logic.
    """

    def __init__(
        self,
        name: str,
        prompts: List[str],
        perturbation_types: Optional[List[str]] = None,
        model_key: str = "flan-t5-base",
        task: str = "question_answering",
        n_runs: int = 1,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.id = str(uuid.uuid4())[:8]
        self.name = name
        self.prompts = prompts
        self.perturbation_types = perturbation_types or ["lexical", "syntactic", "semantic"]
        self.model_key = model_key
        self.task = task
        self.n_runs = n_runs
        self.config = config or {}
        self.created_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize experiment definition."""
        return {
            "id": self.id,
            "name": self.name,
            "prompts": self.prompts,
            "perturbation_types": self.perturbation_types,
            "model_key": self.model_key,
            "task": self.task,
            "n_runs": self.n_runs,
            "config": self.config,
            "created_at": self.created_at,
        }
