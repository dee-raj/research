"""
Multi-Run Experiment Runner.

Executes the same experiment N times with different random seeds,
then aggregates results with mean +/- std for proper statistical rigor.

This addresses Paper Section 3.4 — repeated sampling to account for
stochastic variation, even at temperature=0 (different perturbation seeds).

Usage:
    runner = MultiRunRunner(pipeline, n_runs=5)
    aggregated = runner.run(experiment)
"""

from __future__ import annotations

import copy
import json
import random
import time
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.experiment import (
    Experiment,
    ExperimentResult,
    PromptExperimentResult,
    VariantResult,
)
from src.core.pipeline import Pipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Multi-run result data model
# ---------------------------------------------------------------------------

@dataclass
class AggregatedMetrics:
    """Aggregated metrics across N runs for a single variant."""
    mean: Dict[str, float] = field(default_factory=dict)
    std: Dict[str, float] = field(default_factory=dict)
    median: Dict[str, float] = field(default_factory=dict)
    min_val: Dict[str, float] = field(default_factory=dict)
    max_val: Dict[str, float] = field(default_factory=dict)
    ci_lower: Dict[str, float] = field(default_factory=dict)
    ci_upper: Dict[str, float] = field(default_factory=dict)
    n_runs: int = 0


@dataclass
class MultiRunVariantResult:
    """Result for a single variant across N runs."""
    variant_type: str
    prompt: str
    aggregated_metrics: AggregatedMetrics = field(default_factory=AggregatedMetrics)
    per_run_responses: List[str] = field(default_factory=list)
    per_run_metrics: List[Dict[str, float]] = field(default_factory=list)
    response_consistency: float = 0.0  # How consistent are responses across runs


@dataclass
class MultiRunPromptResult:
    """Results for all variants of a single prompt across N runs."""
    base_prompt: str
    task: str
    n_runs: int = 0
    variant_results: List[MultiRunVariantResult] = field(default_factory=list)
    aggregated_variance: Dict[str, float] = field(default_factory=dict)
    aggregated_stability: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiRunExperimentResult:
    """
    Complete multi-run experiment result.

    Contains per-run raw results and aggregated statistics.
    """
    experiment_id: str = ""
    experiment_name: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    model_name: str = ""
    n_runs: int = 0
    seeds_used: List[int] = field(default_factory=list)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    per_run_results: List[ExperimentResult] = field(default_factory=list)
    prompt_results: List[MultiRunPromptResult] = field(default_factory=list)
    aggregate_statistics: Dict[str, Any] = field(default_factory=dict)
    total_duration_seconds: float = 0.0

    def to_dataframe(self) -> pd.DataFrame:
        """Convert aggregated results to a flat DataFrame."""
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
                    "n_runs": pr.n_runs,
                    "response_consistency": vr.response_consistency,
                }
                # Add aggregated metrics (mean and std)
                for metric, val in vr.aggregated_metrics.mean.items():
                    row[f"{metric}_mean"] = val
                for metric, val in vr.aggregated_metrics.std.items():
                    row[f"{metric}_std"] = val
                for metric, val in vr.aggregated_metrics.ci_lower.items():
                    row[f"{metric}_ci_lower"] = val
                for metric, val in vr.aggregated_metrics.ci_upper.items():
                    row[f"{metric}_ci_upper"] = val
                rows.append(row)
        return pd.DataFrame(rows)

    def to_summary_dataframe(self) -> pd.DataFrame:
        """Compact summary DataFrame with mean +/- std notation."""
        rows = []
        for pr in self.prompt_results:
            for vr in pr.variant_results:
                row = {
                    "model": self.model_name,
                    "base_prompt": pr.base_prompt[:50],
                    "variant": vr.variant_type,
                    "n_runs": pr.n_runs,
                    "consistency": f"{vr.response_consistency:.2%}",
                }
                for metric in vr.aggregated_metrics.mean:
                    m = vr.aggregated_metrics.mean[metric]
                    s = vr.aggregated_metrics.std.get(metric, 0)
                    row[metric] = f"{m:.4f} +/- {s:.4f}"
                rows.append(row)
        return pd.DataFrame(rows)

    def save(self, output_dir: str) -> str:
        """Save multi-run result to JSON."""
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        filename = f"multirun_{self.experiment_id}_{self.timestamp[:10]}.json"
        filepath = path / filename

        data = {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "timestamp": self.timestamp,
            "model_name": self.model_name,
            "n_runs": self.n_runs,
            "seeds_used": self.seeds_used,
            "config_snapshot": self.config_snapshot,
            "total_duration_seconds": self.total_duration_seconds,
            "aggregate_statistics": self.aggregate_statistics,
            "prompt_results": [
                {
                    "base_prompt": pr.base_prompt,
                    "task": pr.task,
                    "n_runs": pr.n_runs,
                    "aggregated_variance": pr.aggregated_variance,
                    "aggregated_stability": pr.aggregated_stability,
                    "variant_results": [
                        {
                            "variant_type": vr.variant_type,
                            "prompt": vr.prompt,
                            "response_consistency": vr.response_consistency,
                            "aggregated_metrics": {
                                "mean": vr.aggregated_metrics.mean,
                                "std": vr.aggregated_metrics.std,
                                "median": vr.aggregated_metrics.median,
                                "min": vr.aggregated_metrics.min_val,
                                "max": vr.aggregated_metrics.max_val,
                                "ci_lower": vr.aggregated_metrics.ci_lower,
                                "ci_upper": vr.aggregated_metrics.ci_upper,
                                "n_runs": vr.aggregated_metrics.n_runs,
                            },
                            "per_run_metrics": vr.per_run_metrics,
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


# ---------------------------------------------------------------------------
# Multi-run runner
# ---------------------------------------------------------------------------

class MultiRunRunner:
    """
    Executes experiments N times with different random seeds.

    Each run uses a different perturbation seed so lexical/syntactic/semantic
    variants differ between runs, capturing the full variance landscape.

    At temperature=0 (deterministic inference), variance comes purely from
    perturbation randomness. At temperature>0, both perturbation and
    generation contribute to variance.

    Usage:
        runner = MultiRunRunner(pipeline, n_runs=5, base_seed=42)
        result = runner.run(experiment)
    """

    def __init__(
        self,
        pipeline: Pipeline,
        n_runs: int = 5,
        base_seed: int = 42,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ):
        self.pipeline = pipeline
        self.n_runs = n_runs
        self.base_seed = base_seed
        self.progress_callback = progress_callback

    def _report(self, message: str, fraction: float) -> None:
        if self.progress_callback:
            self.progress_callback(message, fraction)
        logger.info(f"[{fraction:.0%}] {message}")

    def _generate_seeds(self) -> List[int]:
        """Generate deterministic seed sequence from base_seed."""
        rng = random.Random(self.base_seed)
        return [rng.randint(0, 2**31 - 1) for _ in range(self.n_runs)]

    def run(self, experiment: Experiment) -> MultiRunExperimentResult:
        """
        Execute the experiment N times and aggregate results.

        Args:
            experiment: Experiment definition.

        Returns:
            MultiRunExperimentResult with per-run and aggregated data.
        """
        start_time = time.time()
        seeds = self._generate_seeds()

        self._report(
            f"Starting multi-run experiment: {self.n_runs} runs, "
            f"seeds={seeds[:3]}{'...' if len(seeds) > 3 else ''}",
            0.0,
        )

        per_run_results: List[ExperimentResult] = []

        for run_idx, seed in enumerate(seeds):
            run_fraction = run_idx / self.n_runs
            self._report(
                f"Run {run_idx + 1}/{self.n_runs} (seed={seed})",
                run_fraction,
            )

            # Set the random seed for this run
            random.seed(seed)
            np.random.seed(seed % (2**32))

            # Execute the pipeline
            result = self.pipeline.run(experiment)
            result.experiment_name = f"{experiment.name}_run{run_idx + 1}"
            per_run_results.append(result)

        # Aggregate across runs
        self._report("Aggregating results across runs...", 0.95)
        aggregated = self._aggregate_results(
            experiment, per_run_results, seeds
        )
        aggregated.total_duration_seconds = time.time() - start_time

        self._report(
            f"Multi-run experiment complete! "
            f"({aggregated.total_duration_seconds:.1f}s total)",
            1.0,
        )
        return aggregated

    def _aggregate_results(
        self,
        experiment: Experiment,
        per_run_results: List[ExperimentResult],
        seeds: List[int],
    ) -> MultiRunExperimentResult:
        """Aggregate per-run results into mean +/- std."""
        from scipy import stats as scipy_stats

        result = MultiRunExperimentResult(
            experiment_id=experiment.id,
            experiment_name=experiment.name,
            model_name=experiment.model_key,
            n_runs=self.n_runs,
            seeds_used=seeds,
            config_snapshot=experiment.config,
            per_run_results=per_run_results,
        )

        # Group results by prompt index
        n_prompts = len(experiment.prompts)
        for prompt_idx in range(n_prompts):
            base_prompt = experiment.prompts[prompt_idx]

            # Collect all variant results across runs for this prompt
            all_runs_variants: Dict[str, List[Dict]] = {}

            for run_result in per_run_results:
                if prompt_idx >= len(run_result.prompt_results):
                    continue
                pr = run_result.prompt_results[prompt_idx]
                for vr in pr.variant_results:
                    if vr.variant_type not in all_runs_variants:
                        all_runs_variants[vr.variant_type] = []
                    all_runs_variants[vr.variant_type].append({
                        "response": vr.response,
                        "metrics": vr.metrics,
                        "prompt": vr.prompt,
                    })

            # Build aggregated prompt result
            mr_prompt = MultiRunPromptResult(
                base_prompt=base_prompt,
                task=experiment.task,
                n_runs=self.n_runs,
            )

            for variant_type, run_data_list in all_runs_variants.items():
                # Aggregate metrics across runs
                metric_keys = set()
                for rd in run_data_list:
                    metric_keys.update(rd["metrics"].keys())

                agg = AggregatedMetrics(n_runs=len(run_data_list))

                for metric in metric_keys:
                    values = [
                        rd["metrics"][metric]
                        for rd in run_data_list
                        if metric in rd["metrics"]
                    ]
                    if not values:
                        continue

                    arr = np.array(values, dtype=float)
                    agg.mean[metric] = float(np.mean(arr))
                    agg.std[metric] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                    agg.median[metric] = float(np.median(arr))
                    agg.min_val[metric] = float(np.min(arr))
                    agg.max_val[metric] = float(np.max(arr))

                    # 95% confidence interval
                    if len(arr) > 1:
                        sem = scipy_stats.sem(arr)
                        t_crit = scipy_stats.t.ppf(0.975, df=len(arr) - 1)
                        margin = t_crit * sem
                        agg.ci_lower[metric] = float(np.mean(arr) - margin)
                        agg.ci_upper[metric] = float(np.mean(arr) + margin)
                    else:
                        agg.ci_lower[metric] = agg.mean[metric]
                        agg.ci_upper[metric] = agg.mean[metric]

                # Compute response consistency (how similar are outputs across runs)
                responses = [rd["response"] for rd in run_data_list]
                consistency = self._compute_response_consistency(responses)

                mr_variant = MultiRunVariantResult(
                    variant_type=variant_type,
                    prompt=run_data_list[0]["prompt"],
                    aggregated_metrics=agg,
                    per_run_responses=responses,
                    per_run_metrics=[rd["metrics"] for rd in run_data_list],
                    response_consistency=consistency,
                )
                mr_prompt.variant_results.append(mr_variant)

            # Aggregate variance and stability across this prompt's variants
            mr_prompt.aggregated_variance = self._compute_prompt_variance(mr_prompt)
            mr_prompt.aggregated_stability = self._compute_prompt_stability(mr_prompt)

            result.prompt_results.append(mr_prompt)

        # Compute overall aggregate statistics
        result.aggregate_statistics = self._compute_overall_stats(result)
        return result

    @staticmethod
    def _compute_response_consistency(responses: List[str]) -> float:
        """
        Compute how consistent responses are across N runs.

        Uses pairwise exact match ratio as a simple measure.
        1.0 = all identical, 0.0 = all different.
        """
        if len(responses) <= 1:
            return 1.0

        n = len(responses)
        matches = 0
        total = 0
        for i in range(n):
            for j in range(i + 1, n):
                total += 1
                if responses[i].strip() == responses[j].strip():
                    matches += 1

        return matches / total if total > 0 else 1.0

    @staticmethod
    def _compute_prompt_variance(pr: MultiRunPromptResult) -> Dict[str, float]:
        """Compute average variance of mean metrics across variants."""
        variance_dict = {}
        for vr in pr.variant_results:
            if vr.variant_type == "original":
                continue
            for metric, std in vr.aggregated_metrics.std.items():
                key = f"{metric}_cross_run_std"
                if key not in variance_dict:
                    variance_dict[key] = []
                variance_dict[key].append(std)

        return {
            k: float(np.mean(v)) for k, v in variance_dict.items() if v
        }

    @staticmethod
    def _compute_prompt_stability(pr: MultiRunPromptResult) -> Dict[str, Any]:
        """Compute stability analysis for this prompt across runs."""
        stability = {}

        # Find the original variant's mean metrics
        original_means = {}
        for vr in pr.variant_results:
            if vr.variant_type == "original":
                original_means = vr.aggregated_metrics.mean
                break

        if not original_means:
            return stability

        for metric in original_means:
            orig_val = original_means[metric]
            variant_means = [
                vr.aggregated_metrics.mean.get(metric, 0)
                for vr in pr.variant_results
                if vr.variant_type != "original"
                and metric in vr.aggregated_metrics.mean
            ]
            if not variant_means:
                continue

            diffs = [abs(v - orig_val) for v in variant_means]
            mean_diff = float(np.mean(diffs))

            stability[metric] = {
                "original_mean": orig_val,
                "variant_mean": float(np.mean(variant_means)),
                "mean_diff": mean_diff,
                "stability_score": 1.0 - min(mean_diff, 1.0),
            }

        return stability

    @staticmethod
    def _compute_overall_stats(result: MultiRunExperimentResult) -> Dict[str, Any]:
        """Compute overall aggregated statistics."""
        all_stability = {}
        all_consistency = []

        for pr in result.prompt_results:
            for metric, stat in pr.aggregated_stability.items():
                if metric not in all_stability:
                    all_stability[metric] = []
                all_stability[metric].append(stat.get("stability_score", 0))

            for vr in pr.variant_results:
                all_consistency.append(vr.response_consistency)

        avg_stability = {
            m: float(np.mean(vals)) for m, vals in all_stability.items() if vals
        }
        overall = (
            float(np.mean(list(avg_stability.values())))
            if avg_stability else 0.0
        )

        return {
            "n_prompts": len(result.prompt_results),
            "n_runs": result.n_runs,
            "seeds": result.seeds_used,
            "average_stability": avg_stability,
            "overall_stability_score": overall,
            "mean_response_consistency": (
                float(np.mean(all_consistency)) if all_consistency else 1.0
            ),
            "total_variants_evaluated": sum(
                len(pr.variant_results) * pr.n_runs
                for pr in result.prompt_results
            ),
        }
