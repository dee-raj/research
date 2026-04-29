"""
End-to-end experiment pipeline.

Orchestrates the full workflow:
  1. Prompt perturbation generation
  2. Model inference
  3. Evaluation metrics computation
  4. Statistical analysis
  5. Result aggregation and serialization

Decouples experiment definition from execution logic.
"""

from __future__ import annotations

import time
import logging
from typing import Dict, List, Optional, Any, Callable

from src.core.experiment import (
    Experiment,
    ExperimentResult,
    PromptExperimentResult,
    VariantResult,
)

logger = logging.getLogger(__name__)


class Pipeline:
    """
    Experiment execution pipeline.
    
    Accepts pluggable components:
        - perturbation_engine: generates prompt variants
        - model_runner: runs inference
        - evaluator: computes metrics
        - statistical_analyzer: performs statistical tests
    
    Usage:
        pipeline = Pipeline(
            perturbation_engine=prompt_manager,
            model_runner=model_runner,
            evaluator=evaluator,
        )
        result = pipeline.run(experiment)
    """

    def __init__(
        self,
        perturbation_engine: Any,
        model_runner: Any,
        evaluator: Any,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ):
        self.perturbation_engine = perturbation_engine
        self.model_runner = model_runner
        self.evaluator = evaluator
        self.progress_callback = progress_callback

    def _report_progress(self, message: str, fraction: float) -> None:
        """Report progress via callback if registered."""
        if self.progress_callback:
            self.progress_callback(message, fraction)
        logger.info(f"[{fraction:.0%}] {message}")

    def run(self, experiment: Experiment) -> ExperimentResult:
        """
        Execute a full experiment and return structured results.
        
        Args:
            experiment: Experiment definition with prompts, config, etc.
            
        Returns:
            ExperimentResult with all variant results, metrics, and stats.
        """
        start_time = time.time()

        result = ExperimentResult(
            experiment_name=experiment.name,
            model_name=experiment.model_key,
            config_snapshot=experiment.config,
        )

        total_prompts = len(experiment.prompts)

        self._report_progress("Loading model...", 0.0)
        self.model_runner.load_model()

        for i, base_prompt in enumerate(experiment.prompts):
            prompt_progress = i / total_prompts
            self._report_progress(
                f"Processing prompt {i+1}/{total_prompts}: {base_prompt[:50]}...",
                prompt_progress,
            )

            # Step 1: Generate perturbation variants
            variants = self.perturbation_engine.generate_variants(
                base_prompt, experiment.perturbation_types
            )

            # Step 2: Run model inference on all variants
            self._report_progress(
                f"Running inference for {len(variants)} variants...",
                prompt_progress + 0.3 / total_prompts,
            )
            inference_results = self.model_runner.run_variants(variants)

            # Step 3: Evaluate all variants against original
            self._report_progress(
                f"Computing evaluation metrics...",
                prompt_progress + 0.6 / total_prompts,
            )
            df = self.evaluator.evaluate_all_variants(inference_results)
            variance = self.evaluator.calculate_variance(df)
            stats = self.evaluator.calculate_statistical_significance(df)

            # Step 4: Build structured result
            prompt_result = PromptExperimentResult(
                base_prompt=base_prompt,
                task=experiment.task,
                variance=variance,
                statistical_analysis=stats,
            )

            for _, row in df.iterrows():
                metrics = {}
                metric_columns = [
                    "bleu", "rouge-1", "rouge-2", "rouge-l",
                    "chrf", "bertscore", "cosine_similarity", "edit_distance",
                ]
                for col in metric_columns:
                    if col in row and row[col] is not None:
                        try:
                            metrics[col] = float(row[col])
                        except (ValueError, TypeError):
                            pass

                vr = VariantResult(
                    variant_type=row["variant_type"],
                    prompt=row["prompt"],
                    response=row["response"],
                    metrics=metrics,
                )
                prompt_result.variant_results.append(vr)

            result.prompt_results.append(prompt_result)

        result.total_duration_seconds = time.time() - start_time

        # Aggregate statistics across all prompts
        result.aggregate_statistics = self._compute_aggregate_stats(result)

        self._report_progress("Experiment complete!", 1.0)
        return result

    def _compute_aggregate_stats(self, result: ExperimentResult) -> Dict[str, Any]:
        """Compute aggregate statistics across all prompt results."""
        all_variances = {}
        all_stability_scores = {}

        for pr in result.prompt_results:
            for key, value in pr.variance.items():
                if key not in all_variances:
                    all_variances[key] = []
                all_variances[key].append(value)

            for metric, stat_dict in pr.statistical_analysis.items():
                if isinstance(stat_dict, dict) and "stability_score" in stat_dict:
                    if metric not in all_stability_scores:
                        all_stability_scores[metric] = []
                    all_stability_scores[metric].append(stat_dict["stability_score"])

        # Average variances
        avg_variance = {
            key: sum(vals) / len(vals)
            for key, vals in all_variances.items()
            if vals
        }

        # Average stability
        avg_stability = {
            metric: sum(scores) / len(scores)
            for metric, scores in all_stability_scores.items()
            if scores
        }

        overall_stability = (
            sum(avg_stability.values()) / len(avg_stability)
            if avg_stability
            else 0.0
        )

        return {
            "n_prompts": len(result.prompt_results),
            "average_variance": avg_variance,
            "average_stability": avg_stability,
            "overall_stability_score": overall_stability,
            "total_variants_evaluated": sum(
                len(pr.variant_results) for pr in result.prompt_results
            ),
        }
