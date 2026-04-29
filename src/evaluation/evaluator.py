"""
Evaluator — orchestrates all evaluation metrics.

Replaces the monolithic Evaluator class from the original codebase with
a composable evaluator built on individual metric classes.

Maintains backward-compatible interface (evaluate_all_variants, calculate_variance, etc.)
for seamless integration with existing CLI and Streamlit app.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd

from src.evaluation.base import BaseMetric
from src.evaluation.lexical_metrics import (
    BLEUMetric,
    ROUGEMetric,
    ChrFMetric,
    EditDistanceMetric,
)
from src.evaluation.semantic_metrics import (
    CosineSimilarityMetric,
    BERTScoreMetric,
)
from src.evaluation.advanced_metrics import (
    METEORMetric,
    PromptSensitivityIndex,
)
from src.evaluation.statistical import StatisticalAnalyzer
from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Orchestrates evaluation metrics and statistical analysis.

    Drop-in replacement for the legacy Evaluator class, now with
    METEOR, PSI, and advanced statistical tests.

    Usage:
        evaluator = Evaluator()
        df = evaluator.evaluate_all_variants(results)
        variance = evaluator.calculate_variance(df)
        stats = evaluator.calculate_statistical_significance(df)
        advanced = evaluator.run_advanced_analysis(df)
    """

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        bertscore_model: str = "microsoft/deberta-v3-small",
        enable_bertscore: bool = False,
        enable_meteor: bool = True,
        enable_psi: bool = True,
    ):
        # Initialize individual metrics
        self._bleu = BLEUMetric()
        self._rouge = ROUGEMetric()
        self._chrf = ChrFMetric()
        self._edit_distance = EditDistanceMetric()
        self._cosine = CosineSimilarityMetric(model_name=embedding_model)

        self._bertscore: Optional[BERTScoreMetric] = None
        if enable_bertscore:
            self._bertscore = BERTScoreMetric(model_name=bertscore_model)

        self._meteor: Optional[METEORMetric] = None
        if enable_meteor:
            self._meteor = METEORMetric()

        self._psi = PromptSensitivityIndex() if enable_psi else None

        self._statistical = StatisticalAnalyzer()
        self._advanced_stats = AdvancedStatisticalAnalyzer()

    def evaluate_pair(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """
        Compute all metrics for a single reference-hypothesis pair.

        Args:
            reference: The reference text (original model output).
            hypothesis: The hypothesis text (perturbed model output).

        Returns:
            Dict mapping metric name → score.
        """
        metrics = {}

        # Lexical metrics
        metrics["bleu"] = self._bleu.compute(reference, hypothesis)
        metrics.update(self._rouge.compute_all(reference, hypothesis))
        metrics["chrf"] = self._chrf.compute(reference, hypothesis)
        metrics["edit_distance"] = self._edit_distance.compute(reference, hypothesis)

        # Semantic metrics
        metrics["cosine_similarity"] = self._cosine.compute(reference, hypothesis)

        if self._bertscore and self._bertscore.is_available:
            score = self._bertscore.compute(reference, hypothesis)
            if score is not None:
                metrics["bertscore"] = score

        # Advanced metrics
        if self._meteor:
            score = self._meteor.compute(reference, hypothesis)
            if score is not None:
                metrics["meteor"] = score

        if self._psi:
            metrics["psi"] = PromptSensitivityIndex.compute_from_scores(metrics)

        return metrics

    def evaluate_all_variants(
        self, results: Dict[str, Dict[str, str]]
    ) -> pd.DataFrame:
        """
        Evaluate all prompt variants against the original.

        Args:
            results: Dict mapping variant_type → {"prompt": str, "response": str}.

        Returns:
            DataFrame with one row per variant and all metric scores.
        """
        if "original" not in results:
            raise ValueError("Original prompt must be in results")

        reference_response = results["original"]["response"]
        evaluation_data = []

        for variant_type, data in results.items():
            metrics = self.evaluate_pair(reference_response, data["response"])
            metrics["variant_type"] = variant_type
            metrics["prompt"] = data["prompt"]
            metrics["response"] = data["response"]
            evaluation_data.append(metrics)

        return pd.DataFrame(evaluation_data)

    def calculate_variance(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate variance statistics. Delegates to StatisticalAnalyzer."""
        return self._statistical.calculate_variance(df)

    def calculate_statistical_significance(
        self, df: pd.DataFrame
    ) -> Dict[str, Dict[str, float]]:
        """Calculate stability analysis. Delegates to StatisticalAnalyzer."""
        return self._statistical.calculate_statistical_significance(df)

    def run_advanced_analysis(self, df: pd.DataFrame) -> Dict:
        """
        Run the complete advanced statistical analysis suite.

        Includes: paired t-tests, one-way ANOVA, Cohen's d, confidence intervals.

        Returns:
            Comprehensive statistical report dict.
        """
        return self._advanced_stats.full_analysis(df)

    def print_comparison_results(
        self,
        df: pd.DataFrame,
        variance: Dict[str, float],
        stats: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        """Print formatted results. Delegates to StatisticalAnalyzer."""
        self._statistical.print_analysis(df, variance, stats)

    def print_advanced_report(self, df: pd.DataFrame) -> None:
        """Run and print the advanced statistical analysis report."""
        analysis = self.run_advanced_analysis(df)
        self._advanced_stats.print_report(analysis)
