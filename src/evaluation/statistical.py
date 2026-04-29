"""
Statistical analysis module.

Provides statistical tests and analysis for prompt sensitivity evaluation:
  - Variance and standard deviation
  - Stability scores and coefficient of variation
  - Paired t-tests (for future phases)
  - ANOVA (for future phases)
  - Effect size (Cohen's d)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Metric columns used across the framework
METRIC_COLUMNS = [
    "bleu", "rouge-1", "rouge-2", "rouge-l",
    "chrf", "bertscore", "cosine_similarity", "edit_distance",
]


class StatisticalAnalyzer:
    """
    Statistical analysis engine for prompt sensitivity experiments.
    
    Computes variance, stability scores, and significance tests
    on evaluation results DataFrames.
    """

    def __init__(self, metric_columns: Optional[List[str]] = None):
        self.metric_columns = metric_columns or METRIC_COLUMNS

    def calculate_variance(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate variance, std, and mean for each metric
        across all non-original variants.
        
        Args:
            df: DataFrame with variant_type and metric columns.
            
        Returns:
            Dict with keys like "bleu_variance", "bleu_std", "bleu_mean".
        """
        variance_dict = {}
        for col in self.metric_columns:
            if col in df.columns:
                values = (
                    df[df["variant_type"] != "original"][col]
                    .dropna()
                    .astype(float)
                    .values
                )
                if len(values) > 0:
                    variance_dict[f"{col}_variance"] = float(np.var(values))
                    variance_dict[f"{col}_std"] = float(np.std(values))
                    variance_dict[f"{col}_mean"] = float(np.mean(values))
        return variance_dict

    def calculate_statistical_significance(
        self, df: pd.DataFrame
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate stability analysis for each metric.
        
        Computes:
            - original_value: metric value for original prompt
            - variant_mean: mean across perturbation variants
            - variant_std: standard deviation across variants
            - mean_diff_from_original: average absolute difference from original
            - stability_score: 1 - mean_diff (higher = more stable)
            - coefficient_of_variation: std/mean (higher = more variable)
        
        Args:
            df: DataFrame with variant_type and metric columns.
            
        Returns:
            Dict mapping metric name → statistics dict.
        """
        results = {}
        original_df = df[df["variant_type"] == "original"]

        if len(original_df) == 0:
            return results

        for col in self.metric_columns:
            if col not in df.columns:
                continue

            variant_df = df[df["variant_type"] != "original"]
            if len(variant_df) < 2:
                continue

            original_value = float(original_df[col].iloc[0])
            variant_values = variant_df[col].dropna().astype(float).values

            if len(variant_values) < 2:
                continue

            try:
                mean_variant = float(np.mean(variant_values))
                std_variant = float(np.std(variant_values))
                diff_from_original = np.abs(variant_values - original_value)
                mean_diff = float(np.mean(diff_from_original))
                stability = 1 - min(mean_diff, 1.0)
                cv = abs(std_variant / mean_variant) if mean_variant != 0 else 0.0

                results[col] = {
                    "original_value": original_value,
                    "variant_mean": mean_variant,
                    "variant_std": std_variant,
                    "mean_diff_from_original": mean_diff,
                    "stability_score": stability,
                    "coefficient_of_variation": cv,
                }
            except Exception as e:
                logger.warning(f"Statistical analysis failed for {col}: {e}")

        return results

    def calculate_category_comparison(
        self, df: pd.DataFrame
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare metric scores by perturbation category (lexical/syntactic/semantic).
        
        Returns:
            Dict mapping category → average metric scores.
        """
        categories = {"lexical": [], "syntactic": [], "semantic": []}

        for _, row in df.iterrows():
            vt = row["variant_type"]
            for cat in categories:
                if cat in vt:
                    scores = {}
                    for col in self.metric_columns:
                        if col in row and pd.notna(row[col]):
                            scores[col] = float(row[col])
                    if scores:
                        categories[cat].append(scores)
                    break

        result = {}
        for cat, score_list in categories.items():
            if not score_list:
                continue
            avg_scores = {}
            for col in self.metric_columns:
                vals = [s[col] for s in score_list if col in s]
                if vals:
                    avg_scores[col] = float(np.mean(vals))
            result[cat] = avg_scores

        return result

    def print_analysis(
        self,
        df: pd.DataFrame,
        variance: Dict[str, float],
        stats: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        """Print formatted analysis results to console."""
        print("\n" + "=" * 80)
        print("PROMPT SENSITIVITY EVALUATION RESULTS")
        print("=" * 80)

        for _, row in df.iterrows():
            print(f"\n--- {row['variant_type'].upper()} ---")
            prompt_preview = (
                row["prompt"][:80] + "..." if len(str(row["prompt"])) > 80 else row["prompt"]
            )
            response_preview = (
                row["response"][:80] + "..." if len(str(row["response"])) > 80 else row["response"]
            )
            print(f"Prompt: {prompt_preview}")
            print(f"Response: {response_preview}")
            print("Metrics:")
            for metric in self.metric_columns:
                if metric in row and pd.notna(row[metric]):
                    print(f"  {metric}: {row[metric]:.4f}")

        print("\n" + "=" * 80)
        print("VARIANCE ANALYSIS (excluding original)")
        print("=" * 80)

        for key, value in variance.items():
            if "_variance" in key and "_std" not in key:
                base = key.replace("_variance", "")
                std_val = variance.get(f"{base}_std", 0.0)
                mean_val = variance.get(f"{base}_mean", 0.0)
                print(f"{key}: mean={mean_val:.4f}, variance={value:.6f}, std={std_val:.6f}")

        if stats:
            print("\n" + "=" * 80)
            print("STABILITY ANALYSIS")
            print("=" * 80)

            for metric, stat_values in stats.items():
                print(f"\n{metric}:")
                print(f"  Original value:    {stat_values.get('original_value', 0):.4f}")
                print(f"  Variant mean:      {stat_values.get('variant_mean', 0):.4f}")
                print(f"  Variant std:       {stat_values.get('variant_std', 0):.4f}")
                print(f"  Mean diff:         {stat_values.get('mean_diff_from_original', 0):.4f}")
                print(f"  Stability score:   {stat_values.get('stability_score', 0):.4f}")
                print(f"  Coef. variation:   {stat_values.get('coefficient_of_variation', 0):.4f}")
