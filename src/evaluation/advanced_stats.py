"""
Advanced statistical tests for prompt sensitivity analysis.

Extends the base StatisticalAnalyzer with:
  - Paired t-test (perturbation vs original)
  - One-way ANOVA (across perturbation categories)
  - Effect size (Cohen's d)
  - Confidence intervals
  - Bonferroni correction for multiple comparisons
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


METRIC_COLUMNS = [
    "bleu", "rouge-1", "rouge-2", "rouge-l",
    "chrf", "bertscore", "cosine_similarity", "edit_distance",
]


class AdvancedStatisticalAnalyzer:
    """
    Advanced statistical analysis for prompt sensitivity experiments.

    Extends basic variance/stability analysis with proper hypothesis testing
    suitable for MSc-level research.
    """

    def __init__(self, metric_columns: Optional[List[str]] = None):
        self.metric_columns = metric_columns or METRIC_COLUMNS

    def paired_t_test(
        self,
        df: pd.DataFrame,
        alpha: float = 0.05,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Paired t-test comparing each perturbation type's metric scores
        against the original's score (broadcast as constant).

        Tests H₀: mean(variant_scores) = original_score

        Args:
            df: DataFrame with variant_type and metric columns.
            alpha: Significance level (default 0.05).

        Returns:
            Dict per metric → {t_statistic, p_value, significant, interpretation}.
        """
        results = {}
        original_df = df[df["variant_type"] == "original"]
        variant_df = df[df["variant_type"] != "original"]

        if len(original_df) == 0 or len(variant_df) < 2:
            return results

        for col in self.metric_columns:
            if col not in df.columns:
                continue

            original_value = float(original_df[col].iloc[0])
            variant_values = variant_df[col].dropna().astype(float).values

            if len(variant_values) < 2:
                continue

            try:
                # One-sample t-test: are variant scores significantly different
                # from the original score?
                t_stat, p_value = scipy_stats.ttest_1samp(variant_values, original_value)

                results[col] = {
                    "t_statistic": float(t_stat),
                    "p_value": float(p_value),
                    "significant": bool(p_value < alpha),
                    "alpha": alpha,
                    "n_variants": len(variant_values),
                    "original_value": original_value,
                    "variant_mean": float(np.mean(variant_values)),
                    "interpretation": (
                        f"Significant difference (p={p_value:.4f} < {alpha})"
                        if p_value < alpha
                        else f"No significant difference (p={p_value:.4f} >= {alpha})"
                    ),
                }
            except Exception as e:
                logger.warning(f"t-test failed for {col}: {e}")

        return results

    def one_way_anova(
        self,
        df: pd.DataFrame,
        alpha: float = 0.05,
    ) -> Dict[str, Dict[str, Any]]:
        """
        One-way ANOVA comparing metric scores across perturbation categories
        (lexical, syntactic, semantic).

        Tests H₀: all category means are equal.

        Args:
            df: DataFrame with variant_type and metric columns.
            alpha: Significance level.

        Returns:
            Dict per metric → {f_statistic, p_value, significant, group_means}.
        """
        results = {}

        # Group variants by category
        categories = {"lexical": [], "syntactic": [], "semantic": []}
        for _, row in df.iterrows():
            vt = row["variant_type"]
            for cat in categories:
                if cat in vt:
                    categories[cat].append(row)
                    break

        for col in self.metric_columns:
            if col not in df.columns:
                continue

            groups = []
            group_means = {}
            for cat, rows in categories.items():
                vals = [
                    float(r[col]) for r in rows
                    if col in r and pd.notna(r[col])
                ]
                if vals:
                    groups.append(vals)
                    group_means[cat] = float(np.mean(vals))

            if len(groups) < 2:
                continue

            # Need at least 2 values per group for ANOVA
            groups = [g for g in groups if len(g) >= 1]
            if len(groups) < 2:
                continue

            try:
                f_stat, p_value = scipy_stats.f_oneway(*groups)

                results[col] = {
                    "f_statistic": float(f_stat) if not np.isnan(f_stat) else 0.0,
                    "p_value": float(p_value) if not np.isnan(p_value) else 1.0,
                    "significant": bool(p_value < alpha) if not np.isnan(p_value) else False,
                    "alpha": alpha,
                    "n_groups": len(groups),
                    "group_means": group_means,
                    "interpretation": (
                        f"Significant category difference (p={p_value:.4f})"
                        if not np.isnan(p_value) and p_value < alpha
                        else "No significant difference across categories"
                    ),
                }
            except Exception as e:
                logger.warning(f"ANOVA failed for {col}: {e}")

        return results

    def cohens_d(
        self,
        df: pd.DataFrame,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute Cohen's d effect size for each metric.

        Measures the practical significance of the difference between
        original and variant scores (beyond just statistical significance).

        Interpretation:
            |d| < 0.2  → negligible
            |d| < 0.5  → small
            |d| < 0.8  → medium
            |d| >= 0.8 → large

        Returns:
            Dict per metric → {cohens_d, effect_size_label}.
        """
        results = {}
        original_df = df[df["variant_type"] == "original"]
        variant_df = df[df["variant_type"] != "original"]

        if len(original_df) == 0 or len(variant_df) < 2:
            return results

        for col in self.metric_columns:
            if col not in df.columns:
                continue

            original_value = float(original_df[col].iloc[0])
            variant_values = variant_df[col].dropna().astype(float).values

            if len(variant_values) < 2:
                continue

            mean_diff = np.mean(variant_values) - original_value
            pooled_std = np.std(variant_values, ddof=1)

            if pooled_std == 0:
                d = 0.0
            else:
                d = float(mean_diff / pooled_std)

            abs_d = abs(d)
            if abs_d < 0.2:
                label = "negligible"
            elif abs_d < 0.5:
                label = "small"
            elif abs_d < 0.8:
                label = "medium"
            else:
                label = "large"

            results[col] = {
                "cohens_d": d,
                "abs_cohens_d": abs_d,
                "effect_size": label,
                "mean_difference": float(mean_diff),
                "pooled_std": float(pooled_std),
            }

        return results

    def confidence_intervals(
        self,
        df: pd.DataFrame,
        confidence: float = 0.95,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute confidence intervals for each metric's variant scores.

        Args:
            df: DataFrame with metric columns.
            confidence: Confidence level (default 0.95 = 95% CI).

        Returns:
            Dict per metric → {mean, ci_lower, ci_upper, margin_of_error}.
        """
        results = {}
        variant_df = df[df["variant_type"] != "original"]

        for col in self.metric_columns:
            if col not in df.columns:
                continue

            values = variant_df[col].dropna().astype(float).values
            if len(values) < 2:
                continue

            mean = float(np.mean(values))
            sem = float(scipy_stats.sem(values))
            n = len(values)

            # t-distribution critical value
            t_crit = scipy_stats.t.ppf((1 + confidence) / 2, df=n - 1)
            margin = t_crit * sem

            results[col] = {
                "mean": mean,
                "std": float(np.std(values, ddof=1)),
                "ci_lower": mean - margin,
                "ci_upper": mean + margin,
                "margin_of_error": margin,
                "confidence_level": confidence,
                "n_samples": n,
            }

        return results

    def bonferroni_correction(
        self,
        p_values: Dict[str, float],
        alpha: float = 0.05,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Apply Bonferroni correction for multiple comparisons.

        Adjusts the significance threshold when performing many tests
        simultaneously to control the family-wise error rate.

        Args:
            p_values: Dict of test_name → raw p-value.
            alpha: Family-wise significance level.

        Returns:
            Dict per test → {raw_p, corrected_alpha, significant}.
        """
        n_tests = len(p_values)
        corrected_alpha = alpha / n_tests if n_tests > 0 else alpha

        return {
            test: {
                "raw_p_value": p,
                "corrected_alpha": corrected_alpha,
                "n_tests": n_tests,
                "significant_after_correction": bool(p < corrected_alpha),
            }
            for test, p in p_values.items()
        }

    def full_analysis(
        self,
        df: pd.DataFrame,
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Run the complete advanced statistical analysis suite.

        Returns a comprehensive report with all tests.
        """
        t_tests = self.paired_t_test(df, alpha)
        anova = self.one_way_anova(df, alpha)
        effect_sizes = self.cohens_d(df)
        ci = self.confidence_intervals(df)

        # Bonferroni correction on t-test p-values
        p_vals = {k: v["p_value"] for k, v in t_tests.items()}
        bonferroni = self.bonferroni_correction(p_vals, alpha)

        return {
            "paired_t_tests": t_tests,
            "one_way_anova": anova,
            "effect_sizes": effect_sizes,
            "confidence_intervals": ci,
            "bonferroni_correction": bonferroni,
            "summary": self._generate_summary(t_tests, anova, effect_sizes),
        }

    def _generate_summary(
        self,
        t_tests: Dict,
        anova: Dict,
        effect_sizes: Dict,
    ) -> Dict[str, str]:
        """Generate human-readable summary of statistical findings."""
        summary = {}

        sig_metrics = [k for k, v in t_tests.items() if v.get("significant")]
        if sig_metrics:
            summary["significant_metrics"] = (
                f"{len(sig_metrics)} metrics show statistically significant "
                f"sensitivity: {', '.join(sig_metrics)}"
            )
        else:
            summary["significant_metrics"] = (
                "No metrics show statistically significant prompt sensitivity"
            )

        large_effects = [
            k for k, v in effect_sizes.items()
            if v.get("effect_size") in ["large", "medium"]
        ]
        if large_effects:
            summary["practical_significance"] = (
                f"{len(large_effects)} metrics show medium/large practical effect: "
                f"{', '.join(large_effects)}"
            )

        sig_anova = [k for k, v in anova.items() if v.get("significant")]
        if sig_anova:
            summary["category_differences"] = (
                f"Perturbation categories differ significantly for: "
                f"{', '.join(sig_anova)}"
            )

        return summary

    def print_report(self, analysis: Dict[str, Any]) -> None:
        """Print formatted statistical analysis report."""
        print("\n" + "=" * 80)
        print("ADVANCED STATISTICAL ANALYSIS REPORT")
        print("=" * 80)

        # T-tests
        t_tests = analysis.get("paired_t_tests", {})
        if t_tests:
            print("\n--- Paired t-Tests (variant scores vs. original) ---")
            for metric, result in t_tests.items():
                sig = "[SIG]" if result["significant"] else "[NOT SIG]"
                print(f"  {metric}: t={result['t_statistic']:.4f}, "
                      f"p={result['p_value']:.4f} {sig}")

        # ANOVA
        anova = analysis.get("one_way_anova", {})
        if anova:
            print("\n--- One-Way ANOVA (lexical vs syntactic vs semantic) ---")
            for metric, result in anova.items():
                sig = "[SIG]" if result["significant"] else "[NOT SIG]"
                print(f"  {metric}: F={result['f_statistic']:.4f}, "
                      f"p={result['p_value']:.4f} {sig}")

        # Effect sizes
        effects = analysis.get("effect_sizes", {})
        if effects:
            print("\n--- Effect Sizes (Cohen's d) ---")
            for metric, result in effects.items():
                print(f"  {metric}: d={result['cohens_d']:.4f} "
                      f"({result['effect_size']})")

        # Confidence intervals
        ci = analysis.get("confidence_intervals", {})
        if ci:
            print("\n--- 95% Confidence Intervals ---")
            for metric, result in ci.items():
                print(f"  {metric}: {result['mean']:.4f} "
                      f"[{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]")

        # Summary
        summary = analysis.get("summary", {})
        if summary:
            print("\n--- Summary ---")
            for key, text in summary.items():
                print(f"  {text}")
