"""
Visualization engine for experiment results.

Generates matplotlib/plotly charts:
  - Metrics comparison bar charts
  - Variance analysis horizontal bars
  - Perturbation category comparison
  - Correlation matrix heatmap
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def create_visualizations(
    df: pd.DataFrame,
    variance: Dict[str, float],
    output_dir: str = "outputs",
    prompt: str = "",
) -> List[str]:
    """
    Generate all standard visualizations and save to output directory.
    
    Args:
        df: DataFrame with evaluation results.
        variance: Variance statistics dict.
        output_dir: Directory to save chart images.
        prompt: The original prompt (for chart titles).
        
    Returns:
        List of saved file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_files = []

    metric_columns = [
        "bleu", "rouge-1", "rouge-2", "rouge-l",
        "chrf", "bertscore", "cosine_similarity", "edit_distance",
    ]
    available_metrics = [m for m in metric_columns if m in df.columns]
    variant_types = df["variant_type"].tolist()

    # --- Chart 1: Metrics Comparison ---
    path = _create_metrics_comparison(
        df, available_metrics, variant_types, output_dir, prompt
    )
    if path:
        saved_files.append(path)

    # --- Chart 2: Variance Analysis ---
    path = _create_variance_analysis(variance, available_metrics, output_dir)
    if path:
        saved_files.append(path)

    # --- Chart 3: Correlation Matrix ---
    path = _create_correlation_matrix(df, available_metrics, output_dir)
    if path:
        saved_files.append(path)

    # --- Chart 4: Perturbation Category Comparison ---
    path = _create_perturbation_comparison(df, available_metrics, output_dir)
    if path:
        saved_files.append(path)

    logger.info(f"Saved {len(saved_files)} visualizations to {output_dir}/")
    print(f"\nVisualizations saved to {output_dir}/")
    return saved_files


def _create_metrics_comparison(
    df: pd.DataFrame,
    available_metrics: List[str],
    variant_types: List[str],
    output_dir: str,
    prompt: str,
) -> Optional[str]:
    """Bar charts comparing all metrics across variants."""
    n_metrics = len(available_metrics)
    if n_metrics == 0:
        return None

    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    fig.suptitle(
        f"Prompt Sensitivity Analysis\nPrompt: {prompt[:60]}{'...' if len(prompt) > 60 else ''}",
        fontsize=12, fontweight="bold", y=1.02,
    )

    axes_flat = axes.flatten() if n_rows > 1 else (
        [axes] if n_cols == 1 else list(axes) if hasattr(axes, '__iter__') else [axes]
    )

    for idx, metric in enumerate(available_metrics):
        ax = axes_flat[idx]
        values = df[metric].fillna(0).tolist()

        colors = [
            "#2ecc71" if v == "original" else
            "#3498db" if "lexical" in v else
            "#e74c3c" if "syntactic" in v else "#9b59b6"
            for v in variant_types
        ]

        bars = ax.bar(range(len(variant_types)), values, color=colors, alpha=0.8, edgecolor="black")
        ax.set_title(metric.replace("_", " ").title(), fontweight="bold", fontsize=10)
        ax.set_ylabel("Score", fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(range(len(variant_types)))
        ax.set_xticklabels(
            [v[:12] + "..." if len(v) > 12 else v for v in variant_types],
            rotation=45, ha="right", fontsize=7,
        )

        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7,
                )

    for idx in range(len(available_metrics), len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.tight_layout()
    filepath = os.path.join(output_dir, "metrics_comparison.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath


def _create_variance_analysis(
    variance: Dict[str, float],
    available_metrics: List[str],
    output_dir: str,
) -> Optional[str]:
    """Horizontal bar chart showing variance by metric."""
    variance_metrics = [m for m in available_metrics if f"{m}_variance" in variance]
    if not variance_metrics:
        return None

    fig, ax = plt.subplots(figsize=(10, 6))
    variance_values = [variance.get(f"{m}_variance", 0) for m in variance_metrics]

    colors = [
        "#e74c3c", "#c0392b", "#e67e22", "#d35400",
        "#f39c12", "#f1c40f", "#2ecc71", "#27ae60",
    ]
    ax.barh(
        variance_metrics, variance_values,
        color=colors[:len(variance_metrics)], alpha=0.8, edgecolor="black",
    )
    ax.set_xlabel("Variance", fontsize=10)
    ax.set_title(
        "Metric Variance Across Perturbations\n(Higher = More Sensitive)",
        fontweight="bold", fontsize=12,
    )

    max_val = max(variance_values) if variance_values else 0.001
    for i, v in enumerate(variance_values):
        ax.text(v + 0.001 * max_val, i, f"{v:.6f}", va="center", fontsize=9)

    plt.tight_layout()
    filepath = os.path.join(output_dir, "variance_analysis.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath


def _create_correlation_matrix(
    df: pd.DataFrame,
    available_metrics: List[str],
    output_dir: str,
) -> Optional[str]:
    """Correlation matrix heatmap of evaluation metrics."""
    available_for_corr = [m for m in available_metrics if m in df.columns]
    if len(available_for_corr) <= 1:
        return None

    metric_corr = df[available_for_corr].fillna(0).corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(metric_corr.values, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)

    ax.set_xticks(range(len(available_for_corr)))
    ax.set_yticks(range(len(available_for_corr)))
    ax.set_xticklabels([m[:10] for m in available_for_corr], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([m[:10] for m in available_for_corr], fontsize=8)

    for i in range(len(available_for_corr)):
        for j in range(len(available_for_corr)):
            ax.text(j, i, f"{metric_corr.iloc[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)

    ax.set_title("Metric Correlation Matrix", fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    filepath = os.path.join(output_dir, "correlation_matrix.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath


def _create_perturbation_comparison(
    df: pd.DataFrame,
    available_metrics: List[str],
    output_dir: str,
) -> Optional[str]:
    """Grouped bar chart comparing perturbation categories."""
    if len(df) <= 1:
        return None

    df = df.copy()
    perturbation_types = []
    for vt in df["variant_type"]:
        if "lexical" in vt:
            perturbation_types.append("Lexical")
        elif "syntactic" in vt:
            perturbation_types.append("Syntactic")
        elif "semantic" in vt:
            perturbation_types.append("Semantic")
        else:
            perturbation_types.append("Original")
    df["perturbation_category"] = perturbation_types

    key_metrics = [m for m in ["bleu", "rouge-1", "cosine_similarity", "edit_distance"] if m in df.columns]
    if not key_metrics:
        return None

    grouped = df.groupby("perturbation_category")[key_metrics].mean()

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(grouped.index))
    width = 0.2

    for i, metric in enumerate(key_metrics):
        offset = (i - len(key_metrics) / 2 + 0.5) * width
        ax.bar(x + offset, grouped[metric], width, label=metric, alpha=0.8)

    ax.set_xlabel("Perturbation Type")
    ax.set_ylabel("Score")
    ax.set_title("Average Metrics by Perturbation Type")
    ax.set_xticks(x)
    ax.set_xticklabels(grouped.index)
    ax.legend()
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    filepath = os.path.join(output_dir, "perturbation_comparison.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return filepath
