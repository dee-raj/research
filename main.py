import os
import json
import warnings
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Optional

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["HF_HUB_DISABLE_DOWNLOAD_PROGRESS"] = "1"
warnings.filterwarnings("ignore")

from config import MODEL_CONFIG, PERTURBATION_CONFIG, EMBEDDING_CONFIG
from prompt_manager import PromptManager
from model_runner import ModelRunner
from evaluator import Evaluator


def create_visualizations(
    df: pd.DataFrame,
    variance: Dict[str, float],
    output_dir: str = "outputs",
    prompt: str = "",
):
    os.makedirs(output_dir, exist_ok=True)

    metric_columns = [
        "bleu",
        "rouge-1",
        "rouge-2",
        "rouge-l",
        "chrf",
        "bertscore",
        "cosine_similarity",
        "edit_distance",
    ]
    available_metrics = [m for m in metric_columns if m in df.columns]
    variant_types = df["variant_type"].tolist()

    n_metrics = len(available_metrics)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    fig.suptitle(
        f"Prompt Sensitivity Analysis\nPrompt: {prompt[:60]}...",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )

    axes_flat = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

    for idx, metric in enumerate(available_metrics):
        ax = axes_flat[idx]
        values = df[metric].fillna(0).tolist()

        colors = [
            (
                "#2ecc71"
                if v == "original"
                else (
                    "#3498db"
                    if "lexical" in v
                    else "#e74c3c"
                    if "syntactic" in v
                    else "#9b59b6"
                )
            )
            for v in variant_types
        ]

        bars = ax.bar(
            range(len(variant_types)),
            values,
            color=colors,
            alpha=0.8,
            edgecolor="black",
        )
        ax.set_title(metric.replace("_", " ").title(), fontweight="bold", fontsize=10)
        ax.set_ylabel("Score", fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(range(len(variant_types)))
        ax.set_xticklabels(
            [v[:12] + "..." if len(v) > 12 else v for v in variant_types],
            rotation=45,
            ha="right",
            fontsize=7,
        )

        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    for idx in range(len(available_metrics), len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "metrics_comparison.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

    variance_metrics = [m for m in available_metrics if f"{m}_variance" in variance]
    if variance_metrics:
        fig, ax = plt.subplots(figsize=(10, 6))
        variance_values = [variance.get(f"{m}_variance", 0) for m in variance_metrics]

        colors = [
            "#e74c3c",
            "#c0392b",
            "#e67e22",
            "#d35400",
            "#f39c12",
            "#f1c40f",
            "#2ecc71",
            "#27ae60",
        ]
        ax.barh(
            variance_metrics,
            variance_values,
            color=colors[: len(variance_metrics)],
            alpha=0.8,
            edgecolor="black",
        )
        ax.set_xlabel("Variance", fontsize=10)
        ax.set_title(
            "Metric Variance Across Perturbations\n(Higher = More Sensitive)",
            fontweight="bold",
            fontsize=12,
        )

        for i, v in enumerate(variance_values):
            ax.text(
                v + 0.001 * max(variance_values) if variance_values else 0.001,
                i,
                f"{v:.6f}",
                va="center",
                fontsize=9,
            )

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "variance_analysis.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    available_for_corr = [m for m in available_metrics if m in df.columns]
    if len(available_for_corr) > 1:
        metric_corr = df[available_for_corr].fillna(0).corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(
            metric_corr.values, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1
        )

        ax.set_xticks(range(len(available_for_corr)))
        ax.set_yticks(range(len(available_for_corr)))
        ax.set_xticklabels(
            [m[:10] for m in available_for_corr], rotation=45, ha="right", fontsize=8
        )
        ax.set_yticklabels([m[:10] for m in available_for_corr], fontsize=8)

        for i in range(len(available_for_corr)):
            for j in range(len(available_for_corr)):
                text = ax.text(
                    j,
                    i,
                    f"{metric_corr.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=8,
                )

        ax.set_title("Metric Correlation Matrix", fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.8)
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "correlation_matrix.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    if len(df) > 1:
        fig, ax = plt.subplots(figsize=(12, 6))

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

        key_metrics = ["bleu", "rouge-1", "cosine_similarity", "edit_distance"]
        key_metrics = [m for m in key_metrics if m in df.columns]

        if key_metrics:
            grouped = df.groupby("perturbation_category")[key_metrics].mean()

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
            plt.savefig(
                os.path.join(output_dir, "perturbation_comparison.png"),
                dpi=150,
                bbox_inches="tight",
            )
            plt.close()

    print(f"\nVisualizations saved to {output_dir}/")

    print(f"\nVisualizations saved to {output_dir}/")


def run_experiment(
    prompt: str,
    perturbation_types: List[str] = None,
    model_config: Dict = None,
    embedding_config: Dict = None,
    n_variants: int = 1,
):
    print("\n" + "=" * 80)
    print("PROMPT SENSITIVITY EXPERIMENT")
    print("=" * 80)
    print(f"\nOriginal Prompt: {prompt}")
    print(
        f"Configuration: temperature={model_config.get('temperature') if model_config else 'default'}"
    )
    print(
        f"               top_p={model_config.get('top_p') if model_config else 'default'}"
    )
    print(
        f"               max_new_tokens={model_config.get('max_new_tokens') if model_config else 'default'}"
    )

    pm = PromptManager(PERTURBATION_CONFIG)
    variants = pm.generate_variants(prompt, perturbation_types)

    print(f"\n--- Generated {len(variants)} Prompt Variants ---")
    for variant_type, variant_text in variants.items():
        preview = variant_text[:70] + "..." if len(variant_text) > 70 else variant_text
        print(f"  {variant_type}: {preview}")

    mr = ModelRunner(model_config or MODEL_CONFIG)
    mr.load_model()

    print("\n--- Running Model Inference ---")
    results = mr.run_variants(variants)

    for vt, data in results.items():
        response_preview = (
            data["response"][:60] + "..."
            if len(data["response"]) > 60
            else data["response"]
        )
        print(f"  {vt}: {response_preview}")

    print("\n--- Evaluating Results ---")
    ev = Evaluator(
        embedding_model=(
            embedding_config.get("model_name")
            if embedding_config
            else EMBEDDING_CONFIG["model_name"]
        )
    )

    df = ev.evaluate_all_variants(results)
    variance = ev.calculate_variance(df)
    stats = ev.calculate_statistical_significance(df)

    ev.print_comparison_results(df, variance, stats)

    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/evaluation_results.csv", index=False)

    with open("outputs/variance_results.json", "w") as f:
        json.dump(variance, f, indent=2)

    with open("outputs/statistical_analysis.json", "w") as f:
        json.dump(stats, f, indent=2)

    create_visualizations(df, variance, output_dir="outputs", prompt=prompt)

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 80)

    return df, variance, stats, results


if __name__ == "__main__":
    test_prompts = [
        "Explain what machine learning is to a five year old",
        # "Why is prompt sensitivity important in AI?",
    ]

    for prompt in test_prompts:
        df, variance, stats, results = run_experiment(
            prompt=prompt,
            perturbation_types=["lexical", "syntactic", "semantic"],
            model_config=MODEL_CONFIG,
            embedding_config=EMBEDDING_CONFIG,
        )
        print("\n" + "-" * 80 + "\n")
