"""
PSOS — Prompt Sensitivity & Output Stability Analyzer

CLI entry point using the modular architecture.

Supports:
  - Legacy single-prompt mode (backward compatible)
  - Pipeline mode (multi-prompt experiments)
  - Multi-model comparison mode
  - Task-based experiments

Usage:
    python main.py                                              # Legacy default
    python main.py --prompt "Explain ML"                        # Custom prompt
    python main.py --mode pipeline --task question_answering    # Pipeline mode
    python main.py --mode compare --models flan-t5-base gpt2   # Model comparison
    python main.py --config experiments/my_experiment.json      # Config file
"""

import os
import json
import warnings
import argparse
from typing import List, Dict, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")

# New architecture imports
from src.config.settings import ExperimentConfig
from src.config.defaults import DEFAULT_PROMPTS
from src.perturbations.manager import PerturbationManager
from src.models.seq2seq import Seq2SeqRunner
from src.models.factory import create_model_runner, list_available_models
from src.evaluation.evaluator import Evaluator
from src.core.pipeline import Pipeline
from src.core.experiment import Experiment, ExperimentResult
from src.core.multi_run import MultiRunRunner
from src.core.batch_runner import BatchRunner
from src.visualization.charts import create_visualizations
from src.tasks.factory import create_task, list_tasks

# Legacy config imports
from config import MODEL_CONFIG, PERTURBATION_CONFIG, EMBEDDING_CONFIG


# ──────────────────────────────────────────────────────────────────────────────
# Legacy mode (backward compatible)
# ──────────────────────────────────────────────────────────────────────────────


def run_experiment(
    prompt: str,
    perturbation_types: List[str] = None,
    model_config: Dict = None,
    embedding_config: Dict = None,
    n_variants: int = 1,
) -> tuple:
    """Run a single-prompt experiment (legacy-compatible interface)."""
    print("\n" + "=" * 80)
    print("PROMPT SENSITIVITY EXPERIMENT")
    print("=" * 80)
    print(f"\nOriginal Prompt: {prompt}")

    cfg = model_config or MODEL_CONFIG
    print(f"Configuration: temperature={cfg.get('temperature', 'default')}")
    print(f"               top_p={cfg.get('top_p', 'default')}")
    print(f"               max_new_tokens={cfg.get('max_new_tokens', 'default')}")

    # Step 1: Generate perturbation variants
    pm = PerturbationManager(PERTURBATION_CONFIG)
    variants = pm.generate_variants(prompt, perturbation_types)

    print(f"\n--- Generated {len(variants)} Prompt Variants ---")
    for variant_type, variant_text in variants.items():
        preview = variant_text[:70] + "..." if len(variant_text) > 70 else variant_text
        print(f"  {variant_type}: {preview}")

    # Step 2: Run model inference
    mr = Seq2SeqRunner(cfg)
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

    # Step 3: Evaluate results
    print("\n--- Evaluating Results ---")
    emb_model = (
        embedding_config.get("model_name")
        if embedding_config
        else EMBEDDING_CONFIG["model_name"]
    )
    ev = Evaluator(embedding_model=emb_model)

    df = ev.evaluate_all_variants(results)
    variance = ev.calculate_variance(df)
    stats = ev.calculate_statistical_significance(df)

    ev.print_comparison_results(df, variance, stats)

    # Step 3b: Advanced statistical analysis
    print("\n--- Advanced Statistical Analysis ---")
    ev.print_advanced_report(df)

    # Step 4: Save results
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/evaluation_results.csv", index=False)

    with open("outputs/variance_results.json", "w") as f:
        json.dump(variance, f, indent=2)

    with open("outputs/statistical_analysis.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Save advanced stats
    advanced = ev.run_advanced_analysis(df)
    with open("outputs/advanced_statistical_analysis.json", "w") as f:
        json.dump(advanced, f, indent=2, default=str)

    # Step 5: Generate visualizations
    create_visualizations(df, variance, output_dir="outputs", prompt=prompt)

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 80)

    return df, variance, stats, results


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline mode (multi-prompt)
# ──────────────────────────────────────────────────────────────────────────────


def run_pipeline_experiment(
    prompts: List[str],
    experiment_name: str = "default",
    model_key: str = "flan-t5-base",
    perturbation_types: Optional[List[str]] = None,
    model_config: Optional[Dict] = None,
    output_dir: str = "outputs",
) -> ExperimentResult:
    """Run a full pipeline experiment with multiple prompts."""
    cfg = model_config or MODEL_CONFIG

    # Create pipeline components
    pm = PerturbationManager(PERTURBATION_CONFIG)
    mr = create_model_runner(model_key, cfg)
    ev = Evaluator(
        embedding_model=EMBEDDING_CONFIG.get(
            "model_name", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )

    pipeline = Pipeline(
        perturbation_engine=pm,
        model_runner=mr,
        evaluator=ev,
    )

    experiment = Experiment(
        name=experiment_name,
        prompts=prompts,
        perturbation_types=perturbation_types or ["lexical", "syntactic", "semantic"],
        model_key=model_key,
        config=cfg,
    )

    result = pipeline.run(experiment)

    # Save
    os.makedirs(output_dir, exist_ok=True)
    saved_path = result.save(output_dir)
    print(f"\nExperiment saved to: {saved_path}")

    result_df = result.to_dataframe()
    result_df.to_csv(os.path.join(output_dir, "evaluation_results.csv"), index=False)

    # Run advanced stats on combined results
    if len(result_df) > 2:
        adv = ev.run_advanced_analysis(result_df)
        with open(
            os.path.join(output_dir, "advanced_statistical_analysis.json"), "w"
        ) as f:
            json.dump(adv, f, indent=2, default=str)
        from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer

        AdvancedStatisticalAnalyzer().print_report(adv)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Multi-model comparison mode
# ──────────────────────────────────────────────────────────────────────────────


def run_model_comparison(
    prompts: List[str],
    model_keys: List[str],
    experiment_name: str = "model_comparison",
    output_dir: str = "outputs",
) -> Dict[str, ExperimentResult]:
    """
    Run the same experiment across multiple models and compare results.

    This implements Paper §5.1 — cross-architecture comparison.
    """
    print("\n" + "=" * 80)
    print("CROSS-MODEL COMPARISON EXPERIMENT")
    print("=" * 80)
    print(f"Models: {', '.join(model_keys)}")
    print(f"Prompts: {len(prompts)}")
    print()

    all_results = {}

    for model_key in model_keys:
        print(f"\n{'─' * 60}")
        print(f"Running experiment with model: {model_key}")
        print(f"{'─' * 60}")

        try:
            result = run_pipeline_experiment(
                prompts=prompts,
                experiment_name=f"{experiment_name}_{model_key}",
                model_key=model_key,
                output_dir=os.path.join(output_dir, model_key),
            )
            all_results[model_key] = result
        except Exception as e:
            print(f"  ✗ Error with {model_key}: {e}")
            continue

    # Generate comparison summary
    if len(all_results) > 1:
        _print_comparison_summary(all_results)
        _save_comparison_summary(all_results, output_dir)

    return all_results


def _print_comparison_summary(results: Dict[str, ExperimentResult]) -> None:
    """Print a side-by-side comparison of model stability scores."""
    print("\n" + "=" * 80)
    print("CROSS-MODEL STABILITY COMPARISON")
    print("=" * 80)

    for model_key, result in results.items():
        agg = result.aggregate_statistics
        overall = agg.get("overall_stability_score", 0.0)
        emoji = "🟢" if overall > 0.7 else "🟡" if overall > 0.4 else "🔴"
        print(f"\n  {emoji} {model_key}: Overall Stability = {overall:.4f}")

        avg_stab = agg.get("average_stability", {})
        for metric, score in sorted(avg_stab.items(), key=lambda x: x[1]):
            print(f"      {metric}: {score:.4f}")


def _save_comparison_summary(
    results: Dict[str, ExperimentResult],
    output_dir: str,
) -> None:
    """Save comparison summary to JSON."""
    summary = {}
    for model_key, result in results.items():
        summary[model_key] = {
            "overall_stability": result.aggregate_statistics.get(
                "overall_stability_score", 0
            ),
            "per_metric_stability": result.aggregate_statistics.get(
                "average_stability", {}
            ),
            "total_variants": result.aggregate_statistics.get(
                "total_variants_evaluated", 0
            ),
            "duration_seconds": getattr(result, "total_duration_seconds", 0.0),
        }

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "model_comparison_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nComparison summary saved to: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Multi-Run & Batch modes (Phase 5)
# ──────────────────────────────────────────────────────────────────────────────


def _create_pipeline(model_key: str, model_config: Optional[Dict] = None) -> Pipeline:
    """Helper to create a configured pipeline for a specific model."""
    cfg = model_config or MODEL_CONFIG
    pm = PerturbationManager(PERTURBATION_CONFIG)
    mr = create_model_runner(model_key, cfg)
    ev = Evaluator(
        embedding_model=EMBEDDING_CONFIG.get(
            "model_name", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    return Pipeline(perturbation_engine=pm, model_runner=mr, evaluator=ev)


def run_multirun_experiment(
    prompts: List[str],
    n_runs: int = 5,
    experiment_name: str = "multirun",
    model_key: str = "flan-t5-base",
    output_dir: str = "outputs",
) -> None:
    """Run an experiment multiple times with different seeds."""
    pipeline = _create_pipeline(model_key)
    runner = MultiRunRunner(pipeline, n_runs=n_runs)

    experiment = Experiment(
        name=experiment_name,
        prompts=prompts,
        model_key=model_key,
        n_runs=n_runs,
    )

    result = runner.run(experiment)
    saved_path = result.save(output_dir)
    print(f"\nMulti-run experiment saved to: {saved_path}")

    df_summary = result.to_summary_dataframe()
    df_summary.to_csv(os.path.join(output_dir, "multirun_summary.csv"), index=False)
    print(f"\n{df_summary.to_string(index=False)}")


def run_batch_experiments(
    tasks: List[str],
    models: List[str],
    n_runs: int = 1,
    output_dir: str = "outputs/batch",
) -> None:
    """Run a batch of experiments across multiple tasks and models."""
    batch = BatchRunner(
        pipeline_factory=_create_pipeline,
        output_dir=output_dir,
    )

    for task_name in tasks:
        task = create_task(task_name)
        prompts = task.get_base_prompts()[:2]  # Limit for demo purposes

        for model in models:
            exp = Experiment(
                name=f"{task_name}_{model}",
                prompts=prompts,
                model_key=model,
                task=task_name,
            )
            batch.add_experiment(exp, n_runs=n_runs)

    batch.run_all()


# ──────────────────────────────────────────────────────────────────────────────
# CLI argument parser
# ──────────────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="PSOS - Prompt Sensitivity & Output Stability Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --prompt "Explain machine learning"
  python main.py --mode pipeline --task question_answering
  python main.py --mode compare --models flan-t5-base gpt2
  python main.py --config experiments/my_experiment.json
  python main.py --list-models
  python main.py --list-tasks
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["legacy", "pipeline", "compare", "multirun", "batch"],
        default="legacy",
        help="Execution mode",
    )
    parser.add_argument(
        "--prompt", type=str, default=None, help="Single prompt (legacy mode)"
    )
    parser.add_argument(
        "--prompts", nargs="+", type=str, default=None, help="Multiple prompts"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Experiment config JSON file"
    )
    parser.add_argument(
        "--name", type=str, default="default_experiment", help="Experiment name"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Output directory"
    )
    parser.add_argument(
        "--n-runs", type=int, default=3, help="Number of runs for multirun mode"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="flan-t5-base",
        help="Model key for pipeline mode (e.g., flan-t5-base, gpt2)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=str,
        default=None,
        help="Models for comparison mode (e.g., flan-t5-base gpt2)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="question_answering",
        help="NLP task (question_answering, summarization, code_generation, sentiment_analysis)",
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List available models"
    )
    parser.add_argument(
        "--list-tasks", action="store_true", help="List available tasks"
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    # Info commands
    if args.list_models:
        print("\nAvailable Models:")
        for key, desc in list_available_models().items():
            print(f"  {key:20s} → {desc}")
        exit(0)

    if args.list_tasks:
        print("\nAvailable Tasks:")
        for key, desc in list_tasks().items():
            print(f"  {key:25s} → {desc[:70]}")
        exit(0)

    # Config file mode
    if args.config:
        exp_config = ExperimentConfig.load(args.config)
        prompts = (
            exp_config.prompts or DEFAULT_PROMPTS.get("question_answering", [])[:2]
        )
        run_pipeline_experiment(
            prompts=prompts,
            experiment_name=exp_config.name,
            output_dir=exp_config.output_dir,
        )

    # Model comparison mode
    elif args.mode == "compare":
        models = args.models or ["flan-t5-small", "flan-t5-base"]
        task = create_task(args.task)
        prompts = args.prompts or task.get_base_prompts()[:3]
        run_model_comparison(
            prompts=prompts,
            model_keys=models,
            experiment_name=args.name,
            output_dir=args.output_dir,
        )

    # Pipeline mode
    elif args.mode == "pipeline":
        task = create_task(args.task)
        prompts = args.prompts or task.get_base_prompts()[:3]
        run_pipeline_experiment(
            prompts=prompts,
            experiment_name=args.name,
            model_key=args.model,
            output_dir=args.output_dir,
        )

    # Multirun mode
    elif args.mode == "multirun":
        task = create_task(args.task)
        prompts = args.prompts or task.get_base_prompts()[:2]
        run_multirun_experiment(
            prompts=prompts,
            n_runs=args.n_runs,
            experiment_name=args.name,
            model_key=args.model,
            output_dir=args.output_dir,
        )

    # Batch mode
    elif args.mode == "batch":
        models = args.models or ["flan-t5-small", "gpt2"]
        tasks = (
            [args.task]
            if args.task != "question_answering"
            else ["question_answering", "summarization"]
        )
        run_batch_experiments(
            tasks=tasks,
            models=models,
            n_runs=args.n_runs if args.n_runs > 1 else 1,
            output_dir=args.output_dir,
        )

    # Legacy mode
    else:
        test_prompts = (
            [args.prompt]
            if args.prompt
            else ["Explain what machine learning is to a five year old"]
        )
        for prompt in test_prompts:
            df, variance, stats, results = run_experiment(
                prompt=prompt,
                perturbation_types=["lexical", "syntactic", "semantic"],
                model_config=MODEL_CONFIG,
                embedding_config=EMBEDDING_CONFIG,
            )
            print("\n" + "-" * 80 + "\n")
