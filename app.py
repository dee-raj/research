"""
PSOS -- Professional Multi-Page Streamlit Dashboard

Pages:
  1. Home: Overview + quick launcher
  2. Experiment: Configure & run single experiments
  3. Results: Interactive charts & tables
  4. Statistical: Significance tests & effect sizes
  5. Cross-Model Comparison: flan-t5-large vs GPT-2 side-by-side
  6. Prompt Library: Browse/manage curated prompts

Usage:
    streamlit run app.py
"""

from torch._inductor.config import fallback_embedding_bag_byte_unpack
import os
import json
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import streamlit as st
import pandas as pd
import numpy as np

from config import MODEL_CONFIG, PERTURBATION_CONFIG, EMBEDDING_CONFIG
from src.perturbations.manager import PerturbationManager
from src.models.seq2seq import Seq2SeqRunner
from src.models.factory import create_model_runner, list_available_models
from src.evaluation.evaluator import Evaluator
from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
from src.visualization.charts import create_visualizations
from src.config.defaults import DEFAULT_PROMPTS
from src.tasks.factory import create_task, list_tasks

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PSOS - LLM Prompt Sensitivity & Stability Analyzer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Meta tags for SEO (for Hugging Face Spaces, GitHub, etc.)
st.markdown(
    """
    <head>
    <title>PSOS - Prompt Sensitivity Analyzer for LLMs</title>

    <meta name="description" content="Analyze prompt sensitivity and robustness of LLMs like GPT-2 and Flan-T5 using statistical evaluation, perturbations, and NLP metrics.">

    <meta name="keywords" content="LLM evaluation, prompt engineering, GPT-2, Flan-T5, NLP research, prompt robustness, AI evaluation tool">

    <meta name="author" content="Dhurbaraj N. Joshi">

    <meta name="robots" content="index, follow">

    <!-- Open Graph (for LinkedIn, WhatsApp, etc.) -->
    <meta property="og:title" content="PSOS - LLM Prompt Sensitivity Analyzer">
    <meta property="og:description" content="Evaluate how robust large language models are to prompt changes using statistical analysis.">
    <meta property="og:type" content="website">
    <meta property="og:url" content="https://research.dhurbarajjoshi.in">
    <meta property="og:image" content="https://research.dhurbarajjoshi.in/preview.png">

    </head>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <script type="application/ld+json">
    {
    "@context": "https://schema.org",
    "@type": "SoftwareApplication",
    "name": "PSOS - Prompt Sensitivity Analyzer",
    "applicationCategory": "AI Research Tool",
    "operatingSystem": "Web",
    "description": "A research tool for analyzing prompt sensitivity and robustness in LLMs using perturbations and statistical evaluation.",
    "author": {
        "@type": "Person",
        "name": "Dhurbaraj N. Joshi"
    }
    }
    </script>
    """,
    unsafe_allow_html=True,
)

st.title("PSOS - Prompt Sensitivity & Output Stability Analyzer")

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #333;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model_runner_cached(model_key: str):
    cfg = MODEL_CONFIG.copy()
    # Remove model_name so it doesn't override the factory-resolved model ID
    cfg.pop("model_name", None)
    runner = create_model_runner(model_key, cfg)
    return runner


@st.cache_resource
def get_evaluator_cached():
    return Evaluator(
        embedding_model=EMBEDDING_CONFIG.get(
            "model_name", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        enable_meteor=True,
        enable_psi=True,
    )


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔬 PSOS")
    st.caption("Prompt Sensitivity & Output Stability Analyzer")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "🧪 Experiment",
            "📊 Results Explorer",
            "🔬 Statistical Analysis",
            "⚔️ Cross-Model Comparison",
            "📋 Prompt Library",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("MSc CS Research Project")
    st.caption("Dhurbaraj N. Joshi")
    st.caption("mail@dhurbarajjoshi.in")
    st.divider()


# ===================================================================
# PAGE: HOME
# ===================================================================
if page == "🏠 Home":
    st.markdown(
        '<p class="main-header">Prompt Sensitivity & Output Stability Analyzer</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-header">An empirical framework for analyzing how prompt perturbations affect LLM outputs</p>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Perturbation Types",
            "15",
            help="Lexical + Syntactic + Semantic + Adversarial",
        )
    with col2:
        st.metric(
            "Evaluation Metrics", "10+", help="BLEU, ROUGE, chrF, METEOR, PSI, etc."
        )
    with col3:
        st.metric(
            "Statistical Tests", "5", help="t-test, ANOVA, Cohen's d, CI, Bonferroni"
        )
    with col4:
        st.metric(
            "NLP Tasks",
            str(len(list_tasks())),
            help="QA, Summarization, Code Gen, Sentiment",
        )

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Quick Start")
        st.markdown(
            """
        1. Navigate to **Experiment** to run an analysis
        2. Choose a prompt from the **Prompt Library** or write your own
        3. Select perturbation types and model
        4. View results in **Results Explorer**
        5. Dig into statistics in **Statistical Analysis**
        """
        )

    with c2:
        st.subheader("Architecture")
        st.markdown(
            """
        | Component | Description |
        |-----------|-------------|
        | **Perturbations** | Lexical, Syntactic, Semantic, Adversarial |
        | **Models** | Seq2Seq (Flan-T5) & Causal (GPT-2) |
        | **Metrics** | BLEU, ROUGE, chrF, METEOR, Cosine, PSI |
        | **Statistics** | t-test, ANOVA, Cohen's d, CI |
        | **Optimization** | Ranking, Ensembling, Auto-Refine |
        """
        )

    # Show recent results if available
    if os.path.exists("outputs/evaluation_results.csv"):
        st.divider()
        st.subheader("Recent Results")
        try:
            recent_df = pd.read_csv("outputs/evaluation_results.csv")
            st.dataframe(recent_df.head(10), use_container_width=True)
        except Exception:
            pass

    st.divider()
    st.subheader("What is PSOS?")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            PSOS (Prompt Sensitivity & Output Stability Analyzer) is a research framework for evaluating how robust large language models are to **prompt perturbations**.

            ### Key Features
            - Prompt perturbation (**lexical, syntactic, semantic, adversarial**)
            - Evaluation metrics (**BLEU, ROUGE, METEOR, PSI**)
            - Statistical testing (**t-test, ANOVA, effect size**)
            - Cross-model comparison (**Flan-T5 vs GPT-2**)
            - Prompt library for NLP tasks
            """
        )

    with col2:
        st.subheader("How it works?")
        st.markdown(
            """
            PSOS uses a pipeline or framework to evaluate the robustness of large language models to prompt perturbations:

            1. **Perturbation**: Generates variants of the input prompt
            2. **Inference**: Runs the model with each variant
            3. **Evaluation**: Calculates metrics to compare outputs
            4. **Analysis**: Provides statistical tests and visualizations
            """
        )

    st.divider()

    st.subheader("Why is PSOS needed?", text_alignment="center")
    st.markdown(
        """
            Large language models (LLMs) are powerful but can be sensitive to small changes in the input prompt. 
            This can lead to inconsistent or unreliable outputs. PSOS helps identify these vulnerabilities and provides insights into how to make LLMs more robust.
        """,
        unsafe_allow_html=True,
        text_alignment="justify",
    )

    # Author block
    st.markdown(
        """
    <div style='display: flex; align-items: center; gap: 10px; margin-top: 60px; padding: 15px; background: rgba(100,180,200,0.2); border-radius: 10px; border: 1px solid rgba(255,255,255,0.1); align-content: center; justify-content: center'>
        <span style='font-size: 2rem;'>🔬</span>
        <h2 style='margin: 0; text-align: center; width: 100%'>Presented By: Dhurbaraj N. Joshi</h2>
    </div>
    """,
        unsafe_allow_html=True,
    )


# ===================================================================
# PAGE: EXPERIMENT
# ===================================================================
elif page == "🧪 Experiment":
    st.markdown('<p class="main-header">Run Experiment</p>', unsafe_allow_html=True)

    with st.sidebar:
        st.subheader("Model")
        available_models = list_available_models()
        model_key = st.selectbox("Select Model", list(available_models.keys()), index=0)
        st.caption(available_models[model_key])

        st.subheader("Perturbation Types")
        use_lexical = st.checkbox("Lexical", value=True)
        use_syntactic = st.checkbox("Syntactic", value=True)
        use_semantic = st.checkbox("Semantic", value=True)
        use_adversarial = st.checkbox("Adversarial", value=False)

        selected_types = []
        if use_lexical:
            selected_types.append("lexical")
        if use_syntactic:
            selected_types.append("syntactic")
        if use_semantic:
            selected_types.append("semantic")
        if use_adversarial:
            selected_types.append("adversarial")

    # Task and prompt selection
    col1, col2 = st.columns([1, 2])
    with col1:
        task_name = st.selectbox(
            "NLP Task",
            list(list_tasks().keys()),
            format_func=lambda x: x.replace("_", " ").title(),
        )
    with col2:
        task = create_task(task_name)
        preset = st.selectbox("Preset Prompts", ["Custom"] + task.get_base_prompts())

    prompt = st.text_area(
        "Enter your prompt:",
        value=(
            preset
            if preset != "Custom"
            else "Explain what machine learning is to a five year old"
        ),
        height=100,
    )

    if st.button("Run Analysis", type="primary", use_container_width=True):
        if not prompt.strip():
            st.error("Please enter a prompt")
        elif not selected_types:
            st.error("Select at least one perturbation type")
        else:
            progress = st.progress(0, "Starting...")

            # Step 1: Perturbations
            progress.progress(10, "Generating perturbation variants...")
            pm = PerturbationManager(PERTURBATION_CONFIG)
            variants = pm.generate_variants(prompt, selected_types)

            with st.expander(f"Generated {len(variants)} Variants", expanded=False):
                for vt, vp in variants.items():
                    st.text_area(
                        vt, value=vp, height=50, key=f"var_{vt}", disabled=True
                    )

            # Step 2: Inference
            progress.progress(30, "Loading model and running inference...")
            runner = get_model_runner_cached(model_key)
            runner.load_model()
            results = runner.run_variants(variants)

            with st.expander("Model Responses", expanded=False):
                for vt, data in results.items():
                    st.markdown(f"**{vt}:** {data['response'][:200]}")

            # Step 3: Evaluation
            progress.progress(60, "Computing evaluation metrics...")
            ev = get_evaluator_cached()
            df = ev.evaluate_all_variants(results)
            variance = ev.calculate_variance(df)
            stats = ev.calculate_statistical_significance(df)

            # Step 4: Display
            progress.progress(80, "Rendering results...")

            st.subheader("Evaluation Metrics")
            metric_cols = [
                c for c in df.columns if c not in ["prompt", "response", "variant_type"]
            ]
            display_df = df[
                ["variant_type"] + [c for c in metric_cols if c in df.columns]
            ]

            def highlight_row(row):
                if row["variant_type"] == "original":
                    return ["background-color: rgba(46,204,113,0.2)"] * len(row)
                return [""] * len(row)

            st.dataframe(
                display_df.style.apply(highlight_row, axis=1).format(
                    "{:.4f}", subset=[c for c in metric_cols if c in display_df.columns]
                ),
                use_container_width=True,
            )

            # Stability metrics
            st.subheader("Stability Analysis")
            c1, c2, c3 = st.columns(3)

            stability_scores = {}
            if stats:
                stability_scores = {
                    k: v.get("stability_score", 0)
                    for k, v in stats.items()
                    if isinstance(v, dict) and "stability_score" in v
                }

            if stability_scores:
                avg = sum(stability_scores.values()) / len(stability_scores)
                with c1:
                    st.metric(
                        "Overall Stability",
                        f"{avg:.4f}",
                        delta="Stable" if avg > 0.5 else "Sensitive",
                        delta_color="normal" if avg > 0.5 else "inverse",
                    )
                with c2:
                    best = max(stability_scores, key=stability_scores.get)
                    st.metric("Most Stable", best, f"{stability_scores[best]:.4f}")
                with c3:
                    worst = min(stability_scores, key=stability_scores.get)
                    st.metric("Most Sensitive", worst, f"{stability_scores[worst]:.4f}")

            # Visualizations
            progress.progress(90, "Generating visualizations...")
            create_visualizations(df, variance, output_dir="outputs", prompt=prompt)

            st.subheader("Visualizations")
            viz_col1, viz_col2 = st.columns(2)
            with viz_col1:
                if os.path.exists("outputs/metrics_comparison.png"):
                    st.image("outputs/metrics_comparison.png", use_container_width=True)
                if os.path.exists("outputs/perturbation_comparison.png"):
                    st.image(
                        "outputs/perturbation_comparison.png", use_container_width=True
                    )
            with viz_col2:
                if os.path.exists("outputs/variance_analysis.png"):
                    st.image("outputs/variance_analysis.png", use_container_width=True)
                if os.path.exists("outputs/correlation_matrix.png"):
                    st.image("outputs/correlation_matrix.png", use_container_width=True)

            # Save to session and file
            st.session_state["last_df"] = df
            st.session_state["last_variance"] = variance
            st.session_state["last_stats"] = stats
            df.to_csv("outputs/evaluation_results.csv", index=False)

            progress.progress(100, "Complete!")

            st.download_button(
                "Download Results CSV",
                df.to_csv(index=False),
                "psos_results.csv",
                "text/csv",
            )


# ===================================================================
# PAGE: RESULTS EXPLORER
# ===================================================================
elif page == "📊 Results Explorer":
    st.markdown('<p class="main-header">Results Explorer</p>', unsafe_allow_html=True)

    # Load from session or file
    df = st.session_state.get("last_df", None)
    if df is None and os.path.exists("outputs/evaluation_results.csv"):
        try:
            df = pd.read_csv("outputs/evaluation_results.csv")
        except Exception:
            pass

    if df is None:
        st.info("No results available. Run an experiment first.")
    else:
        st.subheader("Full Results Table")
        st.dataframe(df, use_container_width=True)

        st.divider()

        metric_cols = [
            c
            for c in df.columns
            if c
            not in [
                "variant_type",
                "prompt",
                "response",
                "experiment_id",
                "model",
                "task",
                "base_prompt",
                "generation_time_ms",
            ]
        ]

        if metric_cols:
            st.subheader("Metric Distribution")
            selected_metric = st.selectbox("Select Metric", metric_cols)

            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 5))
            vals = df[selected_metric].dropna()
            variant_labels = df["variant_type"].tolist()[: len(vals)]

            colors = []
            for v in variant_labels:
                if v == "original":
                    colors.append("#2ecc71")
                elif "lexical" in v:
                    colors.append("#3498db")
                elif "syntactic" in v:
                    colors.append("#e74c3c")
                elif "semantic" in v:
                    colors.append("#9b59b6")
                elif "adversarial" in v:
                    colors.append("#e67e22")
                else:
                    colors.append("#95a5a6")

            ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", alpha=0.85)
            ax.set_xticks(range(len(variant_labels)))
            ax.set_xticklabels(
                [v[:15] for v in variant_labels], rotation=45, ha="right", fontsize=8
            )
            ax.set_ylabel(selected_metric)
            ax.set_title(f"{selected_metric} across variants")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Existing visualizations
        st.subheader("Saved Visualizations")
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            if os.path.exists("outputs/metrics_comparison.png"):
                st.image("outputs/metrics_comparison.png", use_container_width=True)
        with img_col2:
            if os.path.exists("outputs/correlation_matrix.png"):
                st.image("outputs/correlation_matrix.png", use_container_width=True)


# ===================================================================
# PAGE: STATISTICAL ANALYSIS
# ===================================================================
elif page == "🔬 Statistical Analysis":
    st.markdown(
        '<p class="main-header">Statistical Analysis</p>', unsafe_allow_html=True
    )

    df = st.session_state.get("last_df", None)
    if df is None and os.path.exists("outputs/evaluation_results.csv"):
        try:
            df = pd.read_csv("outputs/evaluation_results.csv")
        except Exception:
            pass

    if df is None:
        st.info("No results available. Run an experiment first.")
    else:
        analyzer = AdvancedStatisticalAnalyzer()
        analysis = analyzer.full_analysis(df)

        # T-Tests
        st.subheader("Paired t-Tests")
        st.caption("H0: Variant scores are not significantly different from original")
        t_tests = analysis.get("paired_t_tests", {})
        if t_tests:
            t_rows = []
            for metric, result in t_tests.items():
                t_rows.append(
                    {
                        "Metric": metric,
                        "t-statistic": f"{result['t_statistic']:.4f}",
                        "p-value": f"{result['p_value']:.6f}",
                        "Significant": "Yes" if result["significant"] else "No",
                        "Variant Mean": f"{result['variant_mean']:.4f}",
                        "Original": f"{result['original_value']:.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(t_rows), use_container_width=True)

        st.divider()

        # ANOVA
        st.subheader("One-Way ANOVA")
        st.caption("Comparing metric scores across perturbation categories")
        anova = analysis.get("one_way_anova", {})
        if anova:
            a_rows = []
            for metric, result in anova.items():
                a_rows.append(
                    {
                        "Metric": metric,
                        "F-statistic": f"{result['f_statistic']:.4f}",
                        "p-value": f"{result['p_value']:.6f}",
                        "Significant": "Yes" if result["significant"] else "No",
                        "Groups": result.get("n_groups", 0),
                    }
                )
            st.dataframe(pd.DataFrame(a_rows), use_container_width=True)

        st.divider()

        # Effect Sizes
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Effect Sizes (Cohen's d)")
            effects = analysis.get("effect_sizes", {})
            if effects:
                e_rows = []
                for metric, result in effects.items():
                    e_rows.append(
                        {
                            "Metric": metric,
                            "Cohen's d": f"{result['cohens_d']:.4f}",
                            "Effect": result["effect_size"],
                        }
                    )
                st.dataframe(pd.DataFrame(e_rows), use_container_width=True)

        with col2:
            st.subheader("95% Confidence Intervals")
            ci = analysis.get("confidence_intervals", {})
            if ci:
                ci_rows = []
                for metric, result in ci.items():
                    ci_rows.append(
                        {
                            "Metric": metric,
                            "Mean": f"{result['mean']:.4f}",
                            "CI Lower": f"{result['ci_lower']:.4f}",
                            "CI Upper": f"{result['ci_upper']:.4f}",
                        }
                    )
                st.dataframe(pd.DataFrame(ci_rows), use_container_width=True)

        # Summary
        st.divider()
        st.subheader("Summary")
        summary = analysis.get("summary", {})
        for key, text in summary.items():
            st.info(text)

        # Save
        with open("outputs/advanced_statistical_analysis.json", "w") as f:
            json.dump(analysis, f, indent=2, default=str)
        st.download_button(
            "Download Statistical Report",
            json.dumps(analysis, indent=2, default=str),
            "statistical_analysis.json",
            "application/json",
        )


# ===================================================================
# PAGE: CROSS-MODEL COMPARISON
# ===================================================================
elif page == "⚔️ Cross-Model Comparison":
    st.markdown(
        '<p class="main-header">Cross-Model Comparison</p>', unsafe_allow_html=True
    )
    st.caption(
        "Select multiple models, run them on the same prompts, and compare output stability side-by-side."
    )

    COMPARE_PROMPTS = [
        "Explain what machine learning is to a five year old",
        "What is the difference between supervised and unsupervised learning?",
    ]

    available_models = list(list_available_models().keys())

    with st.sidebar:
        st.subheader("Cross-Model Settings")
        selected_models = st.multiselect(
            "Models to Compare",
            options=available_models,
            default=(
                ["flan-t5-base", "gpt2"]
                if "flan-t5-base" in available_models and "gpt2" in available_models
                else available_models[:2]
            ),
        )
        cm_perturbation_types = ["lexical", "syntactic", "semantic"]
        st.info(
            f"Total Models {len(available_models)} are available.  Select models to compare in the sidebar."
        )

    COMPARE_MODELS = selected_models
    if len(COMPARE_MODELS) < 2:
        st.warning("Please select at least 2 models to compare in the sidebar.")
        st.stop()

    default_prompts_str = "\n".join(COMPARE_PROMPTS)
    prompts_input = st.text_area(
        "Enter prompts to compare (one per line):",
        value=default_prompts_str,
        height=100,
    )

    prompts_to_run = [p.strip() for p in prompts_input.split("\n") if p.strip()]

    if not prompts_to_run:
        st.warning("Please enter at least one prompt.")
        st.stop()

    st.info(
        f"**Models:** {', '.join(COMPARE_MODELS)}  ·  **Total Prompts:** {len(prompts_to_run)}"
    )

    def _color_cells(val):
        """Green-tint for high scores, red-tint for low."""
        try:
            v = float(val)
            if v >= 0.7:
                return "background-color: rgba(46,204,113,0.25)"
            elif v <= 0.3:
                return "background-color: rgba(231,76,60,0.20)"
        except (ValueError, TypeError):
            pass
        return ""

    if st.button(
        "Run Cross-Model Comparison",
        type="primary",
        use_container_width=True,
        help="Run multiple models on the same prompts and compare output stability side-by-side.",
    ):
        import matplotlib.pyplot as plt

        all_model_dfs = {}
        progress = st.progress(0, "Initializing...")

        with st.expander("Execution Logs", expanded=True):
            log_container = st.empty()
            log_text = ""

            for m_idx, model_key in enumerate(COMPARE_MODELS):
                progress.progress(
                    int((m_idx / len(COMPARE_MODELS)) * 80),
                    f"Running {model_key}...",
                )

                runner = get_model_runner_cached(model_key)
                runner.load_model()
                ev = get_evaluator_cached()
                pm = PerturbationManager(PERTURBATION_CONFIG)

                prompt_dfs = []
                for p_idx, prompt in enumerate(prompts_to_run):
                    log_text += f"⏳ **[{model_key}]** Processing prompt {p_idx+1}/{len(prompts_to_run)}: _{prompt[:50]}..._\n\n"
                    log_container.markdown(log_text)

                    variants = pm.generate_variants(prompt, cm_perturbation_types)
                    log_text += f"&nbsp;&nbsp;&nbsp;&nbsp;↳ Generated {len(variants)} perturbed variants. Running inference...\n\n"
                    log_container.markdown(log_text)

                    results = runner.run_variants(variants)
                    df_eval = ev.evaluate_all_variants(results)
                    df_eval["base_prompt"] = prompt[:50]
                    prompt_dfs.append(df_eval)

                combined = pd.concat(prompt_dfs, ignore_index=True)
                all_model_dfs[model_key] = combined
                log_text += f"✅ **[{model_key}]** Complete. Total evaluations: {len(combined)}\n\n---\n\n"
                log_container.markdown(log_text)

        progress.progress(85, "Building comparison...")

        # ---- Aggregate per-model mean metrics ----
        KEY_METRICS = [
            "bleu",
            "rouge-1",
            "rouge-l",
            "cosine_similarity",
            "edit_distance",
        ]
        summary_rows = []
        for model_key, mdf in all_model_dfs.items():
            avail = [m for m in KEY_METRICS if m in mdf.columns]
            row = {"Model": model_key}
            for metric in avail:
                vals = mdf.loc[mdf["variant_type"] != "original", metric].dropna()
                row[metric] = round(float(vals.mean()), 4) if len(vals) else 0.0
            summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows).set_index("Model")

        # ---- 1. Comparison Table ----
        st.subheader("📋 Comparison Table")

        st.dataframe(
            summary_df.style.map(_color_cells).format("{:.4f}"),
            use_container_width=True,
        )

        # ---- 2. Grouped Bar Chart ----
        st.subheader("📊 Metric Comparison Chart")
        avail_metrics = [m for m in KEY_METRICS if m in summary_df.columns]

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(avail_metrics))
        width = 0.35
        import matplotlib.cm as cm

        colors_map = cm.get_cmap("tab10", len(COMPARE_MODELS))
        model_colors = [colors_map(i) for i in range(len(COMPARE_MODELS))]

        for i, model_key in enumerate(COMPARE_MODELS):
            if model_key in summary_df.index:
                vals = [summary_df.loc[model_key, m] for m in avail_metrics]
                bars = ax.bar(
                    x + i * width,
                    vals,
                    width,
                    label=model_key,
                    color=model_colors[i],
                    alpha=0.88,
                    edgecolor="black",
                    linewidth=0.5,
                )
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.015,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        fontweight="bold",
                    )

        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(
            [m.replace("_", " ").title() for m in avail_metrics], fontsize=9
        )
        ax.set_ylabel("Mean Score (across perturbed variants)")
        ax.set_ylim(0, 1.15)
        ax.set_title(
            f"{' vs '.join(COMPARE_MODELS)} — Average Stability Metrics",
            fontweight="bold",
            fontsize=12,
        )
        ax.legend(loc="upper right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Save chart to outputs
        os.makedirs("outputs", exist_ok=True)
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        for i, model_key in enumerate(COMPARE_MODELS):
            if model_key in summary_df.index:
                vals = [summary_df.loc[model_key, m] for m in avail_metrics]
                ax2.bar(
                    x + i * width,
                    vals,
                    width,
                    label=model_key,
                    color=model_colors[i],
                    alpha=0.88,
                    edgecolor="black",
                    linewidth=0.5,
                )
        ax2.set_xticks(x + width / 2)
        ax2.set_xticklabels(
            [m.replace("_", " ").title() for m in avail_metrics], fontsize=9
        )
        ax2.set_ylabel("Mean Score")
        ax2.set_ylim(0, 1.15)
        ax2.set_title(
            f"{' vs '.join(COMPARE_MODELS)} — Average Stability Metrics",
            fontweight="bold",
        )
        ax2.legend()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        fig2.savefig("outputs/cross_model_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig2)

        # ---- 3. Auto-generated Analysis (3–4 lines) ----
        st.subheader("🔍 Analysis")

        # Compute per-model overall mean
        model_means = {}
        for model_key in COMPARE_MODELS:
            if model_key in summary_df.index:
                model_means[model_key] = summary_df.loc[model_key].mean()

        best_model = (
            max(model_means, key=model_means.get) if model_means else COMPARE_MODELS[0]
        )
        worst_model = (
            min(model_means, key=model_means.get) if model_means else COMPARE_MODELS[1]
        )
        diff = abs(model_means.get(best_model, 0) - model_means.get(worst_model, 0))

        # Find which metric has the biggest gap
        max_gap_metric = ""
        max_gap = 0.0
        for m in avail_metrics:
            if all(mk in summary_df.index for mk in COMPARE_MODELS):
                gap = abs(
                    summary_df.loc[COMPARE_MODELS[0], m]
                    - summary_df.loc[COMPARE_MODELS[1], m]
                )
                if gap > max_gap:
                    max_gap = gap
                    max_gap_metric = m

        analysis_lines = [
            f"**{best_model}** achieves a higher overall mean stability score "
            f"({model_means.get(best_model, 0):.4f}) compared to **{worst_model}** "
            f"({model_means.get(worst_model, 0):.4f}), a difference of {diff:.4f}.",
            f"The largest per-metric gap is in **{max_gap_metric.replace('_', ' ')}** "
            f"(Δ = {max_gap:.4f}), indicating that the two architectures diverge most "
            f"on this dimension of output consistency.",
            f"Different architectures (e.g., seq2seq vs causal) and training methods "
            f"(instruction-tuned vs foundational) typically produce varying degrees of "
            f"determinism, which is reflected in the stability spread above.",
            f"These results suggest that **architecture type and instruction tuning** are "
            f"significant factors in prompt sensitivity, consistent with the findings in "
            f"§5.1 of the PSOS paper.",
        ]

        for line in analysis_lines:
            st.markdown(f"- {line}")

        progress.progress(100, "Done!")

        # Store in session for other pages
        st.session_state["cross_model_summary"] = summary_df
        st.session_state["cross_model_details"] = all_model_dfs
        st.session_state["cross_model_analysis"] = analysis_lines

        # Save to filesystem for persistence
        os.makedirs("outputs", exist_ok=True)
        summary_df.to_csv("outputs/cross_model_comparison.csv")
        with open("outputs/cross_model_analysis.json", "w") as f:
            json.dump(analysis_lines, f)

        # Download buttons
        st.divider()
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                "Download Comparison CSV",
                summary_df.to_csv(),
                "cross_model_comparison.csv",
                "text/csv",
            )
        with dl_col2:
            if os.path.exists("outputs/cross_model_comparison.png"):
                with open("outputs/cross_model_comparison.png", "rb") as img_f:
                    st.download_button(
                        "Download Chart (PNG)",
                        img_f.read(),
                        "cross_model_comparison.png",
                        "image/png",
                    )

    # Show cached results if available
    elif "cross_model_summary" in st.session_state or os.path.exists(
        "outputs/cross_model_comparison.csv"
    ):
        import matplotlib.pyplot as plt

        if "cross_model_summary" not in st.session_state:
            try:
                st.session_state["cross_model_summary"] = pd.read_csv(
                    "outputs/cross_model_comparison.csv"
                ).set_index("Model")
                if os.path.exists("outputs/cross_model_analysis.json"):
                    with open("outputs/cross_model_analysis.json", "r") as f:
                        st.session_state["cross_model_analysis"] = json.load(f)
            except Exception:
                pass

        if "cross_model_summary" in st.session_state:
            summary_df = st.session_state["cross_model_summary"]
            KEY_METRICS = [
                "bleu",
                "rouge-1",
                "rouge-l",
                "cosine_similarity",
                "edit_distance",
                "psi",
            ]
            avail_metrics = [m for m in KEY_METRICS if m in summary_df.columns]

            st.subheader("📋 Comparison Table (cached)")
            st.dataframe(
                summary_df.style.map(_color_cells).format("{:.4f}"),
                use_container_width=True,
            )

            st.subheader("📊 Metric Comparison Chart (cached)")
            if os.path.exists("outputs/cross_model_comparison.png"):
                st.image("outputs/cross_model_comparison.png", use_container_width=True)

            if "cross_model_analysis" in st.session_state:
                st.subheader("🔍 Analysis (cached)")
                for line in st.session_state["cross_model_analysis"]:
                    st.markdown(f"- {line}")

            # Download buttons
            st.divider()
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "Download Comparison CSV",
                    summary_df.to_csv(),
                    "cross_model_comparison.csv",
                    "text/csv",
                    key="dl_csv_cached",
                )
            with dl_col2:
                if os.path.exists("outputs/cross_model_comparison.png"):
                    with open("outputs/cross_model_comparison.png", "rb") as img_f:
                        st.download_button(
                            "Download Chart (PNG)",
                            img_f.read(),
                            "cross_model_comparison.png",
                            "image/png",
                            key="dl_png_cached",
                        )


# ===================================================================
# PAGE: PROMPT LIBRARY
# ===================================================================
elif page == "📋 Prompt Library":
    st.markdown('<p class="main-header">Prompt Library</p>', unsafe_allow_html=True)
    st.caption("Curated prompts organized by NLP task")

    tasks = list_tasks()
    for task_name, description in tasks.items():
        with st.expander(
            f"{task_name.replace('_', ' ').title()} ({len(DEFAULT_PROMPTS.get(task_name, []))} prompts)"
        ):
            st.caption(description)
            prompts = DEFAULT_PROMPTS.get(task_name, [])
            for i, p in enumerate(prompts, 1):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.code(f"{i}. {p}", language="text")
                with col2:
                    if st.button("Copy and Use", key=f"use_{task_name}_{i}"):
                        st.session_state["prompt_input"] = p
                        st.toast(
                            f"Prompt copied! Switch to Experiment page.", icon="✅"
                        )

    # Load JSON datasets
    st.divider()
    st.subheader("Dataset Files")
    data_dir = "data/prompts"
    if os.path.exists(data_dir):
        for fname in os.listdir(data_dir):
            if fname.endswith(".json"):
                with st.expander(f"📄 {fname}"):
                    with open(os.path.join(data_dir, fname), "r") as f:
                        data = json.load(f)
                    st.json(data)
