import streamlit as st
import pandas as pd
import os
from config import MODEL_CONFIG, PERTURBATION_CONFIG
from prompt_manager import PromptManager
from model_runner import ModelRunner
from evaluator import Evaluator


st.set_page_config(
    page_title="Prompt Sensitivity Analyzer", page_icon="", layout="wide"
)

st.title("Prompt Sensitivity & Output Stability Analyzer")
st.markdown(
    """
This tool analyzes how sensitive LLMs are to prompt variations based on research methodology.
It generates lexical, syntactic, and semantic perturbations and evaluates output stability.
**Configuration:** temperature=0.0, top_p=0.95, max_tokens=512 (matching paper specifications)
"""
)


@st.cache_resource
def get_model_runner():
    return ModelRunner(MODEL_CONFIG)


@st.cache_resource
def get_evaluator():
    return Evaluator()


def main():
    with st.sidebar:
        st.header("Configuration")

        selected_types = st.multiselect(
            "Perturbation Types",
            options=["lexical", "syntactic", "semantic"],
            default=["lexical", "syntactic", "semantic"],
        )

        st.subheader("Model Settings")
        st.write(f"Model: {MODEL_CONFIG['model_name']}")
        st.write(f"Temperature: {MODEL_CONFIG['temperature']}")
        st.write(f"Top-p: {MODEL_CONFIG['top_p']}")
        st.write(f"Max tokens: {MODEL_CONFIG['max_new_tokens']}")
        st.write(f"do_sample: {MODEL_CONFIG['do_sample']}")

    prompt = st.text_area(
        "Enter your prompt:",
        height=100,
        value="Why is prompt sensitivity important in AI?",
    )

    if st.button("Run Analysis", type="primary"):
        if not prompt.strip():
            st.error("Please enter a prompt")
            return

        with st.spinner("Generating prompt variants..."):
            pm = PromptManager(PERTURBATION_CONFIG)
            variants = pm.generate_variants(prompt, selected_types)

        st.subheader("Generated Prompt Variants")
        cols = st.columns(3)
        for i, (vt, vp) in enumerate(variants.items()):
            with cols[i % 3]:
                st.text_area(vt, value=vp, height=60, key=f"var_{vt}")

        with st.spinner("Running model inference..."):
            mr = get_model_runner()
            mr.load_model()
            results = mr.run_variants(variants)

        st.subheader("Model Responses")
        for vt, data in results.items():
            with st.expander(f"{vt.capitalize()} Response"):
                st.markdown(f"**Prompt:** {data['prompt']}")
                st.markdown(f"**Response:** {data['response']}")

        with st.spinner("Evaluating results..."):
            ev = get_evaluator()
            df = ev.evaluate_all_variants(results)
            variance = ev.calculate_variance(df)
            stats = ev.calculate_statistical_significance(df)

        st.subheader("Evaluation Metrics")
        available_cols = [
            "variant_type",
            "bleu",
            "rouge-1",
            "rouge-2",
            "rouge-l",
            "chrf",
            "cosine_similarity",
            "edit_distance",
        ]
        available_cols = [c for c in available_cols if c in df.columns]
        display_df = df[available_cols]

        def highlight_original(row):
            if row["variant_type"] == "original":
                return ["background-color: #90EE90"] * len(row)
            return [""] * len(row)

        st.dataframe(
            display_df.style.format(
                "{:.4f}", subset=[c for c in available_cols if c != "variant_type"]
            ).apply(highlight_original, axis=1)
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Variance Analysis (Higher = More Sensitive)")
            var_metrics = [
                k for k in variance.keys() if "_variance" in k and "_std" not in k
            ]
            if var_metrics:
                var_data = {
                    k.replace("_variance", ""): variance[k] for k in var_metrics
                }
                var_df = pd.DataFrame([var_data]).T.reset_index()
                var_df.columns = ["Metric", "Variance"]
                st.dataframe(
                    var_df.sort_values("Variance", ascending=False).style.format(
                        "{:.6f}", subset=["Variance"]
                    )
                )

        with col2:
            st.subheader("Stability Score (Higher = More Stable)")
            if stats:
                stability_scores = {
                    k: v.get("stability_score", 0)
                    for k, v in stats.items()
                    if "stability_score" in v
                }
                if stability_scores:
                    avg_stability = sum(stability_scores.values()) / len(
                        stability_scores
                    )
                    st.metric(
                        "Average Stability",
                        f"{avg_stability:.4f}",
                        delta="Stable" if avg_stability > 0.5 else "Sensitive",
                        delta_color="normal" if avg_stability > 0.5 else "inverse",
                    )

                    st.write("**Per-Metric Stability:**")
                    for metric, score in sorted(
                        stability_scores.items(), key=lambda x: x[1]
                    ):
                        st.write(f"  {metric}: {score:.4f}")

        st.subheader("Visualizations")
        viz_cols = st.columns(2)
        with viz_cols[0]:
            if os.path.exists("outputs/metrics_comparison.png"):
                st.image(
                    "outputs/metrics_comparison.png",
                    caption="Metric Comparison by Variant",
                    use_container_width=True,
                )
        with viz_cols[1]:
            if os.path.exists("outputs/variance_analysis.png"):
                st.image(
                    "outputs/variance_analysis.png",
                    caption="Variance Analysis",
                    use_container_width=True,
                )

        viz_cols2 = st.columns(2)
        with viz_cols2[0]:
            if os.path.exists("outputs/perturbation_comparison.png"):
                st.image(
                    "outputs/perturbation_comparison.png",
                    caption="Perturbation Type Comparison",
                    use_container_width=True,
                )
        with viz_cols2[1]:
            if os.path.exists("outputs/correlation_matrix.png"):
                st.image(
                    "outputs/correlation_matrix.png",
                    caption="Metric Correlation Matrix",
                    use_container_width=True,
                )

        st.subheader("Key Findings")
        if stats:
            most_sensitive = min(stability_scores.items(), key=lambda x: x[1])
            most_stable = max(stability_scores.items(), key=lambda x: x[1])
            st.info(
                f"""
            **Analysis Summary:**
            - Most Sensitive Metric: {most_sensitive[0]} (score: {most_sensitive[1]:.4f})
            - Most Stable Metric: {most_stable[0]} (score: {most_stable[1]:.4f})
            - Overall Stability: {"High" if avg_stability > 0.5 else "Moderate" if avg_stability > 0.3 else "Low"}
            """
            )

        csv = df.to_csv(index=False)
        st.download_button("Download Results CSV", csv, "results.csv", "text/csv")


if __name__ == "__main__":
    main()
