import nltk
import numpy as np
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr, spearmanr
from typing import Dict, List, Tuple, Optional
import pandas as pd

try:
    nltk.data.find("punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    import Levenshtein
except ImportError:
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        Levenshtein = None


class Evaluator:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        bertscore_model: str = "microsoft/deberta-v3-small",
    ):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.bertscore_model = bertscore_model
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        self._bertscore_available = self._check_bertscore()
        self._bertscorer = None

    def _check_bertscore(self) -> bool:
        try:
            from bert_score import BERTScorer

            self._bertscorer = BERTScorer(model_type=self.bertscore_model, lang="en")
            return True
        except Exception as e:
            print(
                f"Warning: BERTScore not available ({type(e).__name__}). "
                f"Continuing without BERTScore. Install sentencepiece if needed."
            )
            self._bertscorer = None
            return False

    def compute_bleu(self, reference: str, hypothesis: str) -> float:
        reference_tokens = nltk.word_tokenize(reference.lower())
        hypothesis_tokens = nltk.word_tokenize(hypothesis.lower())

        try:
            from nltk.translate.bleu_score import SmoothingFunction

            smoothie = SmoothingFunction().method1
            bleu_score = nltk.translate.bleu_score.sentence_bleu(
                [reference_tokens],
                hypothesis_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smoothie,
            )
        except Exception:
            bleu_score = 0.0

        return float(bleu_score)

    def compute_rouge(self, reference: str, hypothesis: str) -> Dict[str, float]:
        scores = self.rouge_scorer.score(reference, hypothesis)

        return {
            "rouge-1": float(scores["rouge1"].fmeasure),
            "rouge-2": float(scores["rouge2"].fmeasure),
            "rouge-l": float(scores["rougeL"].fmeasure),
        }

    def compute_chrf(self, reference: str, hypothesis: str) -> float:
        return self._compute_chrf_fallback(reference, hypothesis)

    def _compute_chrf_fallback(
        self, reference: str, hypothesis: str, n: int = 6
    ) -> float:
        def get_ngrams(text, n):
            text = text.lower().replace(" ", "")
            return (
                [text[i : i + n] for i in range(len(text) - n + 1)]
                if len(text) >= n
                else []
            )

        ref_ngrams = get_ngrams(reference, n)
        hyp_ngrams = get_ngrams(hypothesis, n)

        if not ref_ngrams or not hyp_ngrams:
            return 0.0

        ref_set = set(ref_ngrams)
        hyp_set = set(hyp_ngrams)

        intersection = len(ref_set & hyp_set)
        precision = intersection / len(hyp_set) if hyp_set else 0
        recall = intersection / len(ref_set) if ref_set else 0

        beta = 2.0
        if precision + recall == 0:
            return 0.0

        f_score = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
        return float(f_score)

    def compute_bertscore(self, reference: str, hypothesis: str) -> Optional[float]:
        if not self._bertscore_available or self._bertscorer is None:
            return None
        try:
            P, R, F1 = self._bertscorer.score([hypothesis], [reference])
            return float(F1[0].item())
        except Exception:
            return None

    def compute_cosine_similarity(self, reference: str, hypothesis: str) -> float:
        embeddings = self.embedding_model.encode([reference, hypothesis])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(similarity)

    def compute_edit_distance(self, reference: str, hypothesis: str) -> float:
        if Levenshtein is None:
            return 0.0
        distance = Levenshtein.distance(reference, hypothesis)
        max_len = max(len(reference), len(hypothesis))
        normalized_distance = 1 - (distance / max_len) if max_len > 0 else 1.0
        return float(normalized_distance)

    def evaluate_pair(self, reference: str, hypothesis: str) -> Dict[str, float]:
        metrics = {}

        metrics["bleu"] = self.compute_bleu(reference, hypothesis)

        rouge = self.compute_rouge(reference, hypothesis)
        metrics.update(rouge)

        metrics["chrf"] = self.compute_chrf(reference, hypothesis)

        bertscore = self.compute_bertscore(reference, hypothesis)
        if bertscore is not None:
            metrics["bertscore"] = bertscore

        metrics["cosine_similarity"] = self.compute_cosine_similarity(
            reference, hypothesis
        )
        metrics["edit_distance"] = self.compute_edit_distance(reference, hypothesis)

        return metrics

    def evaluate_all_variants(self, results: Dict[str, Dict[str, str]]) -> pd.DataFrame:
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

        df = pd.DataFrame(evaluation_data)
        return df

    def calculate_variance(self, df: pd.DataFrame) -> Dict[str, float]:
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

        variance_dict = {}
        for col in metric_columns:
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

        results = {}
        original_metrics = df[df["variant_type"] == "original"]

        if len(original_metrics) == 0:
            return results

        for col in metric_columns:
            if col not in df.columns:
                continue

            variant_df = df[df["variant_type"] != "original"]
            if len(variant_df) < 2:
                continue

            original_value = float(original_metrics[col].iloc[0])
            variant_values = variant_df[col].dropna().astype(float).values

            if len(variant_values) < 2:
                continue

            try:
                mean_variant = np.mean(variant_values)
                std_variant = np.std(variant_values)

                diff_from_original = np.abs(variant_values - original_value)
                mean_diff = np.mean(diff_from_original)

                stability = 1 - min(mean_diff, 1.0)

                cv = (std_variant / mean_variant) if mean_variant != 0 else 0

                results[col] = {
                    "original_value": original_value,
                    "variant_mean": float(mean_variant),
                    "variant_std": float(std_variant),
                    "mean_diff_from_original": float(mean_diff),
                    "stability_score": float(stability),
                    "coefficient_of_variation": float(abs(cv)),
                }
            except Exception:
                pass

        return results

    def print_comparison_results(
        self,
        df: pd.DataFrame,
        variance: Dict[str, float],
        stats: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        print("\n" + "=" * 80)
        print("PROMPT SENSITIVITY EVALUATION RESULTS")
        print("=" * 80)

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

        for _, row in df.iterrows():
            print(f"\n--- {row['variant_type'].upper()} ---")
            prompt_preview = (
                row["prompt"][:80] + "..."
                if len(str(row["prompt"])) > 80
                else row["prompt"]
            )
            response_preview = (
                row["response"][:80] + "..."
                if len(str(row["response"])) > 80
                else row["response"]
            )
            print(f"Prompt: {prompt_preview}")
            print(f"Response: {response_preview}")
            print("Metrics:")
            for metric in metric_columns:
                if metric in row and pd.notna(row[metric]):
                    print(f"  {metric}: {row[metric]:.4f}")

        print("\n" + "=" * 80)
        print("VARIANCE ANALYSIS (excluding original)")
        print("=" * 80)

        for key, value in variance.items():
            if "_std" not in key:
                std_key = f"{key}_std"
                mean_key = f"{key}_mean"
                std_val = variance.get(std_key, 0.0)
                mean_val = variance.get(mean_key, 0.0)
                print(
                    f"{key}: mean={mean_val:.4f}, variance={value:.6f}, std={std_val:.6f}"
                )

        if stats:
            print("\n" + "=" * 80)
            print("STABILITY ANALYSIS")
            print("=" * 80)

            for metric, stat_values in stats.items():
                print(f"\n{metric}:")
                print(
                    f"  Original value:    {stat_values.get('original_value', 0):.4f}"
                )
                print(f"  Variant mean:      {stat_values.get('variant_mean', 0):.4f}")
                print(f"  Variant std:       {stat_values.get('variant_std', 0):.4f}")
                print(
                    f"  Mean diff:         {stat_values.get('mean_diff_from_original', 0):.4f}"
                )
                print(
                    f"  Stability score:   {stat_values.get('stability_score', 0):.4f}"
                )
                print(
                    f"  Coef. variation:   {stat_values.get('coefficient_of_variation', 0):.4f}"
                )


if __name__ == "__main__":
    evaluator = Evaluator()

    ref = "The quick brown fox jumps over the lazy dog"
    hyp = "A fast brown fox jumps over the lazy dog"

    result = evaluator.evaluate_pair(ref, hyp)
    print("Evaluation result:", result)
