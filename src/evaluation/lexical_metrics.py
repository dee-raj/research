"""
Lexical evaluation metrics.

Surface-level text comparison metrics:
  - BLEU (with smoothing)
  - ROUGE (1/2/L)
  - chrF (character n-gram F-score)
  - Edit Distance (normalized Levenshtein)
"""

from __future__ import annotations

from typing import Dict, Optional

import nltk
from rouge_score import rouge_scorer

from src.evaluation.base import BaseMetric

# Ensure NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# Optional Levenshtein
try:
    import Levenshtein as _lev
except ImportError:
    try:
        from rapidfuzz.distance import Levenshtein as _lev
    except ImportError:
        _lev = None


class BLEUMetric(BaseMetric):
    """BLEU score with smoothing (4-gram)."""

    @property
    def name(self) -> str:
        return "bleu"

    @property
    def description(self) -> str:
        return "BLEU score (4-gram with Method1 smoothing)"

    def compute(self, reference: str, hypothesis: str) -> float:
        ref_tokens = nltk.word_tokenize(reference.lower())
        hyp_tokens = nltk.word_tokenize(hypothesis.lower())

        try:
            from nltk.translate.bleu_score import SmoothingFunction
            smoothie = SmoothingFunction().method1
            score = nltk.translate.bleu_score.sentence_bleu(
                [ref_tokens],
                hyp_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smoothie,
            )
        except Exception:
            score = 0.0

        return float(score)


class ROUGEMetric(BaseMetric):
    """ROUGE scores (1/2/L) — returns dict but implements BaseMetric for ROUGE-1."""

    def __init__(self):
        self._scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )

    @property
    def name(self) -> str:
        return "rouge"

    @property
    def description(self) -> str:
        return "ROUGE-1/2/L F-measure scores"

    def compute(self, reference: str, hypothesis: str) -> float:
        """Returns ROUGE-1 F1 as the primary score."""
        scores = self.compute_all(reference, hypothesis)
        return scores.get("rouge-1", 0.0)

    def compute_all(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """Compute all ROUGE variants."""
        scores = self._scorer.score(reference, hypothesis)
        return {
            "rouge-1": float(scores["rouge1"].fmeasure),
            "rouge-2": float(scores["rouge2"].fmeasure),
            "rouge-l": float(scores["rougeL"].fmeasure),
        }


class ChrFMetric(BaseMetric):
    """Character n-gram F-score (chrF)."""

    def __init__(self, n: int = 6):
        self.n = n

    @property
    def name(self) -> str:
        return "chrf"

    @property
    def description(self) -> str:
        return f"chrF score (character {self.n}-gram F-score)"

    def compute(self, reference: str, hypothesis: str) -> float:
        return self._compute_chrf(reference, hypothesis, self.n)

    @staticmethod
    def _compute_chrf(reference: str, hypothesis: str, n: int = 6) -> float:
        def get_ngrams(text, ng):
            text = text.lower().replace(" ", "")
            return (
                [text[i: i + ng] for i in range(len(text) - ng + 1)]
                if len(text) >= ng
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


class EditDistanceMetric(BaseMetric):
    """Normalized Levenshtein edit distance (1 - distance/max_len)."""

    @property
    def name(self) -> str:
        return "edit_distance"

    @property
    def description(self) -> str:
        return "Normalized edit distance (1 = identical, 0 = completely different)"

    def compute(self, reference: str, hypothesis: str) -> float:
        if _lev is None:
            return 0.0

        distance = _lev.distance(reference, hypothesis)
        max_len = max(len(reference), len(hypothesis))
        normalized = 1 - (distance / max_len) if max_len > 0 else 1.0
        return float(normalized)
