"""
Advanced evaluation metrics.

Includes metrics beyond the basic set:
  - METEOR score (alignment-based)
  - Prompt Sensitivity Index (PSI) — custom composite metric from the paper
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, List

import nltk

from src.evaluation.base import BaseMetric

logger = logging.getLogger(__name__)

# Ensure NLTK data
for resource in ["punkt", "punkt_tab", "wordnet"]:
    try:
        nltk.data.find(f"corpora/{resource}" if resource == "wordnet" else f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


class METEORMetric(BaseMetric):
    """
    METEOR score — alignment-based metric that accounts for
    synonyms, stemming, and word order.

    More linguistically-informed than BLEU.
    """

    def __init__(self):
        self._available = self._check_availability()

    def _check_availability(self) -> bool:
        try:
            from nltk.translate.meteor_score import meteor_score
            return True
        except ImportError:
            logger.warning("METEOR score not available. Install nltk >= 3.8")
            return False

    @property
    def name(self) -> str:
        return "meteor"

    @property
    def description(self) -> str:
        return "METEOR score (alignment-based with synonyms and stemming)"

    def compute(self, reference: str, hypothesis: str) -> Optional[float]:
        if not self._available:
            return None
        try:
            from nltk.translate.meteor_score import meteor_score
            ref_tokens = nltk.word_tokenize(reference.lower())
            hyp_tokens = nltk.word_tokenize(hypothesis.lower())
            score = meteor_score([ref_tokens], hyp_tokens)
            return float(score)
        except Exception as e:
            logger.warning(f"METEOR computation failed: {e}")
            return None


class PromptSensitivityIndex(BaseMetric):
    """
    Prompt Sensitivity Index (PSI) — custom composite metric.

    PSI = 1 - weighted_mean(individual_metrics)

    Higher PSI = MORE sensitive (less stable).
    Lower PSI = LESS sensitive (more stable).

    Default weights (from paper methodology):
        - cosine_similarity: 0.30
        - BLEU: 0.20
        - ROUGE-L: 0.20
        - edit_distance: 0.15
        - chrF: 0.15
    """

    DEFAULT_WEIGHTS = {
        "cosine_similarity": 0.30,
        "bleu": 0.20,
        "rouge-l": 0.20,
        "edit_distance": 0.15,
        "chrf": 0.15,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()

    @property
    def name(self) -> str:
        return "psi"

    @property
    def description(self) -> str:
        return "Prompt Sensitivity Index (0 = stable, 1 = highly sensitive)"

    @property
    def range(self) -> str:
        return "[0, 1] where 0 = fully stable, 1 = maximally sensitive"

    def compute(self, reference: str, hypothesis: str) -> float:
        """
        Note: PSI requires pre-computed individual metric scores.
        This single-pair method uses a simplified estimation.
        For full PSI, use compute_from_scores() with pre-computed metrics.
        """
        # Simplified: compute cosine similarity and edit distance inline
        from src.evaluation.lexical_metrics import BLEUMetric, ChrFMetric, EditDistanceMetric
        from src.evaluation.lexical_metrics import ROUGEMetric

        scores = {}
        scores["bleu"] = BLEUMetric().compute(reference, hypothesis)
        scores["rouge-l"] = ROUGEMetric().compute_all(reference, hypothesis).get("rouge-l", 0.0)
        scores["chrf"] = ChrFMetric().compute(reference, hypothesis)
        scores["edit_distance"] = EditDistanceMetric().compute(reference, hypothesis)

        # Skip cosine similarity (too expensive per-call); weight redistributed
        available_weights = {k: v for k, v in self.weights.items() if k in scores}
        total_weight = sum(available_weights.values())

        if total_weight == 0:
            return 0.5

        weighted_sum = sum(
            scores[k] * (v / total_weight)
            for k, v in available_weights.items()
        )

        return float(1.0 - weighted_sum)

    @staticmethod
    def compute_from_scores(
        metric_scores: Dict[str, float],
        weights: Optional[Dict[str, float]] = None,
    ) -> float:
        """
        Compute PSI from pre-computed metric scores.

        This is the recommended method — avoids recomputing metrics.

        Args:
            metric_scores: Dict of metric_name → score (e.g., from Evaluator).
            weights: Custom weight dict. Uses defaults if None.

        Returns:
            PSI score (0 = stable, 1 = sensitive).
        """
        w = weights or PromptSensitivityIndex.DEFAULT_WEIGHTS
        available = {k: v for k, v in w.items() if k in metric_scores}
        total_weight = sum(available.values())

        if total_weight == 0:
            return 0.5

        weighted_sum = sum(
            metric_scores[k] * (v / total_weight)
            for k, v in available.items()
        )
        return float(1.0 - weighted_sum)
