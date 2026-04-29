"""
Semantic evaluation metrics.

Embedding-based and contextual similarity metrics:
  - Cosine similarity (sentence embeddings)
  - BERTScore (contextual token-level similarity)
"""

from __future__ import annotations

import logging
from typing import Optional

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.evaluation.base import BaseMetric

logger = logging.getLogger(__name__)


class CosineSimilarityMetric(BaseMetric):
    """Cosine similarity between sentence embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    def _ensure_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def name(self) -> str:
        return "cosine_similarity"

    @property
    def description(self) -> str:
        return f"Cosine similarity of sentence embeddings ({self._model_name})"

    def compute(self, reference: str, hypothesis: str) -> float:
        model = self._ensure_model()
        embeddings = model.encode([reference, hypothesis])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(similarity)


class BERTScoreMetric(BaseMetric):
    """BERTScore F1 using contextual embeddings."""

    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-small",
        lang: str = "en",
    ):
        self._model_name = model_name
        self._lang = lang
        self._scorer = None
        self._available = self._check_availability()

    def _check_availability(self) -> bool:
        try:
            from bert_score import BERTScorer
            self._scorer = BERTScorer(
                model_type=self._model_name, lang=self._lang
            )
            return True
        except Exception as e:
            logger.warning(
                f"BERTScore not available ({type(e).__name__}). "
                f"Install bert-score and sentencepiece if needed."
            )
            self._scorer = None
            return False

    @property
    def name(self) -> str:
        return "bertscore"

    @property
    def description(self) -> str:
        return f"BERTScore F1 ({self._model_name})"

    @property
    def is_available(self) -> bool:
        return self._available

    def compute(self, reference: str, hypothesis: str) -> Optional[float]:
        if not self._available or self._scorer is None:
            return None
        try:
            P, R, F1 = self._scorer.score([hypothesis], [reference])
            return float(F1[0].item())
        except Exception:
            return None
