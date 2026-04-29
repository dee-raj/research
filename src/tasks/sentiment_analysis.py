"""
Sentiment Analysis task definition.

Evaluates how prompt perturbations affect sentiment classification
consistency — label accuracy and output stability.
"""

from __future__ import annotations

from typing import List

from src.tasks.base import BaseTask
from src.config.defaults import DEFAULT_PROMPTS


class SentimentAnalysisTask(BaseTask):
    """Sentiment analysis task (Paper §5.2)."""

    @property
    def name(self) -> str:
        return "sentiment_analysis"

    @property
    def description(self) -> str:
        return (
            "Sentiment analysis: evaluates how prompt perturbations affect "
            "sentiment classification consistency and output stability."
        )

    def get_base_prompts(self) -> List[str]:
        return DEFAULT_PROMPTS.get("sentiment_analysis", [])

    def get_evaluation_criteria(self) -> List[str]:
        return [
            "cosine_similarity", "edit_distance",
            "bleu", "rouge-1",
        ]
