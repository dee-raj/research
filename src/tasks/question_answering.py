"""
Question Answering task definition.

Provides curated prompts and evaluation criteria specific to
open-ended question answering — the primary task from the paper.
"""

from __future__ import annotations

from typing import List

from src.tasks.base import BaseTask
from src.config.defaults import DEFAULT_PROMPTS


class QuestionAnsweringTask(BaseTask):
    """Open-ended question answering task (Paper §3.2)."""

    @property
    def name(self) -> str:
        return "question_answering"

    @property
    def description(self) -> str:
        return (
            "Open-ended question answering: evaluates how prompt perturbations "
            "affect factual accuracy, completeness, and semantic consistency "
            "of generated answers."
        )

    def get_base_prompts(self) -> List[str]:
        return DEFAULT_PROMPTS.get("question_answering", [])

    def get_evaluation_criteria(self) -> List[str]:
        return [
            "bleu", "rouge-1", "rouge-l",
            "cosine_similarity", "edit_distance",
        ]
