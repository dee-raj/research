"""
Text Summarization task definition.

Evaluates how prompt perturbations affect summarization consistency
in terms of content selection, compression, and detail level.
"""

from __future__ import annotations

from typing import List

from src.tasks.base import BaseTask
from src.config.defaults import DEFAULT_PROMPTS


class SummarizationTask(BaseTask):
    """Text summarization task (Paper §3.2, §5.2)."""

    @property
    def name(self) -> str:
        return "summarization"

    @property
    def description(self) -> str:
        return (
            "Text summarization: evaluates how prompt perturbations affect "
            "content selection, compression ratio, and semantic preservation "
            "in generated summaries."
        )

    def get_base_prompts(self) -> List[str]:
        return DEFAULT_PROMPTS.get("summarization", [])

    def get_evaluation_criteria(self) -> List[str]:
        return [
            "rouge-1", "rouge-2", "rouge-l",
            "cosine_similarity", "bleu",
        ]
