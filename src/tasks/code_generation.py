"""
Code Generation task definition.

Evaluates how prompt perturbations affect code generation
consistency — structure, correctness, and semantic equivalence.
"""

from __future__ import annotations

from typing import List

from src.tasks.base import BaseTask
from src.config.defaults import DEFAULT_PROMPTS


class CodeGenerationTask(BaseTask):
    """Code generation task (Paper §5.2)."""

    @property
    def name(self) -> str:
        return "code_generation"

    @property
    def description(self) -> str:
        return (
            "Code generation: evaluates how prompt perturbations affect "
            "the structural consistency, correctness, and semantic equivalence "
            "of generated code."
        )

    def get_base_prompts(self) -> List[str]:
        return DEFAULT_PROMPTS.get("code_generation", [])

    def get_evaluation_criteria(self) -> List[str]:
        return [
            "bleu", "edit_distance",
            "cosine_similarity", "rouge-l",
        ]
