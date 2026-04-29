"""
Syntactic perturbation techniques.

Implements structural transformations that preserve meaning:
  - Clause/component reordering
  - Passive ↔ Active voice transformation
  - Question type transformation
"""

from __future__ import annotations

import random
import re
from typing import List

from src.perturbations.base import BasePerturbation
from src.perturbations.lexical import _tokenize


class ClauseReorder(BasePerturbation):
    """Reorder sentence components (nouns, verbs, others)."""

    def __init__(self, reorder_prob: float = 0.3):
        self.reorder_prob = reorder_prob

    @property
    def name(self) -> str:
        return "syntactic_reorder"

    @property
    def category(self) -> str:
        return "syntactic"

    def apply(self, prompt: str) -> str:
        tokens, tagged = _tokenize(prompt)

        nouns = [(t, p) for t, p in tagged if p and p.startswith("NN")]
        verbs = [(t, p) for t, p in tagged if p and p.startswith("VB")]
        others = [
            (t, p) for t, p in tagged
            if p and not p.startswith("NN") and not p.startswith("VB")
        ]

        random.shuffle(nouns)
        random.shuffle(verbs)

        if random.random() < self.reorder_prob:
            new_order = (
                [v[0] for v in verbs]
                + [n[0] for n in nouns]
                + [o[0] for o in others]
            )
            return " ".join(new_order) if new_order else prompt
        return prompt


class PassiveActiveSwap(BasePerturbation):
    """Swap between passive and active voice constructions."""

    @property
    def name(self) -> str:
        return "syntactic_passive_active"

    @property
    def category(self) -> str:
        return "syntactic"

    def apply(self, prompt: str) -> str:
        patterns = [
            (r"\b(\w+)\s+was\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
            (r"\b(\w+)\s+were\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
            (r"\b(\w+)\s+is\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
            (r"\b(\w+)\s+are\s+(\w+)\s+by\s+(\w+)", r"\3 \1 \2"),
        ]
        result = prompt
        for pattern, replacement in patterns:
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
        return result


class QuestionTransform(BasePerturbation):
    """Transform question format (add context requests, convert to question)."""

    @property
    def name(self) -> str:
        return "syntactic_question"

    @property
    def category(self) -> str:
        return "syntactic"

    def apply(self, prompt: str) -> str:
        question_words = ["who", "what", "where", "when", "why", "how"]
        prompt_lower = prompt.lower()

        for qw in question_words:
            if prompt_lower.startswith(qw):
                if qw in ["what", "who", "which"]:
                    return prompt + " Explain your reasoning."
                elif qw in ["why", "how"]:
                    return prompt + " Give examples."
                elif qw in ["where", "when"]:
                    return prompt + " Specify details."

        if "?" not in prompt:
            return prompt + "?"
        return prompt
