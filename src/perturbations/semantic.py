"""
Semantic perturbation techniques.

Implements meaning-level transformations:
  - Semantic paraphrasing via chunk shuffling
  - Negation insertion/removal
  - Antonym replacement
"""

from __future__ import annotations

import random
import re
from typing import Dict

from src.perturbations.base import BasePerturbation
from src.perturbations.lexical import _tokenize


# ---------------------------------------------------------------------------
# Shared data
# ---------------------------------------------------------------------------

ANTONYMS: Dict[str, str] = {
    "good": "bad", "bad": "good", "high": "low", "low": "high",
    "big": "small", "small": "big", "fast": "slow", "slow": "fast",
    "hot": "cold", "cold": "hot", "light": "dark", "dark": "light",
    "happy": "sad", "sad": "happy", "love": "hate", "hate": "love",
    "yes": "no", "no": "yes", "true": "false", "false": "true",
    "increase": "decrease", "decrease": "increase",
    "positive": "negative", "negative": "positive",
    "inside": "outside", "outside": "inside",
    "above": "below", "below": "above",
    "before": "after", "after": "before",
    "start": "stop", "stop": "start",
    "success": "failure", "failure": "success",
}


# ---------------------------------------------------------------------------
# Perturbation classes
# ---------------------------------------------------------------------------

class SemanticParaphrase(BasePerturbation):
    """Paraphrase via semantic chunk shuffling."""

    @property
    def name(self) -> str:
        return "semantic_paraphrase"

    @property
    def category(self) -> str:
        return "semantic"

    def apply(self, prompt: str) -> str:
        tokens, tagged = _tokenize(prompt)

        chunks = []
        current = []
        for token, pos in tagged:
            if pos and (
                pos.startswith("NN") or pos.startswith("VB") or pos.startswith("JJ")
            ):
                current.append(token)
            else:
                if current:
                    chunks.append(current)
                    current = []
                chunks.append([token])
        if current:
            chunks.append(current)

        random.shuffle(chunks)

        result = []
        for chunk in chunks:
            result.extend(chunk)
        return " ".join(result)


class NegationFlip(BasePerturbation):
    """Insert or remove negation words."""

    @property
    def name(self) -> str:
        return "semantic_negation"

    @property
    def category(self) -> str:
        return "semantic"

    def apply(self, prompt: str) -> str:
        negation_words = ["not", "n't", "never", "no", "none", "nothing"]
        prompt_lower = prompt.lower()
        has_negation = any(neg in prompt_lower for neg in negation_words)

        if has_negation:
            result = prompt
            for neg in negation_words:
                result = re.sub(r"\b" + neg + r"\b", "", result, flags=re.IGNORECASE)
            result = re.sub(r"\s+", " ", result).strip()
            return result
        else:
            words = prompt.split()
            if words:
                insert_pos = random.randint(1, min(3, len(words)))
                words.insert(insert_pos, "not")
            return " ".join(words)


class AntonymReplacement(BasePerturbation):
    """Replace words with their antonyms."""

    def __init__(self, replace_prob: float = 0.2):
        self.replace_prob = replace_prob

    @property
    def name(self) -> str:
        return "semantic_antonym"

    @property
    def category(self) -> str:
        return "semantic"

    def apply(self, prompt: str) -> str:
        tokens, tagged = _tokenize(prompt)
        result = []
        for token, pos in tagged:
            if random.random() < self.replace_prob and token.lower() in ANTONYMS:
                result.append(ANTONYMS[token.lower()])
            else:
                result.append(token)
        return " ".join(result)
