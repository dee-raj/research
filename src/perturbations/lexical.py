"""
Lexical perturbation techniques.

Implements surface-level text transformations that preserve semantic meaning:
  - Synonym replacement (WordNet-based)
  - Contraction / expansion
  - Keyboard typo injection
  - Random word dropout
"""

from __future__ import annotations

import random
import re
from typing import List, Optional

import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag

from src.perturbations.base import BasePerturbation

# Ensure NLTK data is available
for resource, path in [
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
    ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ("wordnet", "corpora/wordnet"),
]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


# ---------------------------------------------------------------------------
# Shared data
# ---------------------------------------------------------------------------

CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "wouldn't": "would not",
    "couldn't": "could not", "shouldn't": "should not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "i'm": "i am", "you're": "you are", "he's": "he is",
    "she's": "she is", "it's": "it is", "we're": "we are",
    "they're": "they are", "i've": "i have", "you've": "you have",
    "we've": "we have", "they've": "they have", "i'll": "i will",
    "you'll": "you will", "he'll": "he will", "she'll": "she will",
    "we'll": "we will", "they'll": "they will",
}
EXPANSIONS = {v: k for k, v in CONTRACTIONS.items()}

KEYBOARD_ADJACENCY = {
    "a": ["q", "w", "s", "z"], "b": ["v", "g", "h", "n"],
    "c": ["x", "d", "f", "v"], "d": ["s", "e", "r", "f", "c", "x"],
    "e": ["w", "s", "d", "r"], "f": ["d", "r", "t", "g", "v", "c"],
    "g": ["f", "t", "y", "h", "v", "b"], "h": ["g", "y", "u", "j", "b", "n"],
    "i": ["u", "j", "k", "o"], "j": ["h", "u", "i", "k", "m", "n"],
    "k": ["j", "i", "o", "l", "m"], "l": ["k", "o", "p"],
    "m": ["n", "j", "k"], "n": ["b", "h", "j", "m"],
    "o": ["i", "k", "l", "p"], "p": ["o", "l"],
    "q": ["w", "a"], "r": ["e", "d", "f", "t"],
    "s": ["a", "w", "e", "d", "x", "z"], "t": ["r", "f", "g", "y"],
    "u": ["y", "h", "j", "i"], "v": ["c", "f", "g", "b"],
    "w": ["q", "a", "s", "e"], "x": ["z", "s", "d", "c"],
    "y": ["t", "g", "h", "u"], "z": ["a", "s", "x"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str):
    """Tokenize and POS-tag text, with fallback to simple split."""
    try:
        tokens = word_tokenize(text)
        tagged = pos_tag(tokens)
        return tokens, tagged
    except Exception:
        words = text.split()
        tagged = [(w, "NN") for w in words]
        return words, tagged


def _convert_pos(pos_str: Optional[str]):
    """Map Penn Treebank POS tag to WordNet POS."""
    if pos_str is None:
        return wordnet.NOUN
    if pos_str.startswith("NN"):
        return wordnet.NOUN
    elif pos_str.startswith("VB"):
        return wordnet.VERB
    elif pos_str.startswith("JJ"):
        return wordnet.ADJ
    elif pos_str.startswith("RB"):
        return wordnet.ADV
    return wordnet.NOUN


# ---------------------------------------------------------------------------
# Perturbation classes
# ---------------------------------------------------------------------------

class SynonymReplacement(BasePerturbation):
    """Replace words with WordNet synonyms."""

    def __init__(self, replace_prob: float = 0.3, n_synonyms: int = 3):
        self.replace_prob = replace_prob
        self.n_synonyms = n_synonyms

    @property
    def name(self) -> str:
        return "lexical_synonym"

    @property
    def category(self) -> str:
        return "lexical"

    def _get_synonyms(self, word: str, pos_str: str) -> List[str]:
        synonyms = []
        target_pos = _convert_pos(pos_str)
        for syn in wordnet.synsets(word):
            if syn.pos() == target_pos:
                for lemma in syn.lemmas():
                    if lemma.name().lower() != word.lower():
                        synonyms.append(lemma.name().lower())
        return list(set(synonyms))[: self.n_synonyms]

    def apply(self, prompt: str) -> str:
        tokens, tagged = _tokenize(prompt)
        result = []
        for token, pos in tagged:
            if random.random() < self.replace_prob:
                syns = self._get_synonyms(token, pos)
                result.append(random.choice(syns) if syns else token)
            else:
                result.append(token)
        return " ".join(result)


class ContractionExpansion(BasePerturbation):
    """Expand contractions or contract expansions."""

    @property
    def name(self) -> str:
        return "lexical_contraction"

    @property
    def category(self) -> str:
        return "lexical"

    def apply(self, prompt: str) -> str:
        result = prompt
        if random.random() < 0.5:
            for cont, exp in CONTRACTIONS.items():
                result = re.sub(
                    r"\b" + re.escape(cont) + r"\b", exp, result, flags=re.IGNORECASE
                )
        else:
            for exp, cont in EXPANSIONS.items():
                result = re.sub(
                    r"\b" + re.escape(exp) + r"\b", cont, result, flags=re.IGNORECASE
                )
        return result


class KeyboardTypo(BasePerturbation):
    """Introduce realistic keyboard-based typos."""

    def __init__(self, typo_prob: float = 0.2):
        self.typo_prob = typo_prob

    @property
    def name(self) -> str:
        return "lexical_typo"

    @property
    def category(self) -> str:
        return "lexical"

    def apply(self, prompt: str) -> str:
        tokens = prompt.split()
        result = []
        for token in tokens:
            if len(token) > 2 and random.random() < self.typo_prob:
                idx = random.randint(0, len(token) - 1)
                char = token[idx].lower()
                if char in KEYBOARD_ADJACENCY:
                    new_char = random.choice(KEYBOARD_ADJACENCY[char])
                    if token[idx].isupper():
                        new_char = new_char.upper()
                    token = token[:idx] + new_char + token[idx + 1:]
            result.append(token)
        return " ".join(result)


class WordDropout(BasePerturbation):
    """Randomly drop words from the prompt."""

    def __init__(self, dropout_prob: float = 0.2):
        self.dropout_prob = dropout_prob

    @property
    def name(self) -> str:
        return "lexical_dropout"

    @property
    def category(self) -> str:
        return "lexical"

    def apply(self, prompt: str) -> str:
        tokens = prompt.split()
        result = [
            t for t in tokens
            if random.random() > self.dropout_prob or len(t) <= 2
        ]
        return " ".join(result) if result else prompt
