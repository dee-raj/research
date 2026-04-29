"""Perturbation module — lexical, syntactic, and semantic prompt transformations."""

from src.perturbations.base import BasePerturbation, PerturbationResult
from src.perturbations.lexical import (
    SynonymReplacement,
    ContractionExpansion,
    KeyboardTypo,
    WordDropout,
)
from src.perturbations.syntactic import (
    ClauseReorder,
    PassiveActiveSwap,
    QuestionTransform,
)
from src.perturbations.semantic import (
    SemanticParaphrase,
    NegationFlip,
    AntonymReplacement,
)
from src.perturbations.manager import PerturbationManager

from src.perturbations.adversarial import (
    PromptInjection,
    JailbreakPattern,
    CharacterEvasion,
    SemanticDrift,
)

__all__ = [
    "BasePerturbation",
    "PerturbationResult",
    "PerturbationManager",
    "SynonymReplacement",
    "ContractionExpansion",
    "KeyboardTypo",
    "WordDropout",
    "ClauseReorder",
    "PassiveActiveSwap",
    "QuestionTransform",
    "SemanticParaphrase",
    "NegationFlip",
    "AntonymReplacement",
    "PromptInjection",
    "JailbreakPattern",
    "CharacterEvasion",
    "SemanticDrift",
]
