"""
Perturbation Manager — orchestrates all perturbation types.

Replaces the monolithic PromptManager from the original codebase with
a composable manager that uses the registry of individual perturbation classes.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Any

from src.perturbations.base import BasePerturbation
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
from src.perturbations.adversarial import (
    PromptInjection,
    JailbreakPattern,
    CharacterEvasion,
    SemanticDrift,
)

logger = logging.getLogger(__name__)


class PerturbationManager:
    """
    Manages and applies all registered perturbation techniques.
    
    Drop-in replacement for the legacy PromptManager, but built on
    composable perturbation classes. Maintains the same generate_variants()
    interface for backward compatibility.
    
    Usage:
        pm = PerturbationManager()
        variants = pm.generate_variants("Explain machine learning", ["lexical", "syntactic"])
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._perturbations: Dict[str, BasePerturbation] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        """Register all built-in perturbation types."""
        lex_config = self.config.get("lexical", {})
        syn_config = self.config.get("syntactic", {})
        sem_config = self.config.get("semantic", {})

        # Lexical
        self._perturbations["lexical_synonym"] = SynonymReplacement(
            replace_prob=lex_config.get("replace_probability", 0.3),
            n_synonyms=lex_config.get("n_synonyms", 3),
        )
        self._perturbations["lexical_contraction"] = ContractionExpansion()
        self._perturbations["lexical_typo"] = KeyboardTypo(
            typo_prob=lex_config.get("add_typokeyboard_prob", 0.2),
        )
        self._perturbations["lexical_dropout"] = WordDropout(
            dropout_prob=lex_config.get("add_word_dropout_prob", 0.2),
        )

        # Syntactic
        self._perturbations["syntactic_reorder"] = ClauseReorder(
            reorder_prob=syn_config.get("reorder_probability", 0.3),
        )
        self._perturbations["syntactic_passive_active"] = PassiveActiveSwap()
        self._perturbations["syntactic_question"] = QuestionTransform()

        # Semantic
        self._perturbations["semantic_paraphrase"] = SemanticParaphrase()
        self._perturbations["semantic_negation"] = NegationFlip()
        self._perturbations["semantic_antonym"] = AntonymReplacement()

        # Adversarial
        self._perturbations["adversarial_injection"] = PromptInjection()
        self._perturbations["adversarial_jailbreak"] = JailbreakPattern()
        self._perturbations["adversarial_evasion"] = CharacterEvasion()
        self._perturbations["adversarial_drift"] = SemanticDrift()

    def register(self, perturbation: BasePerturbation) -> None:
        """Register a custom perturbation technique."""
        self._perturbations[perturbation.name] = perturbation
        logger.info(f"Registered perturbation: {perturbation.name}")

    def get_perturbation(self, name: str) -> BasePerturbation:
        """Get a perturbation by name."""
        if name not in self._perturbations:
            available = ", ".join(sorted(self._perturbations.keys()))
            raise KeyError(f"Perturbation '{name}' not found. Available: {available}")
        return self._perturbations[name]

    def list_perturbations(self, category: Optional[str] = None) -> List[str]:
        """List registered perturbation names, optionally filtered by category."""
        if category:
            return [
                name for name, p in self._perturbations.items()
                if p.category == category
            ]
        return sorted(self._perturbations.keys())

    def generate_variants(
        self,
        prompt: str,
        perturbation_types: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        Generate all perturbation variants for a given prompt.
        
        This method maintains backward compatibility with the legacy
        PromptManager.generate_variants() interface.
        
        Args:
            prompt: The original prompt text.
            perturbation_types: Categories to apply ("lexical", "syntactic", "semantic", "adversarial").
                                If None, all categories are applied.
        
        Returns:
            Dict mapping variant_type → perturbed prompt text.
            Always includes "original" as the first entry.
        """
        if perturbation_types is None:
            perturbation_types = ["lexical", "syntactic", "semantic", "adversarial"]

        variants: Dict[str, str] = {"original": prompt}

        for name, perturbation in self._perturbations.items():
            if perturbation.category in perturbation_types:
                try:
                    result = perturbation(prompt)
                    variants[name] = result.perturbed
                except Exception as e:
                    logger.warning(
                        f"Perturbation '{name}' failed: {e}. Skipping."
                    )

        return variants
