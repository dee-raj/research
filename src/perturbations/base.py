"""
Abstract base class for all perturbation techniques.

Each perturbation is a self-contained, testable unit that transforms
a prompt string and returns a PerturbationResult with metadata.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class PerturbationResult:
    """Result of applying a perturbation to a prompt."""
    original: str
    perturbed: str
    perturbation_type: str
    category: str  # "lexical", "syntactic", "semantic"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def was_changed(self) -> bool:
        """Whether the perturbation actually changed the prompt."""
        return self.original != self.perturbed


class BasePerturbation(ABC):
    """
    Abstract base class for prompt perturbation techniques.
    
    Subclasses must implement:
        - name: human-readable name
        - category: one of "lexical", "syntactic", "semantic"
        - apply(): the actual perturbation logic
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this perturbation type."""
        ...

    @property
    @abstractmethod
    def category(self) -> str:
        """Perturbation category: 'lexical', 'syntactic', or 'semantic'."""
        ...

    @property
    def description(self) -> str:
        """Human-readable description of what this perturbation does."""
        return f"{self.category.title()} perturbation: {self.name}"

    @abstractmethod
    def apply(self, prompt: str) -> str:
        """
        Apply the perturbation to the given prompt.
        
        Args:
            prompt: The original prompt text.
            
        Returns:
            The perturbed prompt text.
        """
        ...

    def __call__(self, prompt: str) -> PerturbationResult:
        """Apply perturbation and return structured result."""
        try:
            perturbed = self.apply(prompt)
        except Exception:
            perturbed = prompt  # Fail gracefully — return unchanged

        return PerturbationResult(
            original=prompt,
            perturbed=perturbed,
            perturbation_type=self.name,
            category=self.category,
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name}, category={self.category})>"
