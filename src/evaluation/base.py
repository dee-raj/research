"""
Abstract base class for evaluation metrics.

Each metric is a self-contained, testable unit that computes
a single similarity/quality score between reference and hypothesis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class BaseMetric(ABC):
    """
    Abstract base class for evaluation metrics.
    
    Subclasses must implement:
        - name: unique metric identifier
        - compute(): score computation logic
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this metric."""
        ...

    @property
    def description(self) -> str:
        """Human-readable description."""
        return f"Metric: {self.name}"

    @property
    def range(self) -> str:
        """Expected output range (for documentation)."""
        return "[0, 1]"

    @abstractmethod
    def compute(self, reference: str, hypothesis: str) -> Optional[float]:
        """
        Compute the metric score.
        
        Args:
            reference: The reference/gold text (typically original output).
            hypothesis: The text to evaluate (typically perturbed output).
            
        Returns:
            Score as a float, or None if computation fails.
        """
        ...

    def __call__(self, reference: str, hypothesis: str) -> Optional[float]:
        """Shorthand for compute()."""
        return self.compute(reference, hypothesis)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name})>"
