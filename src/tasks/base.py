"""
Abstract base class for NLP tasks.

Each task defines:
  - A set of base prompts
  - Formatting rules
  - Task-specific evaluation criteria
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Dict, Optional


class BaseTask(ABC):
    """
    Abstract base class for NLP tasks used in sensitivity experiments.
    
    Subclasses (implemented in Phase 3) will define task-specific:
        - Prompt templates
        - Evaluation criteria
        - Result formatting
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this task."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable task description."""
        ...

    @abstractmethod
    def get_base_prompts(self) -> List[str]:
        """Return curated base prompts for this task."""
        ...

    @abstractmethod
    def get_evaluation_criteria(self) -> List[str]:
        """Return the primary metrics for evaluating this task."""
        ...

    def format_prompt(self, template: str, **kwargs) -> str:
        """Format a prompt template with given arguments."""
        return template.format(**kwargs) if kwargs else template

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name})>"
