"""
Abstract base class for model runners.

Defines the interface that all model runners must implement,
enabling seamless swapping between Seq2Seq, Causal, and API-based models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging
import time

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """Runtime metadata about a loaded model."""
    name: str
    model_type: str
    device: str
    is_loaded: bool = False
    parameter_count: Optional[int] = None
    load_time_seconds: float = 0.0


class BaseModelRunner(ABC):
    """
    Abstract base class for all model runners.
    
    Subclasses must implement:
        - load_model(): Load model weights and tokenizer
        - generate(): Generate text from a prompt
        - get_model_info(): Return model metadata
    
    Provides:
        - run_variants(): Batch inference across prompt variants
        - Timing and logging infrastructure
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._is_loaded = False

    @abstractmethod
    def load_model(self) -> None:
        """Load model weights and tokenizer into memory."""
        ...

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Generate a response for a single prompt.
        
        Args:
            prompt: Input text prompt.
            
        Returns:
            Generated response text.
        """
        ...

    @abstractmethod
    def get_model_info(self) -> ModelInfo:
        """Return metadata about the loaded model."""
        ...

    @property
    def is_loaded(self) -> bool:
        """Whether the model is loaded and ready for inference."""
        return self._is_loaded

    def run_variants(self, variants: Dict[str, str]) -> Dict[str, Dict[str, str]]:
        """
        Run inference on all prompt variants.
        
        Args:
            variants: Dict mapping variant_type → prompt text.
            
        Returns:
            Dict mapping variant_type → {"prompt": str, "response": str}.
        """
        if not self._is_loaded:
            self.load_model()

        results = {}
        for variant_type, prompt in variants.items():
            logger.info(f"Generating response for: {variant_type}")
            start = time.time()
            response = self.generate(prompt)
            elapsed_ms = (time.time() - start) * 1000

            results[variant_type] = {
                "prompt": prompt,
                "response": response,
                "generation_time_ms": elapsed_ms,
            }

        return results

    def __repr__(self) -> str:
        info = self.get_model_info() if self._is_loaded else None
        name = info.name if info else "unloaded"
        return f"<{self.__class__.__name__}(model={name}, loaded={self._is_loaded})>"
