"""
Model registry — catalog of supported models with metadata.

Enables dynamic model selection in experiments and cross-architecture comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal


@dataclass
class ModelInfo:
    """Metadata for a registered language model."""
    name: str
    model_id: str
    model_type: Literal["seq2seq", "causal", "api"]
    description: str
    parameter_count: Optional[str] = None
    default_max_tokens: int = 512
    requires_auth: bool = False
    requires_gpu: bool = False
    tags: List[str] = field(default_factory=list)

    @property
    def short_name(self) -> str:
        """Human-readable short name."""
        return self.name.split("/")[-1] if "/" in self.name else self.name


# ---------------------------------------------------------------------------
# Pre-registered models
# ---------------------------------------------------------------------------

MODEL_REGISTRY: Dict[str, ModelInfo] = {
    # --- Seq2Seq (Encoder-Decoder) ---
    "flan-t5-small": ModelInfo(
        name="Flan-T5 Small",
        model_id="google/flan-t5-small",
        model_type="seq2seq",
        description="Smallest Flan-T5 variant (80M params). Good for quick testing.",
        parameter_count="80M",
        tags=["seq2seq", "instruction-tuned", "lightweight"],
    ),
    "flan-t5-base": ModelInfo(
        name="Flan-T5 Base",
        model_id="google/flan-t5-base",
        model_type="seq2seq",
        description="Default model. Good balance of quality and speed (250M params).",
        parameter_count="250M",
        tags=["seq2seq", "instruction-tuned", "default"],
    ),
    "flan-t5-large": ModelInfo(
        name="Flan-T5 Large",
        model_id="google/flan-t5-large",
        model_type="seq2seq",
        description="Larger Flan-T5 (780M params). Better quality, needs more memory.",
        parameter_count="780M",
        requires_gpu=True,
        tags=["seq2seq", "instruction-tuned", "large"],
    ),

    # --- Causal (Decoder-only) ---
    "gpt2": ModelInfo(
        name="GPT-2",
        model_id="openai-community/gpt2",
        model_type="causal",
        description="OpenAI GPT-2 (124M params). Classic causal language model.",
        parameter_count="124M",
        tags=["causal", "foundational"],
    ),
    "gpt2-medium": ModelInfo(
        name="GPT-2 Medium",
        model_id="openai-community/gpt2-medium",
        model_type="causal",
        description="GPT-2 Medium (355M params).",
        parameter_count="355M",
        tags=["causal", "foundational"],
    ),
    "phi-2": ModelInfo(
        name="Phi-2",
        model_id="microsoft/phi-2",
        model_type="causal",
        description="Microsoft Phi-2 (2.7B params). Strong reasoning for size.",
        parameter_count="2.7B",
        requires_gpu=True,
        tags=["causal", "reasoning", "large"],
    ),
    "tinyllama": ModelInfo(
        name="TinyLlama 1.1B Chat",
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        model_type="causal",
        description="Compact Llama variant (1.1B params). Chat-tuned.",
        parameter_count="1.1B",
        requires_gpu=True,
        tags=["causal", "chat-tuned"],
    ),
}


def get_model_info(key: str) -> ModelInfo:
    """Look up a model by registry key. Raises KeyError if not found."""
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise KeyError(
            f"Model '{key}' not found in registry. Available: {available}"
        )
    return MODEL_REGISTRY[key]


def register_model(key: str, info: ModelInfo) -> None:
    """Register a new model at runtime."""
    MODEL_REGISTRY[key] = info


def list_models(model_type: Optional[str] = None) -> List[ModelInfo]:
    """List all registered models, optionally filtered by type."""
    models = list(MODEL_REGISTRY.values())
    if model_type:
        models = [m for m in models if m.model_type == model_type]
    return models
