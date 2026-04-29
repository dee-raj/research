"""
Model factory — creates the correct model runner based on model type.

Enables dynamic model selection in experiments without hardcoding
model class references.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Any

from src.models.base import BaseModelRunner
from src.models.seq2seq import Seq2SeqRunner
from src.models.causal import CausalRunner
from src.config.models import MODEL_REGISTRY, get_model_info

logger = logging.getLogger(__name__)


def create_model_runner(
    model_key: str,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> BaseModelRunner:
    """
    Create a model runner by registry key or model_id.

    Looks up the model in MODEL_REGISTRY to determine architecture type,
    then instantiates the appropriate runner class.

    Args:
        model_key: Registry key (e.g., "flan-t5-base") or HuggingFace model_id.
        config_overrides: Optional dict to override default config values.

    Returns:
        Configured BaseModelRunner instance (not yet loaded).

    Examples:
        runner = create_model_runner("flan-t5-base")
        runner = create_model_runner("gpt2", {"max_new_tokens": 128})
        runner = create_model_runner("google/flan-t5-large")  # direct model_id
    """
    # Try registry lookup first
    if model_key in MODEL_REGISTRY:
        info = get_model_info(model_key)
        model_id = info.model_id
        model_type = info.model_type
        max_tokens = info.default_max_tokens
    else:
        # Assume it's a direct HuggingFace model_id; infer type from name
        model_id = model_key
        model_type = _infer_model_type(model_key)
        max_tokens = 512

    # Build config
    config = {
        "model_name": model_id,
        "do_sample": False,
        "temperature": 0.0,
        "top_p": 0.95,
        "top_k": 50,
        "max_new_tokens": max_tokens,
        "num_return_sequences": 1,
        "repetition_penalty": 1.0,
        "length_penalty": 1.0,
    }

    if config_overrides:
        config.update(config_overrides)

    # Instantiate the correct runner
    runner_map = {
        "seq2seq": Seq2SeqRunner,
        "causal": CausalRunner,
    }

    runner_cls = runner_map.get(model_type)
    if runner_cls is None:
        raise ValueError(
            f"Unsupported model type '{model_type}' for '{model_key}'. "
            f"Supported: {list(runner_map.keys())}"
        )

    logger.info(f"Creating {model_type} runner for: {model_id}")
    return runner_cls(config)


def _infer_model_type(model_id: str) -> str:
    """Heuristic to infer model type from model_id string."""
    model_lower = model_id.lower()

    seq2seq_patterns = ["t5", "bart", "mbart", "pegasus", "mt5", "flan"]
    for pat in seq2seq_patterns:
        if pat in model_lower:
            return "seq2seq"

    # Default to causal for decoder-only models
    return "causal"


def list_available_models() -> Dict[str, str]:
    """Return a dict of model_key → description for all registered models."""
    return {
        key: f"{info.name} ({info.model_type}, {info.parameter_count or '?'} params)"
        for key, info in MODEL_REGISTRY.items()
    }
