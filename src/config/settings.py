"""
Pydantic-based configuration system for PSOS.

Provides type-safe, validated settings with support for:
- YAML/JSON/env file loading
- Experiment reproducibility via config serialization
- Sensible defaults matching the research paper specifications
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Sub-configurations
# ---------------------------------------------------------------------------


class LexicalConfig(BaseModel):
    """Configuration for lexical perturbation techniques."""

    n_synonyms: int = Field(
        default=3, ge=1, le=10, description="Max synonyms to consider per word"
    )
    replace_probability: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Probability of replacing a word with its synonym",
    )
    add_typokeyboard_prob: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Probability of introducing keyboard typos",
    )
    add_word_dropout_prob: float = Field(
        default=0.2, ge=0.0, le=1.0, description="Probability of dropping words"
    )
    add_contraction_expansion: bool = Field(
        default=True, description="Enable contraction/expansion perturbation"
    )


class SyntacticConfig(BaseModel):
    """Configuration for syntactic perturbation techniques."""

    reorder_probability: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Probability of reordering sentence components",
    )
    passive_active_swap: bool = Field(
        default=True, description="Enable passive/active voice transformation"
    )
    question_type_transform: bool = Field(
        default=True, description="Enable question type transformation"
    )


class SemanticConfig(BaseModel):
    """Configuration for semantic perturbation techniques."""

    n_paraphrases: int = Field(
        default=2, ge=1, le=10, description="Number of paraphrase variants"
    )
    negation_flip: bool = Field(default=True, description="Enable negation flipping")
    antonym_replacement: bool = Field(
        default=True, description="Enable antonym replacement"
    )


class PerturbationConfig(BaseModel):
    """Aggregate perturbation configuration."""

    lexical: LexicalConfig = Field(default_factory=LexicalConfig)
    syntactic: SyntacticConfig = Field(default_factory=SyntacticConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    enabled_types: List[Literal["lexical", "syntactic", "semantic"]] = Field(
        default=["lexical", "syntactic", "semantic"],
        description="Which perturbation categories to apply",
    )


class ModelConfig(BaseModel):
    """Configuration for the language model inference."""

    model_name: str = Field(
        default="google/flan-t5-base", description="HuggingFace model identifier"
    )
    model_type: Literal["seq2seq", "causal", "api"] = Field(
        default="seq2seq", description="Model architecture type"
    )
    do_sample: bool = Field(
        default=False,
        description="Whether to use sampling (False = greedy/deterministic)",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (0 = deterministic)",
    )
    top_p: float = Field(
        default=0.95, ge=0.0, le=1.0, description="Nucleus sampling threshold"
    )
    top_k: int = Field(default=50, ge=0, description="Top-k sampling parameter")
    max_new_tokens: int = Field(
        default=512, ge=1, le=4096, description="Maximum tokens to generate"
    )
    num_return_sequences: int = Field(
        default=1, ge=1, description="Number of sequences to return"
    )
    repetition_penalty: float = Field(
        default=1.0, ge=0.1, le=5.0, description="Repetition penalty factor"
    )
    length_penalty: float = Field(
        default=1.0, ge=0.1, le=5.0, description="Length penalty factor"
    )
    device: Optional[str] = Field(
        default=None, description="Device override (auto-detected if None)"
    )

    def to_generation_kwargs(self) -> Dict[str, Any]:
        """Convert to kwargs dict suitable for HuggingFace generate()."""
        return {
            "do_sample": self.do_sample,
            "temperature": self.temperature if self.do_sample else None,
            "top_p": self.top_p if self.do_sample else None,
            "top_k": self.top_k if self.do_sample else None,
            "max_new_tokens": self.max_new_tokens,
            "num_return_sequences": self.num_return_sequences,
            "repetition_penalty": self.repetition_penalty,
            "length_penalty": self.length_penalty,
        }


class EmbeddingConfig(BaseModel):
    """Configuration for sentence embedding models."""

    model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Sentence transformer model",
    )


class BertScoreConfig(BaseModel):
    """Configuration for BERTScore evaluation."""

    model_name: str = Field(
        default="microsoft/deberta-v3-small", description="BERTScore model"
    )
    lang: str = Field(default="en", description="Language for BERTScore")
    enabled: bool = Field(default=False, description="Whether BERTScore is enabled")


class MetricsConfig(BaseModel):
    """Configuration for evaluation metrics."""

    enabled_metrics: List[str] = Field(
        default=[
            "bleu",
            "rouge-1",
            "rouge-2",
            "rouge-l",
            "chrf",
            "cosine_similarity",
            "edit_distance",
        ],
        description="List of metrics to compute",
    )
    bertscore: BertScoreConfig = Field(default_factory=BertScoreConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------


class ExperimentConfig(BaseModel):
    """Full experiment configuration for reproducibility."""

    name: str = Field(default="default_experiment", description="Experiment name")
    description: str = Field(default="", description="Experiment description")
    model: ModelConfig = Field(default_factory=ModelConfig)
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    n_runs: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Number of repeated runs per prompt variant",
    )
    random_seed: Optional[int] = Field(
        default=42, description="Random seed for reproducibility"
    )
    output_dir: str = Field(default="outputs", description="Directory for output files")
    tasks: List[str] = Field(
        default=["question_answering"], description="NLP tasks to evaluate"
    )
    prompts: List[str] = Field(
        default=[], description="Custom prompts (uses defaults if empty)"
    )

    def save(self, path: str) -> None:
        """Serialize experiment config to JSON for reproducibility."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ExperimentConfig":
        """Load experiment config from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


# ---------------------------------------------------------------------------
# Application-level configuration
# ---------------------------------------------------------------------------


class AppConfig(BaseModel):
    """Top-level application configuration."""

    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    output_dir: str = Field(default="outputs", description="Base output directory")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    cache_models: bool = Field(
        default=True, description="Cache loaded models in memory"
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Get or create the global application configuration."""
    global _config
    if _config is None:
        _config = AppConfig()
    return _config


def set_config(config: AppConfig) -> None:
    """Set the global application configuration."""
    global _config
    _config = config
