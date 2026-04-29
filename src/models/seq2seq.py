"""
Seq2Seq (Encoder-Decoder) model runner.

Supports models like Flan-T5, BART, and other encoder-decoder architectures
from HuggingFace. Refactored from the original ModelRunner class.
"""

from __future__ import annotations

import os
import time
import logging
from typing import Dict, Optional, Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig

from src.models.base import BaseModelRunner, ModelInfo

logger = logging.getLogger(__name__)


class Seq2SeqRunner(BaseModelRunner):
    """
    Model runner for Seq2Seq (encoder-decoder) models.
    
    Supports: Flan-T5 (small/base/large), BART, mBART, etc.
    
    Usage:
        runner = Seq2SeqRunner({"model_name": "google/flan-t5-base"})
        runner.load_model()
        response = runner.generate("Explain machine learning")
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.config = config or {
            "model_name": "google/flan-t5-base",
            "do_sample": False,
            "temperature": 0.0,
            "top_p": 0.95,
            "top_k": 50,
            "max_new_tokens": 512,
            "num_return_sequences": 1,
            "repetition_penalty": 1.0,
            "length_penalty": 1.0,
        }
        self.model = None
        self.tokenizer = None
        self.device = self._detect_device()
        self._load_time = 0.0

    def _detect_device(self) -> str:
        """Auto-detect the best available device."""
        device_override = self.config.get("device")
        if device_override:
            return device_override
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def load_model(self) -> None:
        """Load the Seq2Seq model and tokenizer."""
        if self._is_loaded:
            return

        model_name = self.config["model_name"]
        logger.info(f"Loading Seq2Seq model: {model_name} on {self.device}")

        start = time.time()

        # Use auth token if available
        token = os.environ.get("HF_TOKEN")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, token=token
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, token=token
        )
        self.model.to(self.device)
        self.model.eval()

        self._load_time = time.time() - start
        self._is_loaded = True
        logger.info(f"Model loaded in {self._load_time:.1f}s")

    def generate(self, prompt: str) -> str:
        """Generate a response using the Seq2Seq model."""
        if not self._is_loaded:
            self.load_model()

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kwargs = {
            "do_sample": self.config.get("do_sample", False),
            "max_new_tokens": self.config.get("max_new_tokens", 512),
            "num_return_sequences": self.config.get("num_return_sequences", 1),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        # Only add sampling params if do_sample is True
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = self.config.get("temperature", 1.0)
            gen_kwargs["top_p"] = self.config.get("top_p", 0.95)
            gen_kwargs["top_k"] = self.config.get("top_k", 50)

        # Add penalty params
        if "repetition_penalty" in self.config:
            gen_kwargs["repetition_penalty"] = self.config["repetition_penalty"]
        if "length_penalty" in self.config:
            gen_kwargs["length_penalty"] = self.config["length_penalty"]

        generation_config = GenerationConfig(**gen_kwargs)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response

    def get_model_info(self) -> ModelInfo:
        """Return metadata about the loaded model."""
        param_count = None
        if self.model is not None:
            param_count = sum(p.numel() for p in self.model.parameters())

        return ModelInfo(
            name=self.config.get("model_name", "unknown"),
            model_type="seq2seq",
            device=self.device,
            is_loaded=self._is_loaded,
            parameter_count=param_count,
            load_time_seconds=self._load_time,
        )
