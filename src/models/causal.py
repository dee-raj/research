"""
Causal (Decoder-only) model runner.

Supports auto-regressive language models like GPT-2, Phi-2, TinyLlama, Mistral
from HuggingFace. These models generate text left-to-right without an encoder.
"""

from __future__ import annotations

import os
import time
import logging
from typing import Dict, Optional, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.models.base import BaseModelRunner, ModelInfo

logger = logging.getLogger(__name__)


class CausalRunner(BaseModelRunner):
    """
    Model runner for Causal (decoder-only) language models.

    Supports: GPT-2, Phi-2, TinyLlama, Mistral-7B, etc.

    Key difference from Seq2Seq: the prompt is part of the generated output,
    so we strip the prompt prefix from the response.

    Usage:
        runner = CausalRunner({"model_name": "openai-community/gpt2"})
        runner.load_model()
        response = runner.generate("Explain machine learning")
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.config = config or {
            "model_name": "openai-community/gpt2",
            "do_sample": False,
            "temperature": 0.0,
            "top_p": 0.95,
            "top_k": 50,
            "max_new_tokens": 256,
            "num_return_sequences": 1,
            "repetition_penalty": 1.2,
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
        """Load the causal LM and tokenizer."""
        if self._is_loaded:
            return

        model_name = self.config["model_name"]
        logger.info(f"Loading Causal LM: {model_name} on {self.device}")

        start = time.time()
        token = os.environ.get("HF_TOKEN")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, token=token
        )
        # Many causal models lack a pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Use float16 on GPU for memory efficiency
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, token=token, torch_dtype=dtype,
        )
        self.model.to(self.device)
        self.model.eval()

        self._load_time = time.time() - start
        self._is_loaded = True
        logger.info(f"Model loaded in {self._load_time:.1f}s")

    def generate(self, prompt: str) -> str:
        """Generate a response using the causal LM."""
        if not self._is_loaded:
            self.load_model()

        inputs = self.tokenizer(
            prompt, return_tensors="pt", padding=True, truncation=True,
            max_length=1024,
        )
        input_len = inputs["input_ids"].shape[1]
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.config.get("max_new_tokens", 256),
            "num_return_sequences": self.config.get("num_return_sequences", 1),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        do_sample = self.config.get("do_sample", False)
        gen_kwargs["do_sample"] = do_sample
        if do_sample:
            gen_kwargs["temperature"] = self.config.get("temperature", 1.0)
            gen_kwargs["top_p"] = self.config.get("top_p", 0.95)
            gen_kwargs["top_k"] = self.config.get("top_k", 50)

        if "repetition_penalty" in self.config:
            gen_kwargs["repetition_penalty"] = self.config["repetition_penalty"]

        generation_config = GenerationConfig(**gen_kwargs)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
            )

        # Strip the input prompt from the generated output
        generated_ids = outputs[0][input_len:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response.strip()

    def get_model_info(self) -> ModelInfo:
        """Return metadata about the loaded model."""
        param_count = None
        if self.model is not None:
            param_count = sum(p.numel() for p in self.model.parameters())

        return ModelInfo(
            name=self.config.get("model_name", "unknown"),
            model_type="causal",
            device=self.device,
            is_loaded=self._is_loaded,
            parameter_count=param_count,
            load_time_seconds=self._load_time,
        )
