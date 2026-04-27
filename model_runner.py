import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelRunner:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {
            "model_name": "google/flan-t5-base",
            "do_sample": False,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "max_new_tokens": 100,
            "num_return_sequences": 1,
        }

        self.model = None
        self.tokenizer = None
        self.device = self._get_device()

    def _get_device(self):
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def load_model(self):
        if self.model is None:
            logger.info(f"Loading model: {self.config['model_name']} on {self.device}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.config["model_name"])
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.config["model_name"]
            )
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")

    def generate(self, prompt: str) -> str:
        if self.model is None:
            self.load_model()

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        generation_config = GenerationConfig(
            do_sample=self.config["do_sample"],
            temperature=self.config["temperature"],
            top_p=self.config["top_p"],
            top_k=self.config["top_k"],
            max_new_tokens=self.config["max_new_tokens"],
            num_return_sequences=self.config["num_return_sequences"],
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response

    def run_variants(self, variants: Dict[str, str]) -> Dict[str, str]:
        results = {}

        for variant_type, prompt in variants.items():
            logger.info(f"Generating response for: {variant_type}")
            response = self.generate(prompt)
            results[variant_type] = {
                "prompt": prompt,
                "response": response,
            }

        return results


if __name__ == "__main__":
    runner = ModelRunner()
    runner.load_model()

    test_prompt = "Explain the concept of machine learning in simple terms"
    result = runner.generate(test_prompt)
    print(f"Prompt: {test_prompt}")
    print(f"Response: {result}")
