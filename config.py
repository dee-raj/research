"""
Legacy configuration bridge.

This module maintains backward compatibility with the original config.py
by re-exporting settings from the new src.config module.

For new code, prefer importing from src.config.settings directly.
"""

# ---------------------------------------------------------------------------
# Legacy dict-style exports (for backward compatibility with app.py, etc.)
# ---------------------------------------------------------------------------

MODEL_CONFIG = {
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

EMBEDDING_CONFIG = {
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
}

BERTSCORE_CONFIG = {
    "model_name": "microsoft/deberta-v3-small",
    "lang": "en",
    "enabled": False,
}

PERTURBATION_CONFIG = {
    "lexical": {
        "n_synonyms": 3,
        "replace_probability": 0.3,
        "add_typokeyboard_prob": 0.2,
        "add_word_dropout_prob": 0.2,
        "add_contraction_expansion": True,
    },
    "syntactic": {
        "reorder_probability": 0.3,
        "passive_active_swap": True,
        "question_type_transform": True,
    },
    "semantic": {
        "n_paraphrases": 2,
        "negation_flip": True,
        "antonym_replacement": True,
    },
}

EVALUATION_METRICS = [
    "bleu",
    "rouge-1",
    "rouge-2",
    "rouge-l",
    "chrf",
    "bertscore",
    "cosine_similarity",
    "edit_distance",
]

OUTPUT_DIR = "outputs"

N_PERTURBATION_VARIANTS = 5
