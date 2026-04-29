"""
Default values, constants, and curated prompt sets.

Centralizes all default prompts, metric definitions, and task types
so they can be referenced consistently across the framework.
"""

from typing import Dict, List


# ---------------------------------------------------------------------------
# Supported evaluation metrics
# ---------------------------------------------------------------------------

SUPPORTED_METRICS: List[str] = [
    "bleu",
    "rouge-1",
    "rouge-2",
    "rouge-l",
    "chrf",
    "bertscore",
    "cosine_similarity",
    "edit_distance",
    "meteor",
]

METRIC_DESCRIPTIONS: Dict[str, str] = {
    "bleu": "BLEU score (4-gram with smoothing) — lexical overlap",
    "rouge-1": "ROUGE-1 F1 — unigram overlap",
    "rouge-2": "ROUGE-2 F1 — bigram overlap",
    "rouge-l": "ROUGE-L F1 — longest common subsequence",
    "chrf": "chrF score — character n-gram F-score",
    "bertscore": "BERTScore F1 — contextual embedding similarity",
    "cosine_similarity": "Cosine similarity of sentence embeddings",
    "edit_distance": "Normalized Levenshtein edit distance (1 - distance/max_len)",
    "meteor": "METEOR score — alignment-based evaluation",
}


# ---------------------------------------------------------------------------
# NLP task types
# ---------------------------------------------------------------------------

TASK_TYPES: List[str] = [
    "question_answering",
    "summarization",
    "code_generation",
    "sentiment_analysis",
]


# ---------------------------------------------------------------------------
# Default curated prompts per task (Paper §3.2)
# ---------------------------------------------------------------------------

DEFAULT_PROMPTS: Dict[str, List[str]] = {
    "question_answering": [
        "Explain what machine learning is to a five year old",
        "Why is prompt sensitivity important in AI?",
        "What is the difference between supervised and unsupervised learning?",
        "How does a neural network learn from data?",
        "What are the ethical concerns in artificial intelligence?",
        "Describe how transformers work in natural language processing",
        "What is the role of attention mechanism in deep learning?",
        "Explain the concept of overfitting in machine learning",
        "What is transfer learning and why is it useful?",
        "How do large language models generate text?",
    ],
    "summarization": [
        "Summarize the key principles of object-oriented programming",
        "Provide a brief summary of the history of artificial intelligence",
        "Summarize the differences between SQL and NoSQL databases",
        "Give a concise overview of cloud computing benefits",
        "Summarize how the internet works in simple terms",
    ],
    "code_generation": [
        "Write a Python function to find the factorial of a number",
        "Write a Python function to check if a string is a palindrome",
        "Write a Python function to sort a list using bubble sort",
        "Write a Python function to calculate the Fibonacci sequence",
        "Write a Python function to reverse a linked list",
    ],
    "sentiment_analysis": [
        "What is the sentiment of: 'This product is absolutely wonderful and exceeded my expectations'",
        "What is the sentiment of: 'The service was terrible and I will never come back'",
        "What is the sentiment of: 'The movie was okay, nothing special but not bad either'",
        "What is the sentiment of: 'I love how this software simplifies my daily workflow'",
        "What is the sentiment of: 'The update broke everything and customer support was unhelpful'",
    ],
}


# ---------------------------------------------------------------------------
# Perturbation type display names
# ---------------------------------------------------------------------------

PERTURBATION_DISPLAY_NAMES: Dict[str, str] = {
    "lexical_synonym": "Synonym Replacement",
    "lexical_contraction": "Contraction / Expansion",
    "lexical_typo": "Keyboard Typo",
    "lexical_dropout": "Word Dropout",
    "syntactic_reorder": "Clause Reordering",
    "syntactic_passive_active": "Passive/Active Swap",
    "syntactic_question": "Question Transformation",
    "semantic_paraphrase": "Semantic Paraphrasing",
    "semantic_negation": "Negation Flip",
    "semantic_antonym": "Antonym Replacement",
}

PERTURBATION_CATEGORIES: Dict[str, List[str]] = {
    "lexical": [
        "lexical_synonym",
        "lexical_contraction",
        "lexical_typo",
        "lexical_dropout",
    ],
    "syntactic": [
        "syntactic_reorder",
        "syntactic_passive_active",
        "syntactic_question",
    ],
    "semantic": [
        "semantic_paraphrase",
        "semantic_negation",
        "semantic_antonym",
    ],
}
