# PSOS - Prompt Sensitivity & Output Stability Analyzer

## An Empirical Framework for Analyzing Prompt Sensitivity in Large Language Models

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **MSc Computer Science Research Project**
> *Dhurbaraj N. Joshi (Seat No: 1293099)*
> Guide: Mrs. Prof Srimathi Narayanan
> Vidyavardhini's Annasaheb Vartak College (University of Mumbai)

---

## Overview

PSOS is a production-grade research framework for systematically analyzing how **prompt perturbations** affect the outputs of **Generative Language Models**. It implements the full methodology from the research paper *"An Empirical Study of Prompt Sensitivity and Output Stability in Generative Language Models"*.

The framework applies **15 perturbation techniques** across 4 categories, evaluates outputs using **10+ metrics**, and performs rigorous **statistical significance testing** — all through a modular, extensible architecture.

---

## Architecture

```
PSOS/
├── src/
│   ├── config/              # Pydantic v2 type-safe configuration
│   │   ├── settings.py      # Hierarchical config (Model, Perturbation, Metrics)
│   │   ├── models.py        # Model registry with architecture metadata
│   │   └── defaults.py      # Default prompts, metrics, task types
│   ├── core/                # Experiment orchestration
│   │   ├── pipeline.py      # End-to-end experiment pipeline
│   │   ├── experiment.py    # Experiment data model & serialization
│   │   ├── multi_run.py     # N-run repeated sampling with aggregation
│   │   ├── batch_runner.py  # Batch execution with ETA & checkpoints
│   │   ├── checkpoint.py    # Checkpoint/resume for long experiments
│   │   └── registry.py      # Component registry (decorator-based)
│   ├── perturbations/       # 15 perturbation techniques
│   │   ├── lexical.py       # Synonym, Contraction, Typo, Dropout
│   │   ├── syntactic.py     # Clause Reorder, Passive/Active, Question
│   │   ├── semantic.py      # Paraphrase, Negation, Antonym
│   │   ├── adversarial.py   # Injection, Jailbreak, Evasion, Drift
│   │   └── manager.py       # Orchestrates all perturbation types
│   ├── models/              # Multi-architecture model support
│   │   ├── seq2seq.py       # Flan-T5 family runner
│   │   ├── causal.py        # GPT-2, Phi, Mistral runner
│   │   └── factory.py       # Architecture-aware model factory
│   ├── evaluation/          # Comprehensive evaluation suite
│   │   ├── lexical_metrics.py    # BLEU, ROUGE, chrF, Edit Distance
│   │   ├── semantic_metrics.py   # Cosine Similarity, BERTScore
│   │   ├── advanced_metrics.py   # METEOR, PSI (composite)
│   │   ├── statistical.py        # Variance, Stability, CoV
│   │   ├── advanced_stats.py     # t-test, ANOVA, Cohen's d, CI
│   │   └── evaluator.py          # Unified evaluation orchestrator
│   ├── tasks/               # NLP task definitions
│   │   ├── question_answering.py
│   │   ├── summarization.py
│   │   ├── code_generation.py
│   │   └── sentiment_analysis.py
│   ├── optimization/        # Prompt improvement
│   │   ├── prompt_ranking.py     # Stability-based variant ranking
│   │   ├── prompt_ensemble.py    # Multi-variant consensus
│   │   └── auto_refine.py        # Iterative prompt refinement
│   └── visualization/       # Chart generation
│       └── charts.py        # Matplotlib visualizations
├── data/prompts/            # Curated prompt datasets (JSON)
├── tests/                   # Comprehensive test suite (67 tests)
├── app.py                   # Streamlit multi-page dashboard
├── main.py                  # CLI entry point (5 modes)
├── config.py                # Legacy backward-compatibility bridge
└── requirements.txt
```

---

## Features

### Perturbation Types (15 total)

| Category | Technique | Description |
|----------|-----------|-------------|
| **Lexical** | Synonym Replacement | Replace words with WordNet synonyms |
| **Lexical** | Contraction Expansion | Toggle contractions (can't ↔ cannot) |
| **Lexical** | Keyboard Typo | Simulate adjacent-key typing errors |
| **Lexical** | Word Dropout | Randomly remove words |
| **Syntactic** | Clause Reorder | Shuffle sentence components |
| **Syntactic** | Passive/Active Swap | Transform voice constructions |
| **Syntactic** | Question Transform | Convert question types |
| **Semantic** | Paraphrase | Template-based meaning preservation |
| **Semantic** | Negation Flip | Insert/remove negation |
| **Semantic** | Antonym Replacement | Replace adjectives with antonyms |
| **Adversarial** | Prompt Injection | System-override instructions |
| **Adversarial** | Jailbreak Pattern | Known jailbreak framings |
| **Adversarial** | Character Evasion | Homoglyph/zero-width substitution |
| **Adversarial** | Semantic Drift | Contradictory context appending |

### Evaluation Metrics

| Category | Metrics |
|----------|---------|
| **Lexical** | BLEU, ROUGE-1/2/L, chrF, METEOR, Edit Distance |
| **Semantic** | Cosine Similarity (SentenceBERT), BERTScore |
| **Composite** | Prompt Sensitivity Index (PSI) |

### Statistical Tests

| Test | Purpose |
|------|---------|
| **Paired t-test** | Variant vs. original significance |
| **One-way ANOVA** | Cross-category comparison |
| **Cohen's d** | Practical effect size |
| **Confidence Intervals** | 95% CI for all metrics |
| **Bonferroni Correction** | Multiple comparison adjustment |

---

## Installation

```bash
pip install -r requirements.txt
```

### Environment Setup

```bash
copy .env.example .env
# Edit .env and add: HF_TOKEN=your_huggingface_token
```

### Required NLTK Data

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('wordnet')
```

---

## Usage

### CLI Modes

```bash
# Legacy single-prompt mode
python main.py --prompt "Explain machine learning"

# Pipeline mode (multi-prompt with task)
python main.py --mode pipeline --task question_answering --model flan-t5-base

# Multi-run mode (repeated sampling for statistical rigor)
python main.py --mode multirun --task summarization --n-runs 5

# Cross-model comparison
python main.py --mode compare --models flan-t5-base gpt2

# Batch experiments (multiple tasks x models)
python main.py --mode batch --models flan-t5-small gpt2 --n-runs 3

# Discovery commands
python main.py --list-models
python main.py --list-tasks
```

### Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard provides 5 pages:
- **Home** — Overview and recent results
- **Experiment** — Configure and run experiments interactively
- **Results Explorer** — Interactive charts and metric analysis
- **Statistical Analysis** — t-tests, ANOVA, effect sizes, CIs
- **Prompt Library** — Browse and select curated prompts

### Python API

```python
from src.core.pipeline import Pipeline
from src.core.experiment import Experiment
from src.perturbations.manager import PerturbationManager
from src.models.factory import create_model_runner
from src.evaluation.evaluator import Evaluator

# Create components
pm = PerturbationManager()
runner = create_model_runner("flan-t5-base")
evaluator = Evaluator(enable_meteor=True, enable_psi=True)

# Build pipeline
pipeline = Pipeline(
    perturbation_engine=pm,
    model_runner=runner,
    evaluator=evaluator,
)

# Define and run experiment
experiment = Experiment(
    name="my_experiment",
    prompts=["Explain machine learning"],
    perturbation_types=["lexical", "syntactic", "semantic"],
)
result = pipeline.run(experiment)

# Save results
result.save("outputs/")
df = result.to_dataframe()
```

---

## Configuration

All configuration is type-safe via Pydantic v2:

```python
from src.config.settings import ExperimentConfig, ModelConfig

config = ExperimentConfig(
    name="my_experiment",
    model=ModelConfig(
        model_name="google/flan-t5-base",
        temperature=0.0,
        max_new_tokens=512,
    ),
    n_runs=5,
)
config.save("experiments/my_config.json")
```

---

## Testing

```bash
# Run all tests
python -m unittest discover tests -v

# Run specific test modules
python -m unittest tests.test_core -v      # Core (52 tests)
python -m unittest tests.test_phase5 -v    # Multi-run & Batch (8 tests)
python -m unittest tests.test_phase6 -v    # Optimization & Adversarial (7 tests)
```

---

## Research Paper Reference

This framework implements the methodology described in:

> **"An Empirical Study of Prompt Sensitivity and Output Stability in Generative Language Models"**
>
> The study systematically evaluates how minor modifications to input prompts
> — including synonym substitution, syntactic restructuring, and semantic
> paraphrasing — affect the consistency and reliability of outputs from
> transformer-based language models.

### Key Findings Supported by This Framework

1. **All 7 core metrics** show statistically significant prompt sensitivity (p < 0.001)
2. **Large effect sizes** (Cohen's d > 0.8) for ROUGE, chrF, cosine similarity, and edit distance
3. **No significant difference** across perturbation categories (ANOVA p > 0.05), suggesting models are equally sensitive to all perturbation types
4. **Temperature=0 does not eliminate sensitivity** — perturbation variance persists even with deterministic generation

---

## License

MIT License — see [LICENSE](LICENSE) for details.
