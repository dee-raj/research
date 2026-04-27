# Prompt Sensitivity Analyzer

A modular Python framework for analyzing prompt sensitivity and output stability in generative language models, based on the research paper methodology.

## Overview

This project implements the empirical study methodology from the research paper **"An Empirical Study of Prompt Sensitivity and Output Stability in Generative Language Models"**.

### Features
- **11 Perturbation Types**: 
  - Lexical (synonym, contraction, typo, dropout)
  - Syntactic (reorder, passive/active, question type)
  - Semantic (paraphrase, negation, antonym)
- **Deterministic Inference**: temperature=0, top_p=0.95, max_tokens=512
- **Evaluation Metrics**: BLEU, ROUGE (1/2/L), chrF, Cosine Similarity, Edit Distance
- **Statistical Analysis**: Variance, Stability Score, Coefficient of Variation
- **Visualizations**: Metrics comparison, variance analysis, perturbation comparison, correlation matrix

## Installation

```bash
pip install -r requirements.txt
```

### Environment Setup (Optional but Recommended)

This project supports `.env` files for storing sensitive configuration like HuggingFace tokens.

1. **Copy the example file:**
```bash
copy .env.example .env
```

2. **Edit `.env` and add your HuggingFace token:**
```
HF_TOKEN=your_huggingface_token_here
```

3. **Get a token from:** https://huggingface.co/settings/tokens

Having a token enables:
- Higher download rates from HuggingFace
- Access to gated models
- Faster model loading

### Required NLTK Data
```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('wordnet')
```

Or run once:
```python
import nltk
for resource in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'wordnet']:
    nltk.download(resource, quiet=True)
```

## Usage

### CLI
```bash
python main.py
```

### Streamlit UI
```bash
python -m streamlit run app.py
```

For headless mode:
```bash
python -m streamlit run app.py --server.headless true
```

## Configuration

Edit `config.py` to customize:

| Setting | Description | Default |
|---------|-------------|---------|
| `temperature` | Sampling temperature (0 = deterministic) | 0.0 |
| `top_p` | Nucleus sampling threshold | 0.95 |
| `max_new_tokens` | Maximum response length | 512 |
| `model_name` | HuggingFace model | google/flan-t5-base |
| `perturbation` types | Enable/disable perturbation categories | All enabled |

## Output Files

| File | Description |
|------|-------------|
| `evaluation_results.csv` | Full metrics for all variants |
| `variance_results.json` | Variance statistics per metric |
| `statistical_analysis.json` | Stability metrics (mean, std, diff) |
| `metrics_comparison.png` | Bar charts comparing all variants |
| `variance_analysis.png` | Variance by metric (sensitivity indicator) |
| `perturbation_comparison.png` | Lexical vs Syntactic vs Semantic comparison |
| `correlation_matrix.png` | Metric correlations heatmap |

## Project Structure

```
PSOS/
├── config.py            # Configuration settings
├── prompt_manager.py   # Prompt perturbation generation (11 types)
├── model_runner.py     # LLM inference (HuggingFace)
├── evaluator.py        # Metrics computation (BLEU, ROUGE, chrF, etc.)
├── main.py             # CLI orchestration
├── app.py              # Streamlit UI
├── requirements.txt    # Python dependencies
├── Readme.md           # This file
└── outputs/            # Generated results
```

## Sample Output

```
================================================================================
PROMPT SENSITIVITY EXPERIMENT
================================================================================

Original Prompt: Why is prompt sensitivity important in AI?
Configuration: temperature=0.0, top_p=0.95, max_new_tokens=512

--- Generated 11 Prompt Variants ---
  original, lexical_synonym, lexical_contraction, lexical_typo, 
  lexical_dropout, syntactic_reorder, syntactic_passive_active, 
  syntactic_question, semantic_paraphrase, semantic_negation, semantic_antonym

================================================================================
STABILITY ANALYSIS
================================================================================

cosine_similarity:
  Stability score:   0.5592
  Mean diff:         0.4408
  
bleu:
  Stability score:   0.3333
  Mean diff:         0.6667
  
Overall: Moderate sensitivity (stability ~0.52)
```

## Troubleshooting

### Common Issues

**1. Module Not Found: Levenshtein**
```bash
pip install python-Levenshtein
```

**2. NLTK Data Missing Errors**
```python
import nltk
nltk.download('all')
```
Or download specific resources:
```python
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')
```

**3. Model Download Issues**
- Ensure stable internet connection
- For faster downloads, set HuggingFace token:
```bash
export HF_TOKEN=your_token_here
```

**4. Out of Memory (OOM)**
- Reduce `max_new_tokens` in config.py (try 256)
- Use smaller model: change `flan-t5-base` to `flan-t5-small`
- Disable some perturbation types

**5. Streamlit Port Already in Use**
```bash
streamlit run app.py --server.port 8502
```

**6. BERTScore Not Available**
- Optional feature: `pip install bert-score`
- Framework works without it (uses fallback chrF implementation)

**7. Type Errors / LSP Warnings**
- These are false positives from type checker
- Code runs correctly at runtime

### Performance Tips

1. **Use GPU**: If CUDA available, model runs 10x faster
2. **Cache models**: First run downloads models, subsequent runs use cache
3. **Reduce perturbations**: Use fewer perturbation types for faster execution
4. **Batch processing**: Modify main.py to run multiple prompts sequentially
5. **Reduce tokens**: Lower `max_new_tokens` for quicker results

## Research Paper Reference

This framework implements the methodology from:

> **An Empirical Study of Prompt Sensitivity and Output Stability in Generative Language Models**
> 
> Key methodologies implemented:
> - Lexical perturbations (synonym, contraction, typo, dropout)
> - Syntactic perturbations (reordering, passive/active, clause swap)
> - Semantic perturbations (paraphrasing, negation, antonym)
> - Metrics: BLEU, ROUGE, chrF++, BERTScore
> - Deterministic generation: temperature=0

## License

This project is for research and educational purposes.

## Contributing

Feel free to extend the framework with:
- Additional perturbation types
- More evaluation metrics
- Different LLM models
- Export formats (JSON, Excel)