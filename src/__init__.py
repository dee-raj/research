"""
PSOS - Prompt Sensitivity & Output Stability Analyzer

A modular Python framework for analyzing prompt sensitivity and output stability
in generative language models. Implements the methodology from:

"An Empirical Study of Prompt Sensitivity and Output Stability in
 Generative Language Models" by Dhurbaraj N. Joshi

Modules:
    config        - Pydantic-based configuration system
    core          - Experiment orchestration and pipeline
    perturbations - Lexical, syntactic, semantic prompt perturbations
    models        - Model runners (Seq2Seq, Causal, API-based)
    evaluation    - Metrics computation and statistical analysis
    tasks         - NLP task definitions (QA, summarization, etc.)
    visualization - Charts, dashboards, and report generation
    datasets      - Prompt library and benchmark management
"""

__version__ = "2.0.0"
__author__ = "Dhurbaraj N. Joshi"
