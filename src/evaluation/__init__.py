"""Evaluation module — metrics computation and statistical analysis."""

from src.evaluation.base import BaseMetric
from src.evaluation.lexical_metrics import (
    BLEUMetric,
    ROUGEMetric,
    ChrFMetric,
    EditDistanceMetric,
)
from src.evaluation.semantic_metrics import (
    CosineSimilarityMetric,
    BERTScoreMetric,
)
from src.evaluation.advanced_metrics import (
    METEORMetric,
    PromptSensitivityIndex,
)
from src.evaluation.statistical import StatisticalAnalyzer
from src.evaluation.advanced_stats import AdvancedStatisticalAnalyzer
from src.evaluation.evaluator import Evaluator

__all__ = [
    "BaseMetric",
    "Evaluator",
    "BLEUMetric",
    "ROUGEMetric",
    "ChrFMetric",
    "EditDistanceMetric",
    "CosineSimilarityMetric",
    "BERTScoreMetric",
    "METEORMetric",
    "PromptSensitivityIndex",
    "StatisticalAnalyzer",
    "AdvancedStatisticalAnalyzer",
]
