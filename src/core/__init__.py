"""Core module -- experiment orchestration and pipeline management."""

from src.core.registry import Registry, get_registry
from src.core.experiment import Experiment, ExperimentResult
from src.core.pipeline import Pipeline
from src.core.multi_run import MultiRunRunner, MultiRunExperimentResult
from src.core.batch_runner import BatchRunner, BatchResult
from src.core.checkpoint import CheckpointManager

__all__ = [
    "Registry",
    "get_registry",
    "Experiment",
    "ExperimentResult",
    "Pipeline",
    "MultiRunRunner",
    "MultiRunExperimentResult",
    "BatchRunner",
    "BatchResult",
    "CheckpointManager",
]
