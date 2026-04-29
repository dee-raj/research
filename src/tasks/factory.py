"""
Task factory — creates task instances and provides registry lookup.
"""

from __future__ import annotations

from typing import Dict, Optional

from src.tasks.base import BaseTask
from src.tasks.question_answering import QuestionAnsweringTask
from src.tasks.summarization import SummarizationTask
from src.tasks.code_generation import CodeGenerationTask
from src.tasks.sentiment_analysis import SentimentAnalysisTask


TASK_REGISTRY: Dict[str, type] = {
    "question_answering": QuestionAnsweringTask,
    "summarization": SummarizationTask,
    "code_generation": CodeGenerationTask,
    "sentiment_analysis": SentimentAnalysisTask,
}


def create_task(task_name: str) -> BaseTask:
    """Create a task instance by name."""
    if task_name not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise KeyError(f"Task '{task_name}' not found. Available: {available}")
    return TASK_REGISTRY[task_name]()


def list_tasks() -> Dict[str, str]:
    """Return dict of task_name → description."""
    return {
        name: cls().description
        for name, cls in TASK_REGISTRY.items()
    }
