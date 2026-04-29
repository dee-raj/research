"""NLP task definitions for prompt sensitivity experiments."""

from src.tasks.base import BaseTask
from src.tasks.question_answering import QuestionAnsweringTask
from src.tasks.summarization import SummarizationTask
from src.tasks.code_generation import CodeGenerationTask
from src.tasks.sentiment_analysis import SentimentAnalysisTask
from src.tasks.factory import create_task, list_tasks, TASK_REGISTRY

__all__ = [
    "BaseTask",
    "QuestionAnsweringTask",
    "SummarizationTask",
    "CodeGenerationTask",
    "SentimentAnalysisTask",
    "create_task",
    "list_tasks",
    "TASK_REGISTRY",
]
