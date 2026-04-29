"""
Registry pattern for dynamic component registration.

Enables plugin-style architecture where models, metrics, perturbations,
and tasks can be registered at runtime via decorators or explicit calls.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Type
import logging

logger = logging.getLogger(__name__)


class ComponentRegistry:
    """Registry for a single component type (e.g., models, metrics)."""

    def __init__(self, component_type: str):
        self._type = component_type
        self._registry: Dict[str, Any] = {}

    def register(self, key: str, component: Any) -> None:
        """Register a component under the given key."""
        if key in self._registry:
            logger.warning(
                f"Overwriting existing {self._type} '{key}'"
            )
        self._registry[key] = component
        logger.debug(f"Registered {self._type}: {key}")

    def get(self, key: str) -> Any:
        """Retrieve a registered component. Raises KeyError if not found."""
        if key not in self._registry:
            available = ", ".join(sorted(self._registry.keys()))
            raise KeyError(
                f"{self._type} '{key}' not found. Available: {available}"
            )
        return self._registry[key]

    def list_keys(self) -> List[str]:
        """List all registered component keys."""
        return sorted(self._registry.keys())

    def has(self, key: str) -> bool:
        """Check if a component is registered."""
        return key in self._registry

    def __contains__(self, key: str) -> bool:
        return self.has(key)

    def __len__(self) -> int:
        return len(self._registry)


class Registry:
    """
    Central registry managing all component types.
    
    Usage:
        registry = Registry()
        registry.models.register("flan-t5-base", Seq2SeqRunner)
        registry.metrics.register("bleu", compute_bleu)
        registry.perturbations.register("lexical_synonym", synonym_replacement)
    """

    def __init__(self):
        self.models = ComponentRegistry("model")
        self.metrics = ComponentRegistry("metric")
        self.perturbations = ComponentRegistry("perturbation")
        self.tasks = ComponentRegistry("task")
        self.evaluators = ComponentRegistry("evaluator")

    def register_model(self, key: str) -> Callable:
        """Decorator to register a model class."""
        def decorator(cls: Type) -> Type:
            self.models.register(key, cls)
            return cls
        return decorator

    def register_metric(self, key: str) -> Callable:
        """Decorator to register a metric function."""
        def decorator(func: Callable) -> Callable:
            self.metrics.register(key, func)
            return func
        return decorator

    def register_perturbation(self, key: str) -> Callable:
        """Decorator to register a perturbation function."""
        def decorator(func: Callable) -> Callable:
            self.perturbations.register(key, func)
            return func
        return decorator

    def register_task(self, key: str) -> Callable:
        """Decorator to register a task class."""
        def decorator(cls: Type) -> Type:
            self.tasks.register(key, cls)
            return cls
        return decorator

    def summary(self) -> Dict[str, int]:
        """Return a summary of registered components."""
        return {
            "models": len(self.models),
            "metrics": len(self.metrics),
            "perturbations": len(self.perturbations),
            "tasks": len(self.tasks),
            "evaluators": len(self.evaluators),
        }


# ---------------------------------------------------------------------------
# Global registry singleton
# ---------------------------------------------------------------------------

_global_registry: Optional[Registry] = None


def get_registry() -> Registry:
    """Get or create the global component registry."""
    global _global_registry
    if _global_registry is None:
        _global_registry = Registry()
    return _global_registry
