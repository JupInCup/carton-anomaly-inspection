"""Tiny name -> factory registry so components can be selected from configuration."""
from __future__ import annotations

from typing import Any, Callable, Dict


class Registry:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(factory: Callable[..., Any]) -> Callable[..., Any]:
            self._factories[name] = factory
            return factory
        return decorator

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name not in self._factories:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self._factories)}")
        return self._factories[name](*args, **kwargs)

    def names(self) -> list:
        return sorted(self._factories)
