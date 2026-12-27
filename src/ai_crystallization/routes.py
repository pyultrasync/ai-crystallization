"""Typed route registry — the unit of crystallization.

A Route is a named, schema-bound transformation (typed input -> typed output).
Routes without both schemas cannot register: the schemas are what make
recorded behavior comparable, and comparability is what makes a route
crystallizable at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Type

from pydantic import BaseModel

_REDACTED = ":redacted"  # ends the key of every route with a redaction function


class RouteExists(Exception):
    """A route key was registered twice — keys are identities, never overwritten."""


@dataclass(frozen=True)
class Route:
    key: str
    input_schema: Type[BaseModel]
    output_schema: Type[BaseModel]
    instructions: str  # the model-facing task description for this route
    # Makes what may be stored of an input or an answer, from a copy of it. The model still gets the
    # original input and the caller the original answer.
    redact: Callable[[BaseModel], BaseModel] | None = None

    def __post_init__(self) -> None:
        """Everything a store holds goes by the key, so a route that redacts has a key of its own:
        nothing recorded or built without redaction is ever read for it."""
        if self.redact is None:
            return
        if not callable(self.redact):
            raise ValueError(f"redact must be callable or None, not {self.redact!r}")
        if not self.key.endswith(_REDACTED):
            object.__setattr__(self, "key", self.key + _REDACTED)


@dataclass
class RouteRegistry:
    _routes: dict[str, Route] = field(default_factory=dict)

    def register(self, route: Route) -> Route:
        if route.key in self._routes:
            raise RouteExists(route.key)
        self._routes[route.key] = route
        return route

    def get(self, key: str) -> Route:
        return self._routes[key]

    def keys(self) -> list[str]:
        return sorted(self._routes)
