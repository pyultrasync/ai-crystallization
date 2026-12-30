"""Adopt an existing typed function as a route: `@crystallize(crystals=..., root=...)`."""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import random
from collections import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeVar, cast, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from pydantic.errors import PydanticUserError

from .announcements import StageCallback
from .canary import DEFAULT_CANARY_RATE
from .crystal import Crystal, CrystalRegistry
from .dispatch import _check_settings, _serve, serve
from .routes import Route
from .scout import _MIN_ROWS_DEFAULT
from .state import DEFAULT_ERROR_LIMIT, STORE_FILE

__all__ = ["crystallize"]

P = ParamSpec("P")
R = TypeVar("R")

_STRICT = ConfigDict(strict=True, protected_namespaces=())
_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
# Recording a lazy value would consume it before the caller sees it.
_LAZY = (
    abc.Iterable,
    abc.Iterator,
    abc.Generator,
    abc.Awaitable,
    abc.Coroutine,
    abc.AsyncIterable,
    abc.AsyncIterator,
    abc.AsyncGenerator,
)


@dataclass
class Adoption:
    """What `generate_candidate` needs to build a candidate for a decorated function."""

    route: Route
    name: str  # the developer registers candidates under it; without redaction, `route.key`
    state_path: Path
    crystals: CrystalRegistry  # the developer's: these candidates return plain values
    built: CrystalRegistry  # built or restored here: these return output_schema instances
    error_limit: float = DEFAULT_ERROR_LIMIT  # as in `serve()`
    replaced: Crystal | None = None  # the developer's candidate that a later build replaced

    def replace_registered(self) -> None:
        """Make the candidate in `built` current, until the developer registers another one."""
        self.replaced = self.crystals.get(self.name)


def adoption_of(target: object) -> Adoption | None:
    """The adoption of a function decorated with `@crystallize`, or None for anything else."""
    found = getattr(target, "_crystallized", None)
    return found if isinstance(found, Adoption) else None


def _is_lazy(annotation: Any) -> bool:
    return (get_origin(annotation) or annotation) in _LAZY or any(
        _is_lazy(arg) for arg in get_args(annotation)
    )


def _route_for(
    func: Callable[..., Any], name: str, redact: Callable[[BaseModel], BaseModel] | None
) -> Route:
    """Derive the route's schemas from the annotations, or raise TypeError."""
    label = getattr(func, "__qualname__", repr(func))
    if not inspect.isfunction(func):
        raise TypeError(f"cannot crystallize {label}: not a plain function")
    if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
        raise TypeError(f"cannot crystallize {label}: generator functions are not supported")
    hints = get_type_hints(func, include_extras=True)
    fields: dict[str, Any] = {}
    for param in inspect.signature(func).parameters.values():
        if param.kind in _VARIADIC:
            raise TypeError(f"cannot crystallize {label}: *args and **kwargs are not supported")
        if param.name.startswith("_") or (
            param.name.startswith("model_") and hasattr(BaseModel, param.name)
        ):
            raise TypeError(
                f"cannot crystallize {label}: parameter name {param.name!r} is reserved"
            )
        if param.name not in hints:
            raise TypeError(
                f"cannot crystallize {label}: parameter {param.name!r} has no type annotation"
            )
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param.name] = (hints[param.name], default)
    if "return" not in hints:
        raise TypeError(f"cannot crystallize {label}: no return type annotation")
    if any(_is_lazy(hint) for hint in hints.values()):
        raise TypeError(
            f"cannot crystallize {label}: iterator, iterable and awaitable types are not supported"
        )
    try:
        input_schema = create_model(f"{func.__name__}_input", __config__=_STRICT, **fields)
        output_schema = create_model(
            f"{func.__name__}_output", __config__=_STRICT, result=(hints["return"], ...)
        )
        for schema in (input_schema, output_schema):
            schema.model_json_schema()  # refuses types that cannot be recorded as JSON
    except PydanticUserError as exc:
        raise TypeError(f"cannot crystallize {label}: {exc}") from exc
    return Route(
        key=name,
        input_schema=input_schema,
        output_schema=output_schema,
        instructions=inspect.getdoc(func) or "",
        redact=redact,
    )


def crystallize(
    *,
    crystals: CrystalRegistry,
    root: Path,
    name: str | None = None,
    auto_advance: bool = True,
    canary_rate: float = DEFAULT_CANARY_RATE,
    canary_rng: Callable[[], float] = random.random,
    min_window: int | None = None,
    min_rows: int = _MIN_ROWS_DEFAULT,
    on_stage_change: StageCallback | None = None,
    redact: Callable[[BaseModel], BaseModel] | None = None,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Serve a typed function through `serve()`, with the function as the live answer.

    `root` is the one store location: the folder whose `state.db` holds the route state, the
    built candidates, the corpus, both ledgers and the call records. `serve()` with
    `state_path=root / "state.db"` uses the same store.

    Calls are recorded by default: real arguments and return values are written as
    plain JSON in that file, unless `redact` hides parts of them. The route's persisted stage
    decides what a call does:

    - recorded, scouted, built: the function answers; one corpus row in `root/state.db`.
    - shadowing: the function answers; the crystal then runs inline and one comparison
      row goes to the shadow ledger in `root/state.db`. A corpus row is written only if
      the crystal is a lookup built here, for each input it declines and, once an answer
      contradicted it, for every call.
    - serving: the crystal answers, if it is the candidate that was promoted. Any other
      candidate is a replacement, compared on the calls the function answers; with
      `auto_advance` on, the stored promoted candidate meanwhile keeps answering what it covers.
      Without a stored copy, or with `auto_advance` off, a replacement is handled as in
      shadowing. When a crystal answers, the function is not called, except on a sample
      of calls (the canary), where it runs in the background and only its answer is compared
      (match: row in the serving ledger in `root/state.db`; diff: row in the shadow ledger in
      `root/state.db`, also a corpus row if the crystal is a lookup built here, and the route
      returns to shadowing unless `error_limit` allows the diff). If the crystal misses, raises or
      returns a value that does not fit the return annotation, one row goes to the serving ledger
      in `root/state.db`, then the function answers and is recorded.
    - retired: the function answers; no corpus row is written.

    At every stage an answered call also adds one row to the call ledger in `root/state.db`: whether
    the function ("model") or the crystal answered, and the latency in seconds. If the function
    makes a model call, it can add that call's token counts to the row with `report_usage`;
    otherwise the row's usage is unknown.

    The route advances by itself when its evidence is present (see `advancement.py`): without a
    registered candidate, a lookup of the recorded answers is built for it. With
    `auto_advance=False` transitions stay explicit, with `advance_persisted` on
    `StateStore(root / "state.db")`.

    Five settings are passed to `serve()` on every call (see its docstring): `canary_rate`
    (default 0.1; above 0, at most 1), `canary_rng` (default `random.random`; returns a number
    from 0 up to, not including, 1), `min_rows` (default 20) and `min_window` (default 1 for a
    lookup built here on a route without `redact`, else 20), both whole numbers, at least 1, and
    `error_limit` (default 0.05; 0, or from 0.005 to 0.3), which `generate_candidate` uses too. A
    bad value raises ValueError before the function is decorated.

    `on_stage_change` is called once for each stage change a call commits, as in `serve()`: inline,
    so it should return quickly, and an Exception it raises is only logged.

    `redact` gets a copy of the input object, with one attribute per parameter, and a copy of the
    answer object, with the one attribute `result`, and returns the redacted object. Only that is
    stored; the function still gets the real arguments and the caller the real answer. Records go
    under `<name>:redacted`. A candidate is still registered under `name`, and gets the redacted
    input. See `serve()` for an answer that `redact` changes.

    To supply a candidate, register it in `crystals`, before or after decorating, as
    `Crystal(route_key=name, impl=...)`. `impl` receives one object with an attribute per
    parameter and returns a plain value of the function's return type.

    To have the configured model write a candidate from the recorded calls, pass the decorated
    function to `generate_candidate`, or name it to `python -m ai_crystallization`. Nothing else
    starts that: decorating, importing and calling the function never do.

    `name` is the route key and must be unique under `root`. It defaults to the function's
    `module.qualname`, so set it to keep the history when the function is renamed or moved.

    The function's own exceptions reach the caller unchanged, except in the canary, where
    they are logged. Arguments or return values that do not match the annotations raise
    TypeError. Generator functions (blocking or async), methods, `*args`/`**kwargs`,
    missing annotations and types that cannot be recorded as JSON raise TypeError when
    decorated.

    An `async def` function stays a coroutine function and is awaited where a blocking one is
    called. Store reads and writes and the crystal stay synchronous, so each call briefly blocks
    the event loop. A cancelled call propagates and is not recorded.

    For the canary the function runs on a background thread, beside other calls, with a copy of the
    arguments as they were at the call. An `async def` function runs there on an event loop of its
    own, so it must open its client itself: one bound to the caller's loop is not supported. Call
    `wait_for_comparisons()` before shutdown.
    """
    _check_settings(canary_rate, canary_rng, min_window, min_rows, on_stage_change, error_limit)

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        own_name = name or f"{getattr(func, '__module__', '')}.{getattr(func, '__qualname__', '')}"
        route = _route_for(func, own_name, redact)
        signature = inspect.signature(func)
        # `built` is kept: it holds the candidates serve() and generate_candidate() build.
        state_path = root / STORE_FILE
        adoption = Adoption(
            route,
            own_name,
            state_path,
            crystals,
            built=CrystalRegistry(),
            error_limit=error_limit,
        )

        def typed_crystals() -> CrystalRegistry:
            """The route's current candidate, answering with output_schema instances."""
            candidate = crystals.get(own_name)
            if candidate is None or candidate is adoption.replaced:
                return adoption.built
            # Shared, so the promoted candidate is looked up once and not on every call.
            typed = CrystalRegistry(_promoted=adoption.built._promoted)

            @functools.wraps(candidate.impl)  # keeps the candidate's crystal_id
            def typed_crystal(payload: BaseModel) -> Any:
                answer = candidate.impl(payload)
                try:
                    return route.output_schema(result=answer)
                except ValidationError:
                    return None  # not an output_schema instance: serve() rows it as malformed

            typed.register(
                Crystal(
                    route_key=route.key,
                    impl=typed_crystal,
                    adapts=candidate.adapts or candidate.impl,
                )
            )
            return typed

        def recorded_input(*args: P.args, **kwargs: P.kwargs) -> BaseModel:
            arguments = signature.bind(*args, **kwargs).arguments
            try:
                return route.input_schema(**arguments).model_copy(deep=True)
            except ValidationError as exc:
                raise TypeError(
                    f"arguments of {route.key!r} do not match its annotations: {exc}"
                ) from exc

        def typed_answer(answer: Any) -> BaseModel:
            try:
                return route.output_schema(result=answer)
            except ValidationError as exc:
                raise TypeError(
                    f"return value of {route.key!r} does not match its annotation: {exc}"
                ) from exc

        def returned(served: Any, answers: list[tuple[BaseModel, Any]]) -> Any:
            for typed, answer in answers:
                if served is typed:
                    return answer  # the function's own object
            # The crystal answered, even if the canary ran the function. output_schema is made at
            # run time, with a `result` field.
            return served.result

        settings: dict[str, Any] = {
            "state_path": adoption.state_path,
            "auto_advance": auto_advance,
            "canary_rate": canary_rate,
            "canary_rng": canary_rng,
            "min_window": min_window,
            "min_rows": min_rows,
            "on_stage_change": on_stage_change,
            "error_limit": error_limit,
        }

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            payload = recorded_input(*args, **kwargs)
            answers: list[tuple[BaseModel, Any]] = []
            kept_args, kept_kwargs = copy.deepcopy((args, kwargs))

            def live(request: BaseModel) -> BaseModel:
                if request is payload:
                    answer = func(*args, **kwargs)
                else:  # the canary, in the background: the caller may have changed its arguments
                    answer = func(*kept_args, **kept_kwargs)
                typed = typed_answer(answer)
                answers.append((typed, answer))
                return typed

            served = serve(route, payload, crystals=typed_crystals(), live=live, **settings)
            return returned(served, answers)

        @functools.wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            payload = recorded_input(*args, **kwargs)
            answers: list[tuple[BaseModel, Any]] = []
            kept_args, kept_kwargs = copy.deepcopy((args, kwargs))

            async def live(request: BaseModel) -> BaseModel:
                if request is payload:
                    answer = await cast(Any, func(*args, **kwargs))
                else:  # the canary, in the background: the caller may have changed its arguments
                    answer = await cast(Any, func(*kept_args, **kept_kwargs))
                typed = typed_answer(answer)
                answers.append((typed, answer))
                return typed

            served = await _serve(
                route, payload, crystals=typed_crystals(), live=live, run=asyncio.run, **settings
            )
            return returned(served, answers)

        decorated = async_wrapper if inspect.iscoroutinefunction(func) else wrapper
        setattr(decorated, "_crystallized", adoption)  # after wraps(), which copies func's own
        return cast(Callable[P, R], decorated)

    return decorate
