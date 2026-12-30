"""Crystal candidates — deterministic implementations of routes.

A crystal answers ONLY inputs it recognizes; anything else raises CrystalMiss
and the caller falls back to the model. A crystal that guesses is a defect:
the recognized-inputs contract is what makes shadow equivalence meaningful.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import threading
from dataclasses import dataclass, field, replace
from types import CodeType, FunctionType
from typing import Callable

from pydantic import BaseModel

from .announcements import callbacks_deferred

INITIAL_VERSION = 1  # what a Crystal built without a version reads as
_REGISTER_LOCK = threading.Lock()  # module-level so registries stay copyable


class CrystalMiss(Exception):
    """Input outside this crystal's recognized set — fall back to the model."""


def _stable_text(value: object) -> str:
    """The same text for the same value in every process. Raises ValueError for a value
    that is mutable or has no such text."""
    kind = type(value)
    if kind is int:
        return f"int:{value:x}"  # decimal text of a very large int is refused by Python
    if value is None or value is ... or kind in (bool, float, complex, str, bytes):
        return f"{kind.__name__}:{value!r}"
    if type(value) is tuple:
        return f"tuple({','.join(map(_stable_text, value))})"
    if type(value) is frozenset:
        return f"frozenset({','.join(sorted(map(_stable_text, value)))})"
    if type(value) is slice:  # a code constant from Python 3.14
        return f"slice{_stable_text((value.start, value.stop, value.step))}"
    if type(value) is CodeType:  # file name and line numbers are left out: moving code is no change
        return "code" + _stable_text(
            (
                value.co_code,
                value.co_consts,
                value.co_names,
                value.co_varnames,
                value.co_freevars,
                value.co_cellvars,
                value.co_argcount,
                value.co_posonlyargcount,
                value.co_kwonlyargcount,
                value.co_flags,
                value.co_exceptiontable,
            )
        )
    raise ValueError(f"no stable text for {kind.__name__}")


def candidate_identity(impl: Callable[..., object]) -> str | None:
    """`module.qualname@sha256` of a candidate, or None when it has no stable identity.

    The same code gives the same identity in every process on the same Python version.

    Covers the function's bytecode, constants, nested functions, defaults, captured values
    and `functools.partial` arguments.

    Does not cover helper functions it calls, module-level values it reads, imported modules
    or installed packages. A change there keeps the identity, so a promoted candidate keeps
    serving.

    None means the candidate can never serve: callers always get the live answer. Callable
    objects, bound methods, builtins and `lru_cache` wrappers get None, and so do functions
    whose default, captured or partial values are not None, numbers, strings, bytes, or
    tuples or frozensets of them.
    """
    func, bound = impl, []
    while type(func) is functools.partial:
        bound.append((func.args, tuple(sorted(func.keywords.items()))))
        func = func.func
    if type(func) is not FunctionType:
        return None
    try:
        text = _stable_text(
            (
                func.__code__,
                func.__defaults__,
                tuple(sorted((func.__kwdefaults__ or {}).items())),
                tuple(cell.cell_contents for cell in func.__closure__ or ()),
                tuple(bound),
            )
        )
    except ValueError:  # also raised by a captured variable that has no value yet
        return None
    return f"{func.__module__}.{func.__qualname__}@{hashlib.sha256(text.encode()).hexdigest()}"


@dataclass(frozen=True)
class Crystal:
    route_key: str
    impl: Callable[[BaseModel], BaseModel]  # raises CrystalMiss on unrecognized input
    version: int = INITIAL_VERSION  # assigned by CrystalRegistry.register, not by callers
    # The user's candidate when `impl` only adapts it, as under @crystallize. Else None.
    adapts: Callable[..., object] | None = None
    # The recorded inputs the model saw when it wrote this candidate. None for any other candidate.
    shown: tuple[str, ...] | None = None

    @property
    def identity(self) -> str | None:
        """See `candidate_identity`. Derived on each read, so a captured variable that is
        rebound after registration changes it."""
        return candidate_identity(self.impl if self.adapts is None else self.adapts)


def crystal_id(crystal: Crystal) -> str:
    """`module.qualname` of the crystal's code, for failure rows. It names the code but does
    not change with it; `Crystal.identity` does."""
    impl = inspect.unwrap(crystal.impl)
    while isinstance(impl, functools.partial):
        impl = impl.func
    named = impl if hasattr(impl, "__qualname__") else type(impl)
    return f"{named.__module__}.{named.__qualname__}"


@dataclass
class CrystalRegistry:
    _crystals: dict[str, Crystal] = field(default_factory=dict)
    # Per route, the model-written function that gathers its own evidence beside the current
    # candidate.
    _waiting: dict[str, Crystal] = field(default_factory=dict)
    # Highest version the store knows, per route opened with `reopen`.
    _stored: dict[str, int] = field(default_factory=dict)
    # Per route, and per place (True: waiting), the last candidate checked with `admits` and the
    # verdict.
    _admitted: dict[tuple[str, bool], tuple[Crystal, bool]] = field(default_factory=dict)
    # Per route, the promoted identity `open_candidates` could not load and the newest stored
    # version it saw.
    _unloadable: dict[str, tuple[str, int]] = field(default_factory=dict)
    # Per route, and per place (True: accepted beside the table), the identity last looked up and
    # its crystal; None: it has no copy to run.
    _promoted: dict[tuple[str, bool], tuple[str, Crystal | None]] = field(default_factory=dict)

    def register(
        self,
        crystal: Crystal,
        *,
        store: Callable[[Crystal], None] | None = None,
        waiting: bool = False,
    ) -> Crystal:
        """Make `crystal` the route's current candidate and return the stored, versioned copy.

        The registry assigns the version: one more than the highest it knows, from the current
        candidate and from the store once `reopen` ran for the route; 1 when it knows none. A
        version already set on `crystal` is ignored.

        `store` gets the versioned copy before it becomes current. If it raises, nothing is
        registered.

        A replacement candidate inherits the route's persisted stage but not its promotion. On
        a SERVING route the replacement is shadow-compared on the calls the model answers, until
        it is promoted on its own evidence. Meanwhile, with automatic advancement on, the stored
        promoted candidate keeps answering the inputs it covers (see `serve`).

        A version only orders a route's candidates. A candidate registered by hand is not
        stored, so its number can name other code after a restart. Promotion and evidence go
        by `Crystal.identity`.

        Only the library passes `waiting`: `crystal` then waits beside the current candidate and
        does not replace it. A candidate registered by hand, so without `store`, displaces a
        waiting function.
        """
        with callbacks_deferred(), _REGISTER_LOCK:  # `store` may commit a stage change
            current = self.current_version(crystal.route_key)
            known = max(
                INITIAL_VERSION - 1 if current is None else current,
                self._stored.get(crystal.route_key, INITIAL_VERSION - 1),
            )
            stored = replace(crystal, version=known + 1)
            if store is not None:
                store(stored)
            if store is None or crystal is self._waiting.get(crystal.route_key):
                self._waiting.pop(crystal.route_key, None)
            (self._waiting if waiting else self._crystals)[crystal.route_key] = stored
        return stored

    def reopen(
        self,
        route_key: str,
        highest: int,
        crystal: Crystal | None,
        waiting: Crystal | None = None,
    ) -> Crystal | None:
        """Continue a route from its store and return its current candidate: later versions are
        above `highest`, and `crystal` keeps its version and becomes current if there is none.
        `waiting` likewise becomes the waiting function if there is none."""
        with _REGISTER_LOCK:
            if crystal is not None:
                self._crystals.setdefault(route_key, crystal)
            if waiting is not None:
                self._waiting.setdefault(route_key, waiting)
            self._stored[route_key] = max(highest, self._stored.get(route_key, highest))
            return self._crystals.get(route_key)

    def reopened(self, route_key: str, highest: int = 0) -> bool:
        """Did `reopen` run for the route, and take in version `highest`?"""
        return self._stored.get(route_key, -1) >= highest

    def note_unloadable(self, route_key: str, found: tuple[str, int] | None) -> None:
        """Remember what could not be loaded for the route; None forgets it."""
        if found is None:
            self._unloadable.pop(route_key, None)
        else:
            self._unloadable[route_key] = found

    def unloadable(self, route_key: str) -> tuple[str, int] | None:
        return self._unloadable.get(route_key)

    def admits(self, crystal: Crystal, check: Callable[[], bool]) -> bool:
        """The verdict of `check` on `crystal`, which runs once per registered candidate."""
        key = (crystal.route_key, crystal is self._waiting.get(crystal.route_key))
        seen = self._admitted.get(key)
        if seen is None or seen[0] is not crystal:
            seen = self._admitted[key] = (crystal, check())
        return seen[1]

    def promoted(
        self,
        route_key: str,
        identity: str,
        load: Callable[[], Crystal | None],
        beside: bool = False,
    ) -> Crystal | None:
        """What `load` gives for the promoted `identity`; it runs once for each identity. `beside`
        means the function accepted beside the promoted table."""
        key = (route_key, beside)
        seen = self._promoted.get(key)
        if seen is None or seen[0] != identity:
            seen = self._promoted[key] = (identity, load())
        return seen[1]

    def supersede(self, old: Crystal, new: Crystal) -> None:
        """Make `new` current, with its own version, if `old` still is."""
        with _REGISTER_LOCK:
            if self._crystals.get(old.route_key) is old:
                self._crystals[old.route_key] = new

    def waiting(self, route_key: str) -> Crystal | None:
        """The model-written function that waits beside the route's current candidate."""
        return self._waiting.get(route_key)

    def adopt(self, crystal: Crystal) -> None:
        """Make `crystal` current if it is the route's waiting function."""
        with _REGISTER_LOCK:
            if self._waiting.get(crystal.route_key) is crystal:
                self._crystals[crystal.route_key] = self._waiting.pop(crystal.route_key)

    def get(self, route_key: str) -> Crystal | None:
        return self._crystals.get(route_key)

    def current_version(self, route_key: str) -> int | None:
        """Version of the route's current candidate, or None when it has none (as `get`)."""
        crystal = self._crystals.get(route_key)
        return None if crystal is None else crystal.version

    def dispatch(self, route_key: str, payload: BaseModel) -> BaseModel:
        """Run the route's crystal. Raises CrystalMiss when no crystal exists or
        the crystal does not recognize the input."""
        crystal = self._crystals.get(route_key)
        if crystal is None:
            raise CrystalMiss(f"no crystal for route {route_key!r}")
        return crystal.impl(payload)
