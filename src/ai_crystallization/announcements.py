"""Announce each committed history row: one log line, then one call to the optional callback.

The line is logged at WARNING for the cause `CANARY_DIFF` and at INFO for every other. The log
record also has the field `cause`, the `StageCause` of the change."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

__all__ = ["StageCallback", "StageCause", "StageChange", "announce", "callbacks_deferred"]

_log = logging.getLogger(__name__)


class StageCause(StrEnum):
    """Why a route changed its stage. Every stage change carries one."""

    ADVANCEMENT = "advancement"
    REPLACEMENT = "replacement"  # both moves of a replacement
    CANARY_DIFF = "canary_diff"
    REDACTION = "redaction"
    UNLOADABLE = "unloadable"
    MANUAL = "manual"
    UNRECORDED = "unrecorded"  # stored by a version that recorded no cause


@dataclass(frozen=True)
class StageChange:
    """One row of a route's history, as given to the callback."""

    route_key: str
    from_stage: str
    to_stage: str
    evidence: str  # the recorded reason; "" when the row has none
    ts: str
    cause: StageCause


StageCallback = Callable[[StageChange], object]


class _Deferred(threading.local):
    queue: list[tuple[StageChange, StageCallback]] | None = None


_deferred = _Deferred()


def announce(change: StageChange, callback: StageCallback | None) -> None:
    """Log `change` now, and call `callback` now or when `callbacks_deferred` ends."""
    _log.log(
        logging.WARNING if change.cause is StageCause.CANARY_DIFF else logging.INFO,
        "route %r moved %s -> %s: %r",
        change.route_key,
        change.from_stage,
        change.to_stage,
        change.evidence,
        extra={"cause": change.cause},
    )
    if callback is None:
        return
    if _deferred.queue is None:
        _call(callback, change)
    else:
        _deferred.queue.append((change, callback))


def _call(callback: StageCallback, change: StageChange) -> None:
    try:
        callback(change)
    except Exception:  # must not cost the caller the answer
        _log.exception(
            "stage callback for route %r failed on %s -> %s",
            change.route_key,
            change.from_stage,
            change.to_stage,
        )


@contextmanager
def callbacks_deferred() -> Iterator[None]:
    """Keep this thread's callbacks until the block ends, also when it raises. Enter it before
    taking a lock, so that a callback may use the library. Inside another such block it joins
    that one."""
    if _deferred.queue is not None:
        yield
        return
    queue = _deferred.queue = []
    try:
        yield
    finally:
        _deferred.queue = None
        for change, callback in queue:
            _call(callback, change)
