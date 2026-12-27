from __future__ import annotations

import contextvars
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel

from ai_crystallization.lifecycle import TransitionRefused
from ai_crystallization.shadow import ShadowRow, _compare, _recorded_json, append_row_or_log

DEFAULT_CANARY_RATE = 0.1

# Comparisons that run at the same time. More of them wait, so that a burst of sampled calls does
# not become a burst of model calls.
_MAX_RUNNING = 8
_pools: dict[int, ThreadPoolExecutor] = {}  # by process id: a forked child has no threads yet
_pools_lock = threading.Lock()
_waiting = threading.Lock()  # held by the one caller that waits


def run_in_background(compare: Callable[[], object]) -> None:
    """Run `compare` on a background thread, in a copy of the caller's context. It must handle its
    own exceptions. Raises RuntimeError when no thread can be started."""
    with _pools_lock:
        pool = _pools.get(os.getpid())
        if pool is None:
            pool = _pools[os.getpid()] = ThreadPoolExecutor(_MAX_RUNNING, "canary")
        pool.submit(contextvars.copy_context().run, compare)


def wait_for_comparisons() -> None:
    """Return when no canary comparison is pending or running and their threads have ended.

    Call it before shutdown and before reading what a comparison recorded. Until a comparison that
    finds a diff has ended, the crystal may answer more calls. Comparisons that start during the
    wait are waited for too, and there is no time limit.

    A normal Python exit without it also waits, but a live call that then needs a new thread or
    executor can fail, which is logged and loses that comparison. A killed process loses the
    pending ones.

    It blocks, so async code runs it with `asyncio.to_thread`. Never call it from a live function
    or from `on_stage_change`: the comparison that runs them would wait for itself."""
    with _waiting:
        while True:
            with _pools_lock:
                pool = _pools.pop(os.getpid(), None)
            if pool is None:
                return
            pool.shutdown()


def demote(route_id: str) -> None:
    """Used when `canary_compare` gets no `demote_route`: refuse, as nothing would be persisted."""
    raise TransitionRefused(f"no persisted demotion was supplied for route {route_id!r}")


def canary_compare(
    route_id: str,
    live: BaseModel | Callable[[], BaseModel | None],
    candidate: BaseModel,
    *,
    rng: Callable[[], float] = random.random,
    sample_rate: float = DEFAULT_CANARY_RATE,
    now: Callable[[], float] = time.time,
    identity: str | None = None,
    input_json: str | None = None,
    ledger_path: Path | None = None,
    demote_route: Callable[[str], object] | None = None,
) -> ShadowRow | None:
    """Sample a live-vs-crystal comparison; demote on diff.

    Pass the crystal's `Crystal.identity` and, as `ledger_path`, the store file (the `state_path`
    of `serve()`): a diff is then written to its shadow ledger, before the demotion, and blocks
    promoting that candidate again. A match is returned but not written, because serving agreement
    is not promotion evidence. A diff that cannot be written is logged and the route is still
    demoted; what `demote_route` raises reaches the caller.

    The row carries both answers in the form shadow rows use, and `input_json`, the input as
    recorded before the crystal ran.

    `live` may be a function, called only when the call is sampled; returning None means there
    is no live answer to compare, so no row and no demotion. `demote_route` persists the
    demotion of the route it is given."""
    if rng() >= sample_rate:
        return None
    answer = live if isinstance(live, BaseModel) else live()
    if answer is None:
        return None
    diffs = _compare(answer, candidate)
    outcome: Literal["canary_match", "canary_diff"] = "canary_match" if not diffs else "canary_diff"
    row = ShadowRow(
        ts=now(),
        route_key=route_id,
        outcome=outcome,
        diff_fields=diffs,
        candidate=identity,
        input_json=input_json,
        live_output_json=_recorded_json(answer),
        candidate_output_json=_recorded_json(candidate),
    )
    if outcome == "canary_diff":
        if ledger_path is not None:
            append_row_or_log(ledger_path, row)
        (demote_route or demote)(route_id)
    return row
