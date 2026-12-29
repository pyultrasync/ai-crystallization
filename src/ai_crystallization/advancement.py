"""Automatic advancement: after `serve` recorded a call, make the transitions its evidence supports.

- RECORDED or SCOUTED, no candidate: if the scout accepts the route, its lookup candidate is
  built and registered, and the route moves through SCOUTED and BUILT to SHADOWING. The route
  stays SCOUTED until one input has three identical answers. On a route that does not redact, the
  inputs recorded with two answers are left out of what the scout judges; on a redacting route one
  such input still blocks the first lookup.
- RECORDED, SCOUTED or BUILT with a candidate: to SHADOWING, whatever the scout reports.
- SHADOWING: to SERVING, when `advance_persisted` accepts the current candidate's window.
  Without a `min_window`, a lookup on a route that does not redact needs one match, and every other
  candidate 20.
- SERVING with a promoted built candidate that could not be loaded: back to RECORDED, then on as
  above.
- SERVING with a replacement as current candidate: the replacement is promoted in one stored
  change, when its own window is accepted as above. Until then the promoted candidate stays.
- SHADOWING, or SERVING with a replacement, when a live answer contradicted the current candidate
  and that is a lookup built here: it is replaced by a lookup without the inputs recorded with
  more than one output, once the scout accepts the rows of the other inputs. The stage stays, and
  the new lookup needs its own window.
- SHADOWING or SERVING, when the current candidate is a lookup built here that declined this call's
  input, and that input is now recorded at least three times, always with one output: the lookup
  is rebuilt with the inputs recorded since, if the scout accepts the record. If the current
  candidate is the promoted one this happens at once, and the rebuilt lookup is a replacement as
  above. A lookup still gathering its window is left alone until it declined as many compared
  calls in a row as it needs matches, times the number of versions since the promoted one; the
  growing limit lets one of the rebuilt lookups complete its window.
- SERVING otherwise, RETIRED: nothing.

Only calls the model answers add to a replacement's window. If the promoted candidate covers all
live traffic, the replacement is never promoted by itself.

No step reads the whole history. The scout judges totals the store keeps of all recorded rows. The
first lookup covers the RECENT_INPUTS inputs recorded last (see `state.py`), and older ones are
learned when they return.

The rules are those of `score_route`, `build_candidate`, `enter_shadow`, `advance_persisted` and
`replace_persisted`.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from .announcements import StageCallback, callbacks_deferred
from .build import (
    _is_built,
    _stage,
    build_candidate,
    corpus_totals,
    enter_shadow,
    is_contradicted_lookup,
    is_outgrown_lookup,
    load_promoted,
    may_shadow,
    rebuild_lookup,
)
from .crystal import Crystal, CrystalRegistry, crystal_id
from .lifecycle import (
    Stage,
    TransitionRefused,
    advance_persisted,
    demote_unloadable,
    matches_needed,
    misses_in_a_row,
    replace_persisted,
    shadow_window,
)
from .routes import Route
from .scout import score_route
from .state import StateStore, utc_text

__all__ = ["STATE_LOCK", "advance_route"]

_log = logging.getLogger(__name__)

# Lets one thread at a time score, build and replay, so that threads do not repeat that work. The
# store commits each transition once, for threads and processes alike.
STATE_LOCK = threading.Lock()

_BEFORE_SHADOW = frozenset({Stage.RECORDED, Stage.SCOUTED, Stage.BUILT})


def advance_route(
    route: Route,
    *,
    state_path: Path,
    crystals: CrystalRegistry,
    now: Callable[[], float],
    min_window: int | None,
    min_rows: int,
    on_stage_change: StageCallback | None = None,
    input_json: str | None = None,
) -> None:
    """Advance `route` as far as its evidence supports. Never raises an Exception: a step that
    fails is logged, leaves the route in the stage it had reached, and is tried again after the
    next call. `min_window` and `min_rows` govern this call's decision only; neither is stored.
    `on_stage_change` is called once STATE_LOCK is released. `input_json` is the recorded form of
    the input the model just answered; without it no lookup is rebuilt to cover more inputs."""
    try:
        with callbacks_deferred(), STATE_LOCK:
            store = StateStore(state_path, on_stage_change, only=route.key)
            store.load()
            stage = _stage(store, route.key)
            unloadable = crystals.unloadable(route.key)
            if (
                stage is Stage.SERVING
                and unloadable is not None
                and demote_unloadable(store, route.key, unloadable, ts=utc_text(now()))
            ):
                stage = Stage.RECORDED
            if stage in _BEFORE_SHADOW:
                _to_shadowing(route, store, stage, crystals, now, min_rows, on_stage_change)
            elif stage in (Stage.SHADOWING, Stage.SERVING):
                _replace_lookup(route, store, stage, crystals, min_window, min_rows, input_json)
                _to_serving(route, store, stage, crystals, now, min_window)
    except TransitionRefused as exc:  # no evidence yet, or another process was first
        _log.debug("route %r was not advanced: %s", route.key, type(exc).__name__)
    except Exception as exc:  # must not cost the caller the answer
        # Only the type: the text of a validation error quotes the recorded data.
        _log.error("advancing route %r failed (%s)", route.key, type(exc).__name__)


def _to_shadowing(
    route: Route,
    store: StateStore,
    stage: Stage,
    crystals: CrystalRegistry,
    now: Callable[[], float],
    min_rows: int,
    on_stage_change: StageCallback | None,
) -> None:
    store.path.parent.mkdir(parents=True, exist_ok=True)
    if crystals.get(route.key) is None and stage is not Stage.BUILT:
        totals = corpus_totals(route, store, min_rows=min_rows, one_answer=route.redact is None)
        score = score_route(totals, route.key, min_rows=min_rows)
        if not score.accepted:
            return
        if stage is Stage.RECORDED:
            advance_persisted(
                store,
                route.key,
                stage,
                ts=utc_text(now()),
                evidence=f"scout accepted: {score.repetition} rows, "
                f"determinism {score.determinism}",
            )
        built = build_candidate(
            route,
            state_path=store.path,
            crystals=crystals,
            move_ts=utc_text(now()),
            recent=True,
            on_stage_change=on_stage_change,
        )
        if built.crystal is None:
            return
    crystal = crystals.get(route.key)
    if crystal is None or not may_shadow(route, crystal, crystals, state_path=store.path):
        return
    enter_shadow(
        route,
        state_path=store.path,
        crystals=crystals,
        ts=utc_text(now()),
        evidence=None if _is_built(crystal) else f"registered candidate {crystal_id(crystal)}",
        unscouted=True,
        recent=True,
        on_stage_change=on_stage_change,
    )


def _replace_lookup(
    route: Route,
    store: StateStore,
    stage: Stage,
    crystals: CrystalRegistry,
    min_window: int | None,
    min_rows: int,
    input_json: str | None,
) -> None:
    """Rebuild the current candidate if it is a contradicted lookup, or one that the record has
    outgrown. The promoted candidate of a SERVING route stays promoted and keeps answering."""
    crystal = crystals.get(route.key)
    state = store.get_route(route.key)
    promoted = None if state is None else state.promoted_candidate
    if crystal is None:
        return
    gathering = stage is not Stage.SERVING or crystal.identity != promoted
    due = gathering and is_contradicted_lookup(route, crystal, crystals, state_path=store.path)
    if not due and input_json is not None:
        due = is_outgrown_lookup(route, crystal, store, input_json) and not (
            gathering and _may_complete(route, crystal, promoted, store, crystals, min_window)
        )
    if due:
        rebuild_lookup(route, crystal, store, crystals, min_rows=min_rows)


def _may_complete(
    route: Route,
    crystal: Crystal,
    promoted: str | None,
    store: StateStore,
    crystals: CrystalRegistry,
    min_window: int | None,
) -> bool:
    """May the unpromoted lookup `crystal` still complete its window? Yes, until it declined
    as many compared calls in a row as it needs matches, times the number of versions since the
    promoted one. The limit grows with each rebuild, so that a covered input that arrives rarely
    can still complete the window of one of them.

    On a SERVING route a rebuild adds no model calls while the model's answers are stable. In
    SHADOWING, giving up a stalled window forfeits fewer matches than it needs."""
    serving = None if promoted is None else load_promoted(route, promoted, store, crystals)
    builds = crystal.version - (0 if serving is None else serving.version)
    needed = matches_needed(route.key, crystal.identity, min_window)
    return misses_in_a_row(store.path, route.key, crystal.identity) < needed * max(builds, 1)


def _to_serving(
    route: Route,
    store: StateStore,
    stage: Stage,
    crystals: CrystalRegistry,
    now: Callable[[], float],
    min_window: int | None,
) -> None:
    state = store.get_route(route.key)
    promoted = None if state is None else state.promoted_candidate
    crystal = crystals.get(route.key)
    identity = None if crystal is None else crystal.identity
    # `serve` lets only the promoted identity answer, so promoting any other gains nothing.
    if identity is None or (stage is Stage.SERVING and identity == promoted):
        return
    window = shadow_window(store.path, route.key)
    if window.candidate != identity:
        return
    ts = utc_text(now())
    evidence = (
        f"shadow window: {window.matches} matches, {window.diffs} diffs, {window.misses} misses"
    )
    if stage is Stage.SERVING:
        replace_persisted(
            store,
            route.key,
            promoted,
            ts=ts,
            window=window,
            min_window=min_window,
            evidence=evidence,
        )
    else:
        advance_persisted(
            store,
            route.key,
            stage,
            ts=ts,
            window=window,
            min_window=min_window,
            evidence=evidence,
        )
