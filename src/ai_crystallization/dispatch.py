"""The public serve entry point: one call, routed by the route's persisted stage.

- RECORDED, SCOUTED, BUILT: live answer, plus one corpus row.
- SHADOWING: live answer; the crystal is compared and one shadow row is written. If the
  crystal is a lookup built by `build_candidate` and declines the input, one corpus row is written
  as well, so that a later lookup can cover it; a call it covers adds none. From the first live
  answer that contradicts such a lookup, live answers are also recorded in the corpus, until a
  lookup without the contradicted input replaces it (see `advancement.py`).
- SERVING, current candidate is the promoted one: the crystal answers, once its answer is
  checked against the output schema. A miss or a crystal failure (it raised, or its answer
  does not match the schema) writes one serving-ledger row, then the live answer is returned
  and recorded in the corpus. A sample of the crystal's answers is also compared with the live
  answer, in the background (see `canary.py`): the caller gets the crystal's answer at once, and
  more calls may get one before a diff is found. A match writes one serving-ledger row. A diff
  writes one shadow-ledger row, where it blocks promoting that candidate again, then persists the
  demotion to SHADOWING, together with one corpus row for the live answer if the candidate is a
  lookup. If the live call fails, the failure is logged and nothing else happens.
- RETIRED: live answer only; the crystal is not consulted and no corpus row is written.
- SERVING, current candidate is not the promoted one but a replacement:
  - `auto_advance` on: the stored promoted candidate answers as above, canary included. When it
    misses or fails, the live answer is returned and recorded, and the replacement is compared
    with it. The replacement takes over once its own window is clean. No model call is added for
    it, so if the promoted candidate covers all traffic its window never fills.
  - `auto_advance` off, or the promoted candidate has no stored copy that runs (hand-written code
    is not stored): as SHADOWING. With `auto_advance` off, promote the replacement with
    demote_persisted, then advance_persisted.

A model-written function has a place of its own beside a table of recorded answers, and before the
first table is built (see `CrystalRegistry.waiting`). At every stage but RETIRED it is compared with
each live answer the caller gets, in shadow rows of its own, written before those of the current
candidate. It answers no call until its own window is accepted. Without a table it is then promoted.
Beside a table it answers, on a SERVING route, what the promoted table declines, canary included. A
canary diff of such an answer demotes nothing; a route that redacts has one place; the `error_limit`
lets a model-written function differ now and then and gives it a new attempt after it was stopped
(see `serve`); at limit 0 one shadow row of a diff silences the function for good.

Every answered call, at every stage, also writes one row to the call ledger, a table of the store
(see `calls.py`): the source of the returned answer, the kind of the built candidate that gave it
(if one did), its latency and the token usage the model or live function reported, if any. A call
that raises writes none.

A route with no persisted state is RECORDED, the stage every route starts on. A
SERVING route with no recorded promoted candidate, as in state files written before it was
recorded, returns live answers until its current candidate is promoted. A candidate whose
identity is None is never the promoted one, and the first call that finds it logs one warning.

The first call for a route with no registered candidate loads the one `build_candidate` stored
in the state database (see `open_candidates`), and a later call loads one that another process has
stored since. On a SERVING route with `auto_advance` on, that call loads a newer unpromoted build as
the replacement. If loading fails, the route stays on live answers and a warning names it. A SERVING
route whose promoted built candidate does not load is then demoted to RECORDED (see
`advancement.py`); a store that cannot be read demotes nothing.

A built candidate is shadowed only if it reproduces the inputs recorded last (see `may_shadow`).
While it does not, the route is served and rowed as if it had no candidate.

The rows a call reads do not grow with the history: at most ROWS_PER_CALL when it builds and checks
no candidate, and at most MAX_ROWS_PER_CALL otherwise (see `state.py`).

After a call is recorded, the route makes the transitions its evidence supports (see
`advancement.py`), unless `auto_advance` is False.

The first call of a process that finds a repeated input with two answers in the record then logs one
warning for the route, with the counts that the report also shows.

A storage fault does not cost the caller the answer. A row that cannot be written is logged and
lost. If the stored state cannot be read, or its stage is empty or one this version does not know,
the fault is logged, the live answer is returned, no crystal runs and only the call row is
attempted. A demotion after a canary diff that cannot be saved is logged: the caller has its answer
already, and the crystal keeps answering until the next diff.

With `Route.redact`, every row holds the redacted input, and the crystal gets only that. The model
or `live` still gets the original input, and the caller an original answer:

- An answer is recorded and compared only if redaction leaves it as it is. The first live answer it
  changes writes one redacted corpus row that is not validated, and a SERVING route goes back to
  SHADOWING. From then on the route stays with the model and only call rows are written.
- A crystal's answer that redaction would change is a miss: the model answers that call.
- If redaction fails, or its result does not fit the schema, only the type of the error is logged.
  A failure on the input leaves the call to the model and stores the call row alone; one on a live
  answer keeps that input and answer out of the store.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Coroutine, Literal, TypeVar

from pydantic import BaseModel

from .advancement import advance_route
from .agent import ModelCallable, serve_route
from .announcements import StageCallback, StageCause
from .build import (
    _HAS_CANDIDATE,
    _is_built,
    is_contradicted_lookup,
    is_lookup,
    is_older_build,
    load_promoted,
    lookup_declines,
    may_shadow,
    open_candidates,
    two_answer_counts,
)
from .calls import CallRow, TokenUsage, append_call, collect_usage
from .canary import DEFAULT_CANARY_RATE, canary_compare, run_in_background
from .conformance import conforms
from .corpus import CorpusRecorder
from .crystal import Crystal, CrystalMiss, CrystalRegistry, crystal_id
from .lifecycle import (
    Stage,
    by_looks,
    demote_persisted,
    open_attempt,
    rule_answers,
    switch_off_rule,
)
from .routes import Route
from .scout import _MIN_ROWS_DEFAULT
from .shadow import ShadowRow, _compare, _recorded_json, append_row_or_log, serve_with_shadow
from .state import DEFAULT_ERROR_LIMIT, LARGEST_LIMIT, SMALLEST_LIMIT, StateStore, utc_text

__all__ = ["serve"]

_log = logging.getLogger(__name__)

T = TypeVar("T")

_warned: set[tuple[Path, str]] = set()  # the (store, route) pairs `_warn_two_answers` has logged
# Per (store, route), the last candidate `_warn_no_identity` has logged.
_unstable: dict[tuple[Path, str], Callable[..., object]] = {}
_WARNED_LOCK = threading.Lock()


def check_error_limit(error_limit: float) -> float:
    if (
        isinstance(error_limit, bool)
        or not isinstance(error_limit, (int, float))
        or not (error_limit == 0 or SMALLEST_LIMIT <= error_limit <= LARGEST_LIMIT)
    ):
        raise ValueError(
            f"error_limit must be 0 or a number from {SMALLEST_LIMIT} to {LARGEST_LIMIT}, "
            f"not {error_limit!r}"
        )
    return error_limit


def _check_settings(
    canary_rate: float,
    canary_rng: Callable[[], float],
    min_window: int | None,
    min_rows: int,
    on_stage_change: StageCallback | None = None,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> None:
    """Refuse a bad per-call setting. serve and crystallize both call this first."""
    check_error_limit(error_limit)
    if (
        isinstance(canary_rate, bool)
        or not isinstance(canary_rate, (int, float))
        or not 0 < canary_rate <= 1
    ):
        raise ValueError(f"canary_rate must be a number above 0 and at most 1, not {canary_rate!r}")
    if not callable(canary_rng):
        raise ValueError(f"canary_rng must be callable, not {canary_rng!r}")
    if on_stage_change is not None and not callable(on_stage_change):
        raise ValueError(f"on_stage_change must be callable or None, not {on_stage_change!r}")
    for name, value in (("min_window", min_window), ("min_rows", min_rows)):
        if name == "min_window" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a whole number of at least 1, not {value!r}")


def _persisted(state_path: Path, route_key: str) -> tuple[Stage, str | None]:
    """Read the stage and the promoted candidate from disk in one load. An unknown stage
    value raises ValueError."""
    store = StateStore(state_path, only=route_key)
    store.load()
    state = store.get_route(route_key)
    if state is None:
        return Stage.RECORDED, None
    return Stage(state.stage), state.promoted_candidate


def _open_candidates(
    route: Route, state_path: Path, crystals: CrystalRegistry, replacement: bool
) -> None:
    store = StateStore(state_path, only=route.key)
    try:
        store.load()
        if not crystals.reopened(route.key, store.newest_version(route.key)):
            open_candidates(route, store, crystals, replacement=replacement)
    except (OSError, sqlite3.Error, ValueError):  # tried again on the next call
        _log.exception("stored candidates of route %r could not be read", route.key)


def _load_promoted(
    route: Route, promoted: str, state_path: Path, crystals: CrystalRegistry
) -> Crystal | None:
    try:
        store = StateStore(state_path, only=route.key)
        return load_promoted(route, promoted, store, crystals)
    except (OSError, sqlite3.Error):  # tried again on the next call
        _log.exception("the promoted candidate of route %r could not be read", route.key)
        return None


def _count_comparisons(
    state_path: Path, route_key: str, candidates: set[str | None], error_limit: float
) -> None:
    """Above limit 0, count the comparisons of the model-written functions among `candidates` and of
    the accepted one, from this call on."""
    if not error_limit:
        return
    try:
        store = StateStore(state_path, only=route_key)
        store.load()
        state = store.get_route(route_key)
        for candidate in candidates | {None if state is None else state.accepted_function}:
            if candidate is not None and by_looks(candidate, error_limit):
                open_attempt(store, route_key, candidate, error_limit)
    except (OSError, sqlite3.Error):  # tried again on the next call
        _log.exception("the comparisons of route %r could not be counted", route_key)


def _load_accepted(
    route: Route, state_path: Path, crystals: CrystalRegistry, error_limit: float
) -> Crystal | None:
    """The function accepted beside the table. At limit 0, None once any comparison went against it:
    that shadow row stays, so it never answers again. Above 0, see `rule_answers`."""
    try:
        store = StateStore(state_path, only=route.key)
        store.load()
        state = store.get_route(route.key)
        accepted = None if state is None else state.accepted_function
        if accepted is None or not rule_answers(store, route.key, accepted, error_limit):
            return None
        return load_promoted(route, accepted, store, crystals, beside=True)
    except (OSError, sqlite3.Error):  # tried again on the next call
        _log.exception("the accepted function of route %r could not be read", route.key)
        return None


def _demote_promoted(
    state_path: Path,
    route_key: str,
    promoted: str | None,
    ts: str,
    on_stage_change: StageCallback | None,
    contradiction: tuple[str, str, str] | None,
    evidence: str = "canary_diff",
    cause: StageCause = StageCause.CANARY_DIFF,
    validated: bool = True,
) -> None:
    """Persist the demotion of `promoted` after a canary diff. The state is read again because
    the live call took time: if the route was already demoted or now serves another candidate,
    there is nothing to demote. `contradiction` is the (ts, input, live output) of a corpus row
    written in the same transaction, marked `validated` or not. `evidence` and `cause` are
    the reason the history gives for the demotion, as text and as a `StageCause`."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    store = StateStore(state_path, on_stage_change, only=route_key)
    with store.transaction():
        if contradiction is not None:
            store.append_corpus(route_key, *contradiction, validated)
        state = store.get_route(route_key)
        if (
            state is not None
            and state.stage == Stage.SERVING.value
            and state.promoted_candidate == promoted
        ):
            demote_persisted(store, route_key, Stage.SERVING, ts=ts, evidence=evidence, cause=cause)


def _warn_two_answers(state_path: Path, route_key: str) -> None:
    """Log, once per route and process, that the record holds a repeated input with two answers.
    It reads the stored totals, and nothing once the route has warned."""
    key = (state_path.absolute(), route_key)
    if key in _warned:
        return
    try:
        counts = two_answer_counts(route_key, StateStore(state_path, only=route_key))
    except (OSError, sqlite3.Error):  # must not cost the caller the answer
        _log.exception("the recorded answers of route %r could not be counted", route_key)
        return
    if counts is None:
        return
    with _WARNED_LOCK:
        if key in _warned:
            return
        _warned.add(key)
    _log.warning(
        "route %r has two answers for %d of %d repeated inputs: no code is built for those inputs, "
        "and they stay with the function",
        route_key,
        *counts,
    )


def _warn_no_identity(state_path: Path, crystal: Crystal) -> None:
    """Log, once for each candidate, that `crystal` has no stable identity and so never answers.
    Only a candidate registered by hand can lack one. The text quotes no captured value."""
    key = (state_path.absolute(), crystal.route_key)
    candidate = crystal.impl if crystal.adapts is None else crystal.adapts
    with _WARNED_LOCK:
        if _unstable.get(key) is candidate:
            return
        _unstable[key] = candidate
    _log.warning(
        "candidate %s of route %r can never answer: it has no stable identity, because of what it "
        "captures or is. Only a plain function has one, and only if its captured, default and "
        "partial values are None, numbers, strings, bytes, or tuples or frozensets of them",
        crystal_id(crystal),
        crystal.route_key,
    )


def _redacted(route: Route, value: BaseModel, schema: type[BaseModel]) -> BaseModel | None:
    """What may be kept of `value`: all of it without a redaction function, else what the function
    makes of a copy. None when it fails or its result does not fit `schema`."""
    if route.redact is None:
        return value
    try:
        shown = route.redact(value.model_copy(deep=True))
        if conforms(shown, schema):
            return shown
        problem = "the result does not fit the schema"
    except Exception as exc:
        problem = type(exc).__name__  # only the type: the text may quote the value
    _log.error("redaction for route %r failed (%s)", route.key, problem)
    return None


def _try_crystal(
    route: Route, payload: BaseModel, crystal: Crystal | None, now: Callable[[], float]
) -> BaseModel | ShadowRow:
    """The crystal's typed answer, or the ledger row saying why there is none."""
    if crystal is None:
        return ShadowRow(now(), route.key, "miss", [])
    try:
        answer = crystal.impl(payload)
    except CrystalMiss:
        return ShadowRow(now(), route.key, "miss", [])
    except Exception:
        return ShadowRow(now(), route.key, "candidate_failure", [], "raised", crystal_id(crystal))
    if not conforms(answer, route.output_schema):
        return ShadowRow(
            now(), route.key, "candidate_failure", [], "malformed", crystal_id(crystal)
        )
    if route.redact is not None:
        shown = _redacted(route, answer, route.output_schema)
        if shown is None or _compare(answer, shown):  # the model must answer this call
            return ShadowRow(now(), route.key, "miss", [])
    return answer


def _run_blocking(call: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine that awaits only blocking code, without an event loop."""
    try:
        call.send(None)
    except StopIteration as done:
        answer: T = done.value
        return answer
    raise AssertionError("a blocking call never suspends")


def serve(
    route: Route,
    payload: BaseModel,
    *,
    state_path: Path,
    crystals: CrystalRegistry,
    live: Callable[[BaseModel], BaseModel] | None = None,
    model: ModelCallable | None = None,
    now: Callable[[], float] = time.time,
    timer: Callable[[], float] = time.perf_counter,
    auto_advance: bool = True,
    canary_rate: float = DEFAULT_CANARY_RATE,
    canary_rng: Callable[[], float] = random.random,
    min_window: int | None = None,
    min_rows: int = _MIN_ROWS_DEFAULT,
    on_stage_change: StageCallback | None = None,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> BaseModel:
    """Serve one route call as its persisted stage requires.

    The live answer comes from `live` when supplied (`model` is then unused),
    otherwise from the built-in model call.

    `state_path` is the one store location. That SQLite file holds the route state, the built
    candidates, the corpus, the shadow and the serving ledger and the call records, in separate
    tables: shadow rows are promotion evidence, serving misses and call rows are not.

    Latency runs on the monotonic `timer` from entry until the returned answer is ready.
    It includes a failed crystal attempt before a live fallback, and excludes the shadow
    comparison, the canary and the corpus and call-ledger writes that follow the answer.

    Token usage is summed over the built-in path's model calls that reported it (a retry is a
    second call), or over what `live` passed to `report_usage`. It is None when nothing was
    reported, or when the crystal answered, even if the canary called the model or `live`.

    The canary calls `live` or the model on a background thread, with a copy of the payload as it
    was when the crystal had answered, so `live` must be able to run there beside other calls. Call
    `wait_for_comparisons()` before shutdown.

    `auto_advance=False` leaves every transition but the canary's demotion to the caller.
    Advancement runs after the answer is ready, is not part of the latency, and never raises.
    Threads and processes on one machine may share `state_path`, a SQLite file: each transition is
    committed once, and a caller that comes second continues from the stored state.

    Five settings, each governing this call only and none of them stored:

    - `canary_rate` (default 0.1; above 0, at most 1): the share of crystal answers the canary
      compares.
    - `canary_rng` (default `random.random`): returns a number from 0 up to, not including, 1.
      It is meant for tests and is not a way to turn the canary off (the rate still applies).
      Reuse one `random.Random(seed).random` across calls: a new one per call repeats its
      first draw.
    - `min_window` (a whole number, at least 1): the matches promotion needs. When not given, 1 for
      a lookup built from the record on a route that does not redact, and 20 for any other candidate
      or a redacting route.
    - `min_rows` (default 20; a whole number, at least 1): the recorded rows the scout needs. On a
      route that does not redact, rows of inputs with two answers do not count.
      It also needs one input recorded twice, and the lookup it builds holds only inputs with
      three identical recorded answers, whatever `min_rows` is.
    - `error_limit` (default 0.05; 0, or from 0.005 to 0.3): the share of its answers in which a
      model-written function may differ from the live one. At 0 one difference stops it for good.
      Above 0 it is judged at four looks, at 5% after 101, 160, 286 and 429 comparisons, and comes
      on at the first with at most 0, 1, 3 and 6 differences; `min_window` has no effect on it. It
      is switched off when more than that share of its last 20 comparisons differ, and then starts
      again at zero. An answer that raises or does not fit the schema blocks it at every limit.
      Tables of recorded answers and candidates registered by hand are not affected.

    With `route.redact`, only what that function makes of the input is stored or given to a
    crystal, and records go under `route.key`, which then ends in `:redacted`. If it fails on the
    input, only the call row is stored. If it changes a live answer, the route stays with the model
    from then on and its recording ends, after one redacted row that marks this.

    `min_window` and `min_rows` have no effect with `auto_advance=False`. A bad value raises
    ValueError before anything is answered or written.

    Each stage change this call commits is logged once, at WARNING for a canary disagreement and
    at INFO otherwise, and passed once, as a
    `StageChange`, to `on_stage_change`. The callback runs inline, after the commit and outside
    the library's locks, so it should return quickly: there is no timeout and no retry. An
    Exception it raises is logged and does not reach the caller. Concurrent calls may run it
    at the same time. For a canary demotion it runs on the canary's background thread.
    """
    stopped: list[StopIteration] = []

    async def blocking(request: BaseModel) -> BaseModel:
        assert live is not None
        try:
            return live(request)
        except StopIteration as exc:  # leaves a coroutine only as the cause of a RuntimeError
            stopped.append(exc)
            raise

    call = _serve(
        route,
        payload,
        state_path=state_path,
        crystals=crystals,
        live=None if live is None else blocking,
        run=_run_blocking,
        model=model,
        now=now,
        timer=timer,
        auto_advance=auto_advance,
        canary_rate=canary_rate,
        canary_rng=canary_rng,
        min_window=min_window,
        min_rows=min_rows,
        on_stage_change=on_stage_change,
        error_limit=error_limit,
    )
    try:
        return _run_blocking(call)
    except RuntimeError as exc:
        if stopped and exc.__cause__ is stopped[0]:
            raise stopped[0]
        raise


async def _serve(
    route: Route,
    payload: BaseModel,
    *,
    state_path: Path,
    crystals: CrystalRegistry,
    live: Callable[[BaseModel], Awaitable[BaseModel]] | None,
    run: Callable[[Coroutine[Any, Any, None]], None],
    model: ModelCallable | None = None,
    now: Callable[[], float] = time.time,
    timer: Callable[[], float] = time.perf_counter,
    auto_advance: bool,
    canary_rate: float,
    canary_rng: Callable[[], float],
    min_window: int | None,
    min_rows: int,
    on_stage_change: StageCallback | None,
    error_limit: float,
) -> BaseModel:
    """The one body behind `serve()` and behind an async function decorated with `@crystallize`.

    It awaits only `live`, and holds no lock or transaction while it does. `run` runs the canary's
    coroutine to its end on a background thread. There `live` gets a copy of `payload`, and
    everywhere else `payload` itself.
    """
    _check_settings(canary_rate, canary_rng, min_window, min_rows, on_stage_change, error_limit)
    corpus = CorpusRecorder(state_path, clock=lambda: utc_text(now()))
    started = answered = timer()
    reported: list[TokenUsage] = []

    async def live_answer(request: BaseModel) -> BaseModel:
        nonlocal answered
        if live is None:
            answer = serve_route(route, request, model=model, on_usage=reported.append)
        else:
            with collect_usage(reported):
                answer = await live(request)
        if not isinstance(answer, route.output_schema):
            raise TypeError(
                f"live function for {route.key!r} returned "
                f"{type(answer).__name__}, not {route.output_schema.__name__}"
            )
        answered = timer()
        return answer

    def record(source: Literal["model", "crystal"]) -> None:
        usage = (
            TokenUsage(
                input_tokens=sum(u.input_tokens for u in reported),
                output_tokens=sum(u.output_tokens for u in reported),
            )
            if reported
            else None
        )
        kind: Literal["table", "model_written"] | None = None
        if source == "crystal" and answering is not None and _is_built(answering):
            kind = "table" if is_lookup(answering) else "model_written"
        row = CallRow(
            ts=now(),
            route_key=route.key,
            source=source,
            latency_s=answered - started,
            usage=usage,
            crystal_kind=kind,
        )
        try:
            append_call(state_path, row)
        except (OSError, sqlite3.Error):  # a lost measurement must not cost the caller the answer
            _log.exception("call row for %r was not written", route.key)

    seen = _redacted(route, payload, route.input_schema)  # all that is stored or given to a crystal
    if seen is None:
        answer = await live_answer(payload)
        record("model")
        return answer
    keep = True  # may the live answer be recorded and compared?

    def usable(answer: BaseModel) -> bool:
        """May `answer` be stored as it is? If redaction changes it, that is stored for good, and
        the route is demoted if it is SERVING."""
        if route.redact is None:
            return True
        shown = _redacted(route, answer, route.output_schema)
        if shown is None:
            return False
        try:
            if not _compare(answer, shown):
                return True
            _demote_promoted(
                state_path,
                route.key,
                promoted,
                utc_text(now()),
                on_stage_change,
                (corpus.clock(), seen.model_dump_json(), shown.model_dump_json()),
                evidence="redaction changed an answer",
                cause=StageCause.REDACTION,
                validated=False,
            )
        except Exception as exc:  # must not cost the caller the answer
            _log.error(
                "a redacted answer of route %r was not recorded (%s)", route.key, type(exc).__name__
            )
        return False

    async def checked_answer() -> BaseModel:
        nonlocal keep
        answer = await live_answer(payload)
        keep = usable(answer)
        return answer

    canary_answers: list[BaseModel] = []

    async def canary_live() -> BaseModel | None:
        try:
            canary_answers.append(await checked_answer())
            return canary_answers[-1] if keep else None
        except Exception as exc:  # a failed live call is not a diff and must not cost the answer
            _log.error(
                "canary for %r skipped: the live call failed (%s)",
                route.key,
                type(exc).__name__,
                exc_info=route.redact is None,  # the text may quote the input
            )
            return None

    def demote_contradicted(key: str) -> None:
        if answerer is not None and by_looks(answerer, error_limit):
            store = StateStore(state_path, on_stage_change, only=key)
            switch_off_rule(store, key, answerer, error_limit, ts=utc_text(now()))
            return
        if answerer != promoted:
            return  # the accepted function: its diff row silences it, and the table keeps serving
        contradiction = None
        if answering is not None and is_lookup(answering):
            if unproven and crystal is not None:
                # Checked before the row below exists: a waiting replacement is judged by its own
                # shadow rows, not by the contradiction of the candidate it replaces.
                may_shadow(route, crystal, crystals, state_path=state_path, error_limit=error_limit)
            said = _recorded_json(canary_answers[-1])
            if asked is not None and said is not None:
                contradiction = (corpus.clock(), asked, said)
        _demote_promoted(state_path, key, promoted, utc_text(now()), on_stage_change, contradiction)

    async def compare_with_live(given: BaseModel) -> None:
        compared = await canary_live()
        if compared is not None:
            row = canary_compare(
                route.key,
                compared,
                given,
                rng=lambda: 0.0,  # sampled already
                now=now,
                identity=answerer,
                input_json=asked,
                ledger_path=state_path,
                demote_route=demote_contradicted,
            )
            if row is not None and row.outcome == "canary_match":
                append_row_or_log(state_path, row, "serving")

    def log_lost_comparison(exc: BaseException) -> None:
        _log.error(
            "canary comparison for %r failed (%s)",
            route.key,
            type(exc).__name__,
            exc_info=exc if route.redact is None else None,  # the text may quote the input
        )

    def compare(given: BaseModel) -> None:
        """The canary, in the background: no caller is left to raise to."""
        try:
            run(compare_with_live(given))
        except BaseException as exc:
            log_lost_comparison(exc)

    def record_for_lookup(answer: BaseModel) -> None:
        """A shadowed lookup learns the inputs it declines. No window of a contradicted one can
        count, so all its calls are recorded."""
        try:
            given = seen.model_dump_json()
            if lookup_declines(crystal, given) or is_contradicted_lookup(
                route, crystal, crystals, state_path=state_path
            ):
                corpus.append(route.key, given, answer.model_dump_json(), True)
        except Exception as exc:  # must not cost the caller the answer
            # Only the type: the text of a validation error quotes the recorded data.
            _log.error(
                "a live answer of route %r was not recorded (%s)", route.key, type(exc).__name__
            )

    def advance_on_evidence() -> None:
        if auto_advance and keep:
            advance_route(
                route,
                state_path=state_path,
                crystals=crystals,
                now=now,
                min_window=min_window,
                min_rows=min_rows,
                on_stage_change=on_stage_change,
                input_json=_recorded_json(seen),
                error_limit=error_limit,
            )

    found: tuple[Stage, str | None] | None
    stays = False  # with the model, because redaction changed one of the route's answers
    try:
        found = _persisted(state_path, route.key)
        if route.redact is not None:
            stays = StateStore(state_path).has_unvalidated(route.key)
    except (OSError, sqlite3.Error, ValueError):  # ValueError: a stage this version does not know
        _log.exception("the state of route %r could not be read: the model answers", route.key)
        found = None
    if found is None or stays:  # with an unknown stage, too, only the live answer is safe
        answer = await live_answer(payload)
        record("model")
        return answer
    stage, promoted = found
    answerer = promoted  # on a SERVING route, the identity of the crystal asked last
    if crystals.get(route.key) is None and (
        stage in _HAS_CANDIDATE or not crystals.reopened(route.key)
    ):
        _open_candidates(route, state_path, crystals, auto_advance)
    written = crystals.waiting(route.key)
    if stage is Stage.SERVING and written is not None and written.identity == promoted:
        crystals.adopt(written)  # promoted by another process, or by hand
    crystal = crystals.get(route.key)  # read once: the candidate checked is the one that runs
    identity = None if crystal is None else crystal.identity
    if crystal is not None and identity is None:
        _warn_no_identity(state_path, crystal)
    unproven = (
        stage is Stage.SERVING
        and crystal is not None
        and (promoted is None or identity != promoted)
    )
    answering = None if unproven else crystal  # who may answer on a SERVING route
    if unproven and auto_advance and crystal is not None and promoted is not None:
        answering = _load_promoted(route, promoted, state_path, crystals)
        if answering is not None and is_older_build(crystal, answering):
            crystals.supersede(crystal, answering)
            unproven = False

    waiting = crystals.waiting(route.key)
    _count_comparisons(
        state_path,
        route.key,
        {promoted, identity, None if waiting is None else waiting.identity},
        error_limit,
    )

    async def model_answer() -> BaseModel:
        """The live answer, compared with the waiting function. The current candidate's row comes
        after this one, so `shadow_window` stays that candidate's."""
        answer = await checked_answer()
        function = crystals.waiting(route.key)
        if keep and function is not None and function.identity not in (promoted, answerer):
            serve_with_shadow(
                route,
                seen,
                CrystalRegistry({route.key: function}),
                state_path,
                live_fn=lambda _: answer,
                now=now,
            )
        return answer

    async def shadowed_answer() -> BaseModel:
        admitted = crystal is None or may_shadow(
            route, crystal, crystals, state_path=state_path, error_limit=error_limit
        )
        answer = await model_answer()
        if keep:
            serve_with_shadow(
                replace(route, redact=None),  # both sides are redacted already
                seen,
                crystals if admitted else CrystalRegistry(),
                state_path,
                live_fn=lambda _: answer,
                now=now,
            )
        return answer

    if stage is Stage.SHADOWING or (unproven and answering is None):
        answer = await shadowed_answer()
        if keep:
            record_for_lookup(answer)
        record("model")
        advance_on_evidence()
        _warn_two_answers(state_path, route.key)
        return answer
    if stage is Stage.RETIRED:
        answer = await live_answer(payload)
        record("model")
        return answer
    if stage is Stage.SERVING:
        asked = _recorded_json(seen)  # before the crystal runs, so it cannot change the record
        result = _try_crystal(route, seen, answering, now)
        if isinstance(result, ShadowRow) and answering is not None and is_lookup(answering):
            function = _load_accepted(route, state_path, crystals, error_limit)
            if function is not None:
                append_row_or_log(state_path, result, "serving")  # the table's
                answering, answerer = function, function.identity
                result = _try_crystal(route, seen, function, now)
        if not isinstance(result, ShadowRow):
            answered = timer()
            draw = canary_rng()
            record("crystal")  # before the comparison starts, which shares this call's variables
            _warn_two_answers(state_path, route.key)
            if draw < canary_rate:
                try:
                    # Copies: the caller may change its input and the answer once it has them.
                    payload = payload.model_copy(deep=True)
                    run_in_background(partial(compare, result.model_copy(deep=True)))
                except Exception as exc:  # must not cost the caller the answer
                    log_lost_comparison(exc)
            return result
        append_row_or_log(state_path, result, "serving")
    answer = await (shadowed_answer() if unproven else model_answer())
    if keep:
        given, said = seen.model_dump_json(), answer.model_dump_json()
        try:
            corpus.append(route.key, given, said, True)
        except (OSError, sqlite3.Error):  # a lost example must not cost the caller the answer
            _log.exception("corpus row for %r was not written", route.key)
    record("model")
    advance_on_evidence()
    _warn_two_answers(state_path, route.key)  # last: a demotion above may change what counts
    return answer
