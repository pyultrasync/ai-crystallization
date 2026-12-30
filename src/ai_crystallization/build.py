"""BUILD stage: an exact-match candidate made from a route's recorded corpus.

The candidate answers an input only when that input was recorded at least three times and every
validated recording of it has the same output. Every other input raises CrystalMiss. No model is
called.
"""

from __future__ import annotations

import functools
import logging
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, ValidationError
from pydantic.errors import PydanticUserError

from .announcements import StageCallback, StageCause
from .corpus import CorpusRow, read_corpus
from .crystal import INITIAL_VERSION, Crystal, CrystalMiss, CrystalRegistry
from .lifecycle import (
    _LOOKUP_CODE,
    Stage,
    TransitionLost,
    TransitionRefused,
    _counts,
    _persist_move,
    candidate_window,
)
from .pure_source import SourceRefused, check_source, route_contract, source_output
from .replay import ReplayResult, _reload, replay_corpus
from .routes import Route
from .scout import CorpusTotals, score_route
from .state import DEFAULT_ERROR_LIMIT, RECENT_INPUTS, RecordedAnswer, StateStore, StoredCandidate

__all__ = [
    "BuildResult",
    "ShadowEntryRefused",
    "build_candidate",
    "enter_shadow",
    "evidence_filter",
    "may_shadow",
    "open_candidates",
]

_log = logging.getLogger(__name__)

_BEFORE_BUILT = frozenset({Stage.RECORDED, Stage.SCOUTED})
_NOT_BUILDABLE = frozenset({Stage.RECORDED, Stage.RETIRED})
_HAS_CANDIDATE = frozenset({Stage.BUILT, Stage.SHADOWING, Stage.SERVING})
_SHADOWS_A_NEW_ONE = frozenset({Stage.SHADOWING, Stage.SERVING})
_IDENTICAL_ANSWERS = 3  # how often an input's one output must be recorded to enter a lookup


class ShadowEntryRefused(TransitionRefused):
    """A built candidate does not reproduce the recorded corpus. `result` says where."""

    def __init__(self, result: ReplayResult) -> None:
        super().__init__(
            f"cannot shadow the built candidate of {result.route_key!r}: {result.describe()}"
        )
        self.result = result


@dataclass(frozen=True)
class BuildResult:
    route_key: str
    outcome: Literal["built", "no_consistent_input"]
    crystal: Crystal | None  # the registered copy; None when nothing was registered
    answered_inputs: int  # distinct recorded inputs the candidate answers
    conflicting_inputs: int  # distinct inputs recorded with more than one output
    # consistent, but recorded fewer than three times, or the output does not reload as recorded
    unusable_inputs: int


def _recorded_output(table: tuple[tuple[str, str], ...], input_json: str) -> str:
    """The recorded output of `input_json` in `table`, which is sorted by input."""
    at = bisect_left(table, input_json, key=itemgetter(0))
    if at == len(table) or table[at][0] != input_json:
        raise CrystalMiss("input was not recorded with one consistent output")
    return table[at][1]


def _reloads(output_json: str, schema: type[BaseModel]) -> bool:
    try:
        return schema.model_validate_json(output_json).model_dump_json() == output_json
    except ValidationError:
        return False


def _exact_match(
    route: Route, table: tuple[tuple[str, str], ...], version: int = INITIAL_VERSION
) -> Crystal:
    lookup = functools.partial(_recorded_output, table)

    def answer(payload: BaseModel) -> BaseModel:
        if not isinstance(payload, route.input_schema):
            raise CrystalMiss(f"not a {route.input_schema.__name__}")
        return route.output_schema.model_validate_json(lookup(payload.model_dump_json()))

    # `answer` captures the schemas, which have no stable identity; `lookup` has one.
    return Crystal(route_key=route.key, impl=answer, version=version, adapts=lookup)


def _from_source(
    route: Route,
    source: str,
    version: int = INITIAL_VERSION,
    shown: tuple[str, ...] | None = None,
) -> Crystal:
    """The candidate that answers with model-written `source`. SourceRefused if it may not run."""
    check_source(source)
    output = functools.partial(source_output, source, route_contract(route))

    def answer(payload: BaseModel) -> BaseModel:
        if not isinstance(payload, route.input_schema):
            raise CrystalMiss(f"not a {route.input_schema.__name__}")
        return route.output_schema.model_validate_json(output(payload.model_dump_json()))

    return Crystal(route_key=route.key, impl=answer, version=version, adapts=output, shown=shown)


def _is_built(crystal: Crystal) -> bool:
    return isinstance(crystal.adapts, functools.partial) and crystal.adapts.func in (
        _recorded_output,
        source_output,
    )


def is_lookup(crystal: Crystal) -> bool:
    """Is `crystal` a table of recorded answers, as `build_candidate` makes?"""
    return isinstance(crystal.adapts, functools.partial) and crystal.adapts.func is _recorded_output


def waits_beside(route: Route, stage: Stage, current: Crystal | None) -> bool:
    """Does a new model-written function wait beside `current`, and not replace it? Yes beside a
    table, and before the first one is built. A route that redacts has one place for both."""
    if route.redact is not None:
        return False
    return stage in _BEFORE_BUILT if current is None else is_lookup(current)


def lookup_declines(crystal: Crystal | None, input_json: str) -> bool:
    """Is `crystal` a lookup built here that has no answer for the recorded input `input_json`?"""
    if crystal is None or crystal.adapts is None or not is_lookup(crystal):
        return False
    try:
        crystal.adapts(input_json)
    except CrystalMiss:
        return True
    return False


def _stage(store: StateStore, route_key: str) -> Stage:
    state = store.get_route(route_key)
    return Stage.RECORDED if state is None else Stage(state.stage)


def evidence_filter(route: Route, store: StateStore) -> Callable[[CorpusRow], bool] | None:
    """Which corpus rows count as evidence for `route`. None means all of them. After a demotion
    for an unloadable candidate, only rows that both current schemas reload as recorded count:
    rows of an older schema would conflict with new recordings of the same input."""
    if not store.has_moved(route.key, Stage.SERVING.value, Stage.RECORDED.value):
        return None
    return lambda row: (
        _reload(row.input_json, route.input_schema) is not None
        and _reload(row.output_json, route.output_schema) is not None
    )


def _evidence(route: Route, store: StateStore) -> list[CorpusRow]:
    """The whole record, for the explicit commands."""
    rows = read_corpus(route.key, store.path)
    fits = evidence_filter(route, store)
    return rows if fits is None else [row for row in rows if fits(row)]


def _rows_of(route: Route, answers: Iterable[RecordedAnswer]) -> list[CorpusRow]:
    """For each answer, one row for `other_json`, and one per recording of `output_json` up to
    _IDENTICAL_ANSWERS."""
    return [
        CorpusRow(
            ts="",
            route_key=route.key,
            input_json=answer.input_json,
            output_json=output,
            validated=answer.validated,
        )
        for answer in answers
        for output in (
            answer.other_json,
            *[answer.output_json] * min(answer.times, _IDENTICAL_ANSWERS),
        )
        if output is not None
    ]


def _recent_evidence(route: Route, store: StateStore) -> list[CorpusRow]:
    """What a call reads in place of `_evidence`: the inputs recorded last, and those whose output
    changed last."""
    answers = store.recent_conflicts(route.key) + store.recent_answers(route.key)
    # An input can be in both lists, and its recordings must count once.
    rows = _rows_of(route, {answer.input_json: answer for answer in answers}.values())
    fits = evidence_filter(route, store)
    return rows if fits is None else [row for row in rows if fits(row)]


def _recorded_outputs(route: Route, rows: Iterable[CorpusRow]) -> dict[str, Counter[str]]:
    """How often each output was recorded, for each validated input of the route."""
    outputs: dict[str, Counter[str]] = {}
    for row in rows:
        if row.validated and row.route_key == route.key:
            outputs.setdefault(row.input_json, Counter())[row.output_json] += 1
    return outputs


def corpus_totals(
    route: Route, store: StateStore, *, min_rows: int, one_answer: bool = False
) -> CorpusTotals:
    """What the scout judges in a call: the whole record, from its stored totals. With `one_answer`,
    without the inputs recorded with more than one output.

    When `evidence_filter` gives a filter, the stored totals do not apply. The inputs recorded last
    are then counted, those with exactly one output that fits: the route served before, and a
    recorded contradiction must not end its recovery."""
    fits = evidence_filter(route, store)
    if fits is None:
        total, repeated, conflicting, conflicting_rows = store.corpus_totals(route.key)
        if one_answer:
            return CorpusTotals(total - conflicting_rows, repeated - conflicting, 0)
        return CorpusTotals(total, repeated, conflicting)
    counts = []
    for answer in store.recent_answers(route.key, max(RECENT_INPUTS, min_rows)):
        rows = _rows_of(route, [answer])
        fitting = {row.output_json for row in rows if row.validated and fits(row)}
        if len(fitting) == 1:
            counts.append(answer.times if answer.output_json in fitting else 1)
    return CorpusTotals(sum(counts), sum(times > 1 for times in counts), 0)


def two_answer_counts(route_key: str, store: StateStore) -> tuple[int, int] | None:
    """The route's inputs recorded with more than one output, and those recorded more than once,
    from the stored totals. None when no input has two outputs.

    Also None after a demotion for an unloadable candidate: the record may then hold outputs of an
    older schema, which `evidence_filter` leaves out, so those inputs may be answered by code."""
    _, repeated, conflicting, _ = store.corpus_totals(route_key)
    if not conflicting or store.has_moved(route_key, Stage.SERVING.value, Stage.RECORDED.value):
        return None
    return conflicting, repeated


def _reproduces(result: ReplayResult, store: StateStore) -> bool:
    """Does the candidate pass, judged by `_recent_evidence`? If it declined all of that and the
    record may hold more inputs than were read, it is not refused: it may answer older ones."""
    return result.passed or (
        result.reason == "nothing_answered"
        and len(store.recent_answers(result.route_key)) == RECENT_INPUTS
    )


def _lookup_table(route: Route, outputs: dict[str, Counter[str]]) -> tuple[tuple[str, str], ...]:
    """The sorted (input, output) pairs of the inputs with one output, recorded at least three
    times, that reloads as recorded."""
    return tuple(
        sorted(
            (key, output)
            for key, seen in outputs.items()
            if len(seen) == 1
            for output, times in seen.items()
            if times >= _IDENTICAL_ANSWERS and _reloads(output, route.output_schema)
        )
    )


def _restored(route: Route, row: StoredCandidate) -> Crystal | None:
    """The stored candidate, or None when it is no longer the one that was built."""
    try:
        crystal = (
            _exact_match(route, row.table, row.version)
            if row.source is None
            else _from_source(route, row.source, row.version, row.shown)
        )
    except (SourceRefused, PydanticUserError):
        crystal = None
    if (
        crystal is not None
        and crystal.identity == row.identity
        and all(_reloads(output, route.output_schema) for _, output in row.table)
    ):
        return crystal
    _log.warning(
        "stored candidate %d of route %r is not used: it is damaged or not "
        "allowed, or a schema or the Python version changed",
        row.version,
        route.key,
    )
    return None


def _places(
    route: Route, stage: Stage, promoted: str | None, rows: list[StoredCandidate]
) -> tuple[list[StoredCandidate], StoredCandidate | None]:
    """The stored rows the current candidate is taken from, and the model-written function that
    waits beside it. No function waits if it is promoted, or alone took the route to SHADOWING."""
    written = [row for row in rows if row.source is not None]
    tables = [row for row in rows if row.source is None]
    if (
        not written
        or route.redact is not None
        or promoted in {row.identity for row in written}
        or not (
            tables
            or stage in _BEFORE_BUILT
            or (promoted or "").partition("@")[0] == _LOOKUP_CODE  # a table that cannot be read
        )
    ):
        return rows, None
    return tables, written[-1]


def load_promoted(
    route: Route,
    promoted: str,
    store: StateStore,
    crystals: CrystalRegistry,
    beside: bool = False,
) -> Crystal | None:
    """The stored candidate with the identity `promoted`, or None when no stored copy can run, as
    for a candidate registered by hand: its code is not stored. With `beside` that is the identity
    of the function accepted beside the promoted table."""

    def load() -> Crystal | None:
        store.load()  # the store then also reads the named candidate, however old it is
        rows = [row for row in store.read_candidates(route.key) if row.identity == promoted]
        return _restored(route, rows[-1]) if rows else None

    return crystals.promoted(route.key, promoted, load, beside)


def is_older_build(crystal: Crystal, promoted: Crystal) -> bool:
    """Was `crystal` built before `promoted`? Then it is what `promoted` replaced, in another
    process, and not a replacement. The version of a hand-registered candidate says nothing."""
    return _is_built(crystal) and _is_built(promoted) and crystal.version < promoted.version


def open_candidates(
    route: Route, store: StateStore, crystals: CrystalRegistry, *, replacement: bool = False
) -> None:
    """Continue the route in `crystals` from what the loaded `store` holds.

    `serve` and `build_candidate` call this. The restored candidate is the promoted one on a
    SERVING route, else the newest. It never replaces a registered one, and the store is only
    read. Later versions are above every stored version and above the number of candidates the
    state names, as older state files and evidence rows name candidates without a version.

    With `replacement`, a SERVING route whose promoted candidate loads continues with the newest
    stored candidate instead, if that is another one; `load_promoted` then gives the promoted one.

    A model-written function that waits beside a table, or for the first one, is restored to its own
    place (see `CrystalRegistry.waiting`) and not as the current candidate.

    A promoted built candidate that does not load is noted in `crystals`, and `advance_route`
    then demotes the route.
    """
    stage = _stage(store, route.key)
    state = store.get_route(route.key)
    promoted = None if state is None else state.promoted_candidate
    named = set() if state is None else {promoted, *store.spent_candidates(route.key)} - {None, ""}
    # Read before the rows: a candidate stored in between is then loaded by a later call.
    newest = store.newest_version(route.key)
    rows, apart = _places(route, stage, promoted, store.read_candidates(route.key))
    function = crystals.waiting(route.key)
    present = crystals.get(route.key)
    if function is not None and (function.identity == promoted or not (present or apart)):
        crystals.adopt(function)
        present = function
    elif function is None and apart and (present is None or is_lookup(present)):
        function = _restored(route, apart)
    restored = None
    if rows and present is None:
        restored = _restored(
            route,
            max(
                rows,
                key=lambda row: (stage is Stage.SERVING and row.identity == promoted, row.version),
            ),
        )
    lost = (
        stage is Stage.SERVING
        and promoted is not None
        and promoted.split(".", 1)[0] == __package__  # built here, not registered by hand
        and (restored is None or restored.identity != promoted)
    )
    if present is None:
        crystals.note_unloadable(route.key, (promoted, newest) if promoted and lost else None)
    waiting = None  # a newer build than the promoted one
    if (
        replacement
        and stage is Stage.SERVING
        and restored is not None
        and restored.identity == promoted != rows[-1].identity
    ):
        waiting = _restored(route, rows[-1])
    current = crystals.reopen(
        route.key, max(len(named), newest), waiting or restored, function if apart else None
    )
    if stage in _HAS_CANDIDATE and current is None:
        _log.warning(
            "route %r is %s but has no crystal: the model answers until a candidate is built",
            route.key,
            stage.value,
        )
    elif (
        stage is Stage.SERVING
        and current is not None
        and current.identity != promoted
        and (promoted is None or load_promoted(route, promoted, store, crystals) is None)
    ):
        _log.warning(
            "route %r is serving but its promoted crystal is not loaded: the model answers",
            route.key,
        )


def may_shadow(
    route: Route,
    crystal: Crystal,
    crystals: CrystalRegistry,
    *,
    state_path: Path,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> bool:
    """`serve` asks this before it shadows `crystal`. False for a built candidate that fails
    `replay_corpus` on the inputs recorded last, or whose corpus cannot be read. It is checked once
    per registry, and a refusal is logged without the recorded data. Other candidates are not
    checked."""

    def check() -> bool:
        try:
            store = StateStore(state_path, only=route.key)
            result = replay_corpus(route, crystal, _recent_evidence(route, store), error_limit)
            passed = _reproduces(result, store)
        except Exception as exc:  # must not cost the caller the live answer
            # Only the type: the text of a validation error quotes the recorded data.
            _log.error(
                "built candidate %d of route %r is not shadowed: the check failed (%s)",
                crystal.version,
                route.key,
                type(exc).__name__,
            )
            return False
        if not passed:
            _log.warning(
                "built candidate %d of route %r is not shadowed: %s",
                crystal.version,
                route.key,
                result.counts,
            )
        return passed

    return not _is_built(crystal) or crystals.admits(crystal, check)


def is_contradicted_lookup(
    route: Route,
    crystal: Crystal | None,
    crystals: CrystalRegistry,
    *,
    state_path: Path,
) -> bool:
    """Is `crystal` a lookup that a live answer contradicted? Then the shadow ledger has a diff row
    for it, or it was refused by `may_shadow`. It can never be promoted."""
    return (
        crystal is not None
        and is_lookup(crystal)
        and (
            candidate_window(state_path, route.key, crystal.identity).contradicted
            or not may_shadow(route, crystal, crystals, state_path=state_path)
        )
    )


def enter_shadow(
    route: Route,
    *,
    state_path: Path,
    crystals: CrystalRegistry,
    ts: str = "",
    evidence: str | None = None,
    unscouted: bool = False,
    recent: bool = False,
    on_stage_change: StageCallback | None = None,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> Stage:
    """Move a BUILT route to SHADOWING with its current candidate, and persist it.

    A built candidate must first pass `replay_corpus` on the corpus as it is now. If it fails,
    ShadowEntryRefused is raised, the route stays BUILT and the model keeps answering. Building
    again takes later recordings into account. A candidate registered by hand is not checked.
    Pass the same `state_path` and `crystals` as `serve()`. `unscouted=True` also lets a
    RECORDED or SCOUTED route that has a candidate enter. `on_stage_change` is as in `serve()`.

    `recent=True`, which `serve` passes, checks the inputs recorded last in place of the whole
    corpus. A candidate that declines all of those is then not refused if there may be more.

    `error_limit` is as in `serve()`; `replay_corpus` applies it to a model-written function.

    Without a current candidate, the waiting model-written function enters and becomes current.
    """
    store = StateStore(state_path, on_stage_change, only=route.key)
    store.load()
    stage = _stage(store, route.key)
    if stage is not Stage.BUILT and not (unscouted and stage in _BEFORE_BUILT):
        raise TransitionRefused(f"cannot shadow {route.key!r}: route is {stage.value}, not built")
    open_candidates(route, store, crystals)
    crystal = crystals.get(route.key) or crystals.waiting(route.key)
    if crystal is None:
        raise TransitionRefused(f"cannot shadow {route.key!r}: it has no candidate")
    if _is_built(crystal):
        rows = _recent_evidence(route, store) if recent else _evidence(route, store)
        result = replay_corpus(route, crystal, rows, error_limit)
        if not (_reproduces(result, store) if recent else result.passed):
            raise ShadowEntryRefused(result)
        evidence = evidence or f"offline check {result.counts}"
    moved = _persist_move(
        store, route.key, stage, Stage.SHADOWING, ts, evidence, StageCause.ADVANCEMENT
    )
    crystals.adopt(crystal)
    return moved


def _stored_identity(crystal: Crystal) -> str:
    identity = crystal.identity
    if identity is None:
        raise ValueError(f"candidate of {crystal.route_key!r} has no stable identity")
    return identity


def _store_candidate(
    store: StateStore,
    stage: Stage,
    row: StoredCandidate,
    *,
    move_ts: str | None = None,
    evidence: str | None = None,
) -> None:
    """Store `row`, and with `move_ts` also move the route from `stage` to BUILT, in one
    transaction. TransitionLost if the route left `stage` or has a candidate this new."""
    with store.transaction():
        if (
            not store.still_in(row.route_key, stage.value)
            or store.newest_version(row.route_key) >= row.version
        ):
            raise TransitionLost(row.route_key, stage)
        store.append_candidate(row)
        if move_ts is not None:
            _persist_move(
                store,
                row.route_key,
                stage,
                Stage.BUILT,
                move_ts,
                evidence,
                StageCause.ADVANCEMENT,
            )


def _register_lookup(
    route: Route,
    store: StateStore,
    stage: Stage,
    crystals: CrystalRegistry,
    table: tuple[tuple[str, str], ...],
    rows: list[CorpusRow],
    move_ts: str | None = None,
) -> Crystal:
    """Store the lookup of `table` and register it as the next version. ShadowEntryRefused if it
    would be shadowed at once and does not reproduce `rows`."""
    candidate = _exact_match(route, table)
    if stage in _SHADOWS_A_NEW_ONE:
        result = replay_corpus(route, candidate, rows)
        if not result.passed:
            raise ShadowEntryRefused(result)
    return crystals.register(
        candidate,
        store=lambda built: _store_candidate(
            store,
            stage,
            StoredCandidate(
                route_key=route.key,
                version=built.version,
                identity=_stored_identity(built),
                table=table,
            ),
            move_ts=move_ts,
            evidence=f"lookup candidate version {built.version} answers "
            f"{len(table)} recorded inputs",
        ),
    )


def is_outgrown_lookup(route: Route, crystal: Crystal, store: StateStore, input_json: str) -> bool:
    """Could a rebuilt lookup answer `input_json`, which the lookup `crystal` declines? Then it is
    recorded at least three times, always with one output that reloads as recorded. Outputs that
    `evidence_filter` leaves out do not count.

    On a route that redacts, False while a newer model-written candidate is stored: both share one
    place there, so a new lookup would get a higher version and displace that candidate, which waits
    for its own window."""
    written = route.redact is None and _is_built(crystal) and not is_lookup(crystal)
    if not (written or lookup_declines(crystal, input_json)):
        return False
    answer = store.recorded_answer(route.key, input_json)
    if (
        answer is None
        or answer.times < _IDENTICAL_ANSWERS
        or not _reloads(answer.output_json, route.output_schema)
        or (
            answer.other_json is not None
            and (
                evidence_filter(route, store) is None
                or _reload(answer.other_json, route.output_schema) is not None
            )
        )
    ):
        return False
    return not (
        route.redact is not None
        and store.newest_version(route.key) > crystal.version
        and any(
            row.version > crystal.version and row.source is not None
            for row in store.read_candidates(route.key)
        )
    )


def rebuild_lookup(
    route: Route,
    replaced: Crystal,
    store: StateStore,
    crystals: CrystalRegistry,
    *,
    min_rows: int,
) -> None:
    """Replace the current lookup `replaced` by one that also answers the inputs recorded last,
    without the inputs recorded with more than one output, in the route's current stage. No model is
    called. The other answers of `replaced` are carried over, not read again from the record.

    A newer lookup that another process stored is used first. Otherwise the scout judges the rows
    of all inputs with one output, and nothing is built until it accepts them. Answers equal to
    those of a blocked lookup are not built. The new lookup needs its own full window."""
    newer = [
        row
        for row in store.read_candidates(route.key)
        if row.version > replaced.version and row.source is None
    ]
    if newer and candidate_window(store.path, route.key, newer[-1].identity).clean:
        restored = _restored(route, newer[-1])
        if restored is not None:
            crystals.supersede(replaced, restored)
            return
    totals = corpus_totals(route, store, min_rows=min_rows, one_answer=True)
    if not score_route(totals, route.key, min_rows=min_rows).accepted:
        return
    rows = _recent_evidence(route, store)
    outputs = _recorded_outputs(route, rows)
    learned = (
        replaced.adapts.args[0]
        if isinstance(replaced.adapts, functools.partial) and is_lookup(replaced)
        else ()
    )
    kept = [pair for pair in learned if pair[0] not in outputs]
    table = tuple(sorted([*kept, *_lookup_table(route, outputs)]))
    identity = _stored_identity(_exact_match(route, table))
    earlier = candidate_window(store.path, route.key, identity)
    if not table or identity == replaced.identity or not earlier.clean:
        return
    if earlier.total:  # rows of an older lookup with the same answers are not fresh evidence
        with store.transaction():
            store.set_spent_evidence(route.key, identity, _counts(earlier))
    open_candidates(route, store, crystals)  # the new version is above every stored one
    _register_lookup(route, store, _stage(store, route.key), crystals, table, rows)


def build_candidate(
    route: Route,
    *,
    state_path: Path,
    crystals: CrystalRegistry,
    move_ts: str | None = None,
    recent: bool = False,
    on_stage_change: StageCallback | None = None,
) -> BuildResult:
    """Build the route's exact-match candidate and register it as the next version.

    Pass the same `state_path` and `crystals` as `serve()`. A route that was never
    scouted, or is retired, raises TransitionRefused. When no input can be answered nothing is
    registered and the outcome is "no_consistent_input".

    With `move_ts` the route also moves from SCOUTED to BUILT, at that time, in the transaction
    that stores the candidate. Without it the route's stage is only read: moving on stays
    explicit, with `advance_persisted`, and `enter_shadow` from BUILT to SHADOWING. On a SERVING
    route the new candidate is shadowed like any other replacement (see
    `CrystalRegistry.register`). On a SHADOWING or SERVING route it must therefore pass
    `replay_corpus` here; if it fails, ShadowEntryRefused is raised and nothing is stored or
    registered.

    If the route changed stage or got another candidate meanwhile, TransitionLost is raised and
    nothing is stored or registered.

    The candidate is stored in `state_path` before it is registered, and `serve` loads it after a
    restart. Building the same answers again gives a new version of the same
    `Crystal.identity`, which keeps its promotion and evidence; a corpus that adds or removes an
    answer gives a new candidate, which has neither.

    Functions adopted with `@crystallize` are not covered: their candidates return plain values,
    not `output_schema` instances.

    `recent=True`, which `serve` passes, builds from the inputs recorded last in place of the whole
    corpus; the counts of the result are then of those.

    `on_stage_change` is as in `serve()`; only a move made with `move_ts` calls it.
    """
    store = StateStore(state_path, on_stage_change, only=route.key)
    store.load()
    stage = _stage(store, route.key)
    if stage in _NOT_BUILDABLE:
        raise TransitionRefused(f"cannot build {route.key!r}: route is {stage.value}")
    if move_ts is not None and stage is not Stage.SCOUTED:
        raise TransitionLost(route.key, Stage.SCOUTED)
    open_candidates(route, store, crystals)

    rows = _recent_evidence(route, store) if recent else _evidence(route, store)
    outputs = _recorded_outputs(route, rows)
    consistent = sum(len(seen) == 1 for seen in outputs.values())
    table = _lookup_table(route, outputs)
    crystal = (
        _register_lookup(route, store, stage, crystals, table, rows, move_ts) if table else None
    )
    return BuildResult(
        route_key=route.key,
        outcome="no_consistent_input" if crystal is None else "built",
        crystal=crystal,
        answered_inputs=len(table),
        conflicting_inputs=len(outputs) - consistent,
        unusable_inputs=consistent - len(table),
    )
