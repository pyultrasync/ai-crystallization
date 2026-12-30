"""Route lifecycle — evidence-gated crystallization stages.

RECORDED -> SCOUTED -> BUILT -> SHADOWING -> SERVING -> RETIRED, with two
backward edges: SERVING -> SHADOWING (demotion on canary regression) and
SERVING -> RECORDED (the promoted candidate could not be loaded). Every
transition requires typed evidence; promotion to SERVING requires a clean
shadow window measured from ledger rows — never asserted. A route demoted by hand is held:
automatic advancement does not promote it until it was promoted by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from pathlib import Path

from .announcements import StageCause
from .routes import _REDACTED
from .state import (
    DEFAULT_ERROR_LIMIT,
    LAST_CHECKS,
    MAX_TRIES,
    HistoryRow,
    StateStore,
    error_limit_looks,
)


class Stage(str, Enum):
    RECORDED = "recorded"
    SCOUTED = "scouted"
    BUILT = "built"
    SHADOWING = "shadowing"
    SERVING = "serving"
    RETIRED = "retired"


_FORWARD = {
    Stage.RECORDED: Stage.SCOUTED,
    Stage.SCOUTED: Stage.BUILT,
    Stage.BUILT: Stage.SHADOWING,
    Stage.SHADOWING: Stage.SERVING,
    Stage.SERVING: Stage.RETIRED,
}
_BACKWARD = frozenset({Stage.SHADOWING, Stage.RECORDED})


DEFAULT_MIN_WINDOW = 20
_LOOKUP_CODE = f"{__package__}.build._recorded_output"  # names every lookup built from the record
_FUNCTION_CODE = f"{__package__}.pure_source.source_output"  # names every model-written function

# Every other outcome, an unrecognised one included, blocks promotion.
_NON_BLOCKING_OUTCOMES = frozenset({"match", "miss", "canary_match"})


class TransitionRefused(Exception):
    """A lifecycle transition lacked its required evidence."""


class TransitionLost(TransitionRefused):
    """A transition was not applied, because the route left the stage it was read in or another
    process stored its candidate first. Nothing was changed."""

    def __init__(self, route: str, stage: Stage) -> None:
        super().__init__(f"{route!r} was changed by another caller since it was {stage.value}")


@dataclass(frozen=True)
class ShadowWindow:
    total: int
    matches: int
    diffs: int  # every row whose outcome is not in _NON_BLOCKING_OUTCOMES
    misses: int
    candidate: str | None = None  # Crystal.identity all the rows belong to
    failures: int = 0  # the candidate_failure rows, which `diffs` also counts

    @property
    def clean(self) -> bool:
        return self.diffs == 0

    @property
    def match_share(self) -> float:
        return self.matches / self.total if self.total else 0.0

    @property
    def coverage(self) -> float:
        """Share of the rows in which the candidate answered: neither a miss nor a failure.
        Reported only; it never gates promotion."""
        answered = self.total - self.misses - self.failures
        return answered / self.total if self.total else 0.0

    @property
    def contradicted(self) -> bool:
        """Did a live answer differ from the candidate's? A failure is not an answer."""
        return self.diffs > self.failures


def shadow_window(ledger_path: Path, route_key: str) -> ShadowWindow:
    """The evidence of one candidate: the one on the route's newest row. Rows of other
    candidates are not counted. `candidate` is None when the newest row names none, as in rows
    written before identities were recorded. `ledger_path` is the store file, the `state_path` of
    `serve()`."""
    newest = StateStore(ledger_path).newest_compared(route_key)
    return candidate_window(ledger_path, route_key, newest)


def candidate_window(ledger_path: Path, route_key: str, candidate: str | None) -> ShadowWindow:
    """The evidence of `candidate`, whichever candidate the route's newest row names."""
    return _window(StateStore(ledger_path), route_key, candidate)


def misses_in_a_row(ledger_path: Path, route_key: str, candidate: str | None) -> int:
    """How many of the newest rows of `candidate` are misses, back to its last other outcome."""
    _, streak = StateStore(ledger_path).outcomes(route_key, candidate).get("miss", (0, 0))
    return streak


def _window(store: StateStore, route_key: str, candidate: str | None) -> ShadowWindow:
    counts = {name: total for name, (total, _) in store.outcomes(route_key, candidate).items()}
    return ShadowWindow(
        total=sum(counts.values()),
        matches=counts.get("match", 0),
        diffs=sum(n for name, n in counts.items() if name not in _NON_BLOCKING_OUTCOMES),
        misses=counts.get("miss", 0),
        candidate=candidate,
        failures=counts.get("candidate_failure", 0),
    )


def _is_code(candidate: str | None, code: str) -> bool:
    return (candidate or "").partition("@")[0] == code


def matches_needed(route_key: str, candidate: str | None, min_window: int | None) -> int:
    """`min_window` if the caller set one. Otherwise 1 for a lookup built from the record on a route
    that does not redact, and DEFAULT_MIN_WINDOW for anything else."""
    if min_window is not None:
        return min_window
    is_lookup = _is_code(candidate, _LOOKUP_CODE)
    return 1 if is_lookup and not route_key.endswith(_REDACTED) else DEFAULT_MIN_WINDOW


def by_looks(candidate: str | None, error_limit: float) -> bool:
    """Do the four looks of `error_limit` judge `candidate`? Only a model-written function's."""
    return error_limit > 0 and _is_code(candidate, _FUNCTION_CODE)


def _too_many(marks: str, error_limit: float) -> bool:
    """Do the last checks hold more differences than `error_limit` allows?"""
    return marks.count("x") > Fraction(str(error_limit)) * LAST_CHECKS


def _stop_accepted(store: StateStore, route: str, candidate: str) -> None:
    """Switch off the function accepted beside the table. Its spent evidence records that it was
    on."""
    store.set_accepted_function(route, None)
    store.set_spent_evidence(route, candidate, _counts(_window(store, route, candidate)))


def open_attempt(store: StateStore, route: str, candidate: str, error_limit: float) -> None:
    """Count the comparisons of `candidate` from now on, and store the limit it is served with. If a
    difference silenced it for good at limit 0, it is off and needs a look."""
    attempt = store.rule_attempt(route, candidate)
    if attempt is not None and attempt.error_limit == error_limit:
        return
    with store.transaction():
        state = store.get_route(route)
        if (
            attempt is None
            and state is not None
            and state.accepted_function == candidate
            and not _window(store, route, candidate).clean
        ):
            _stop_accepted(store, route, candidate)
        store.open_attempt(route, candidate, error_limit)


def look_passed(store: StateStore, route: str, candidate: str | None, error_limit: float) -> bool:
    """Did the current attempt of `candidate` pass one of its looks? Each look judges exactly the
    first comparisons it names, also when more were recorded since. A failure blocks them all.
    The looks are those for MAX_TRIES, the cap on the route's writing tries."""
    attempt = store.rule_attempt(route, candidate or "")
    return (
        attempt is not None
        and not _window(store, route, candidate).failures
        and any(
            len(attempt.marks) >= n and attempt.marks[:n].count("x") <= allowed
            for n, allowed in error_limit_looks(error_limit, MAX_TRIES)
        )
    )


def has_failed_for_good(store: StateStore, route: str, candidate: str, error_limit: float) -> bool:
    """Can the model-written function `candidate`, which never came on, no longer come on? So it is
    after a failure, at limit 0 after a difference, and above 0 once every look holds too many
    differences. One that was on is in the spent evidence, so `store` must hold all of that."""
    state = store.get_route(route)
    if state is not None and candidate in (
        state.promoted_candidate,
        state.accepted_function,
        *state.spent_evidence,
    ):
        return False
    window = _window(store, route, candidate)
    if not error_limit:
        return not window.clean
    attempt = store.rule_attempt(route, candidate)
    return window.failures > 0 or (
        attempt is not None
        and all(
            attempt.marks[:n].count("x") > allowed
            for n, allowed in error_limit_looks(error_limit, MAX_TRIES)
        )
    )


def rule_answers(store: StateStore, route: str, candidate: str, error_limit: float) -> bool:
    """May the accepted function `candidate` still answer? At limit 0 any comparison that went
    against it silences it."""
    window = _window(store, route, candidate)
    if not error_limit:
        return window.clean
    attempt = store.rule_attempt(route, candidate)
    return not window.failures and (attempt is None or not _too_many(attempt.marks, error_limit))


def advance(
    stage: Stage, *, window: ShadowWindow | None = None, min_window: int = DEFAULT_MIN_WINDOW
) -> Stage:
    """Advance one stage forward. SHADOWING -> SERVING additionally requires a
    clean window (no diffs, no failures) with at least `min_window` matches, and
    never fewer than one. Misses are honest declines: they count neither for nor
    against promotion (see `ShadowWindow.coverage`)."""
    if stage is Stage.RETIRED:
        raise TransitionRefused("RETIRED is terminal")
    if stage is Stage.SHADOWING:
        if window is None:
            raise TransitionRefused("promotion requires a shadow window")
        if not window.clean:
            raise TransitionRefused(f"window has {window.diffs} diff rows")
        needed = max(min_window, 1)
        if window.matches < needed:
            raise TransitionRefused(f"window {window.matches} < min {needed} matches")
    return _FORWARD[stage]


def demote(stage: Stage, *, to: Stage = Stage.SHADOWING) -> Stage:
    """SERVING -> SHADOWING on canary regression, or SERVING -> RECORDED when the promoted
    candidate could not be loaded; there is no other backward edge."""
    if stage is not Stage.SERVING:
        raise TransitionRefused(f"cannot demote from {stage}")
    if to not in _BACKWARD:
        raise TransitionRefused(f"cannot demote to {to}")
    return to


def _counts(window: ShadowWindow) -> dict[str, int]:
    return {"total": window.total, "matches": window.matches, "misses": window.misses}


def _fresh_evidence(store: StateStore, route: str, window: ShadowWindow) -> ShadowWindow | None:
    """`window` without the rows its candidate's last promotion used up. Diffs are never
    subtracted: a promotion had none, so each one is still evidence against the candidate.
    None means the used rows were never counted; they are now, so only later rows are evidence."""
    state = store.get_route(route)
    key = window.candidate or ""
    store.load_spent(route, key)
    if state is None or key not in state.spent_evidence:
        return window
    spent = state.spent_evidence[key]
    if spent is None:
        store.set_spent_evidence(route, key, _counts(window))
        return None
    return replace(
        window,
        total=window.total - spent["total"],
        matches=window.matches - spent["matches"],
        misses=window.misses - spent["misses"],
    )


def _earned(
    store: StateStore,
    route: str,
    window: ShadowWindow,
    min_window: int | None,
    error_limit: float,
) -> bool:
    """Does the evidence promote the candidate of `window`? TransitionRefused if not. False means
    that `_fresh_evidence` has just recorded counts: commit them, then refuse."""
    if by_looks(window.candidate, error_limit):
        if not look_passed(store, route, window.candidate, error_limit):
            raise TransitionRefused(f"no look at error limit {error_limit} has passed")
        return True
    judged = _fresh_evidence(store, route, window)
    if judged is None:
        return False
    needed = matches_needed(route, window.candidate, min_window)
    advance(Stage.SHADOWING, window=judged, min_window=needed)
    return True


def _persist_move(
    store: StateStore,
    route: str,
    stage: Stage,
    to: Stage,
    ts: str,
    evidence: str | None,
    cause: StageCause,
) -> Stage:
    with store.transaction():
        if not store.still_in(route, stage.value):
            raise TransitionLost(route, stage)
        store.append_history(route, HistoryRow(ts, stage.value, to.value, evidence or "", cause))
        store.set_stage(route, to.value)
    return to


def advance_persisted(
    store: StateStore,
    route: str,
    stage: Stage,
    *,
    ts: str = "",
    evidence: str | None = None,
    window: ShadowWindow | None = None,
    min_window: int | None = None,
    cause: StageCause = StageCause.ADVANCEMENT,
    automatic: bool = False,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> Stage:
    """`advance`, then persist the new stage and a history row, in one transaction.

    `stage` is the stage the caller read. TransitionLost is raised if the route has left it.
    `cause` is recorded with the move.

    A promotion ends the hold of a demotion by hand. Only automatic advancement passes
    `automatic`, and its promotion of a held route is refused.

    BUILT -> SHADOWING is refused when `build_candidate` stored a candidate for the route: use
    `enter_shadow`, which checks it against the corpus first.

    Promotion to SERVING also records `window.candidate`, the only candidate `serve` will then
    let answer. To promote a replacement on a SERVING route, call `demote_persisted`, then this
    with the replacement's window, whose rows are gathered while the route is SERVING.
    `replace_persisted` does both in one transaction; automatic advancement uses it.

    Rows that already promoted a candidate cannot promote it again after a demotion. Pass the
    whole `shadow_window`; the used rows are subtracted here, so the ledger must only grow.

    Without a `min_window`, a lookup built from the record needs one match on a route that does not
    redact, and any other candidate, or any candidate of a redacting route, needs 20.

    With an `error_limit` above 0, a model-written function is judged by the four looks of `serve`
    instead, and `min_window` does not apply to it."""
    needed = matches_needed(route, None if window is None else window.candidate, min_window)
    if window is None or not store.path.exists():
        # What this refuses is refused below too; here it does not create the file.
        advance(stage, window=window, min_window=needed)
    with store.transaction():
        if not store.still_in(route, stage.value):
            raise TransitionLost(route, stage)
        if stage is Stage.BUILT and store.read_candidates(route):
            raise TransitionRefused(
                f"{route!r} has a built candidate: use enter_shadow, which checks "
                "it against the recorded corpus"
            )
        promoting = stage is Stage.SHADOWING and window is not None
        if (
            window is None
            or not promoting
            or _earned(store, route, window, min_window, error_limit)
        ):
            next_stage = Stage.SERVING if promoting else advance(stage, window=window)
            state = store.get_route(route)
            if automatic and state is not None and state.held:
                raise TransitionRefused(f"{route!r} was demoted by hand: promote it by hand")
            _persist_move(store, route, stage, next_stage, ts, evidence, cause)
            if next_stage is Stage.SERVING and window is not None:
                store.set_promoted_candidate(route, window.candidate)
                store.set_spent_evidence(route, window.candidate or "", _counts(window))
                store.start_checks(route, window.candidate or "")
                if _is_code(window.candidate, _FUNCTION_CODE):
                    store.restart_tries(route)
                store.set_held(route, False)
            return next_stage
    # Raised after the commit, which keeps the counts `_fresh_evidence` has just recorded.
    raise TransitionRefused("candidate was demoted; only rows recorded from now on count")


def accept_persisted(
    store: StateStore,
    route: str,
    window: ShadowWindow,
    *,
    min_window: int | None = None,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> None:
    """Accept the model-written function `window` belongs to beside the route's table, if its fresh
    evidence would promote it. The stage, the promoted table, the hold and the history stay."""
    with store.transaction():
        if _earned(store, route, window, min_window, error_limit):
            assert window.candidate is not None
            store.set_accepted_function(route, window.candidate)
            store.start_checks(route, window.candidate)
            store.restart_tries(route)


def switch_off_rule(
    store: StateStore, route: str, candidate: str, error_limit: float, *, ts: str = ""
) -> None:
    """Stop the function `candidate` if more of its last LAST_CHECKS comparisons differed than
    `error_limit` allows. A new attempt then starts at zero. Beside a table only the function
    stops; one that serves alone takes the route back to SHADOWING."""
    with store.transaction():
        attempt, state = store.rule_attempt(route, candidate), store.get_route(route)
        if attempt is None or state is None or not _too_many(attempt.marks, error_limit):
            return
        if state.accepted_function == candidate:
            _stop_accepted(store, route, candidate)
            store.restart_attempt(route, candidate)
        if state.promoted_candidate == candidate and state.stage == Stage.SERVING.value:
            cause = StageCause.CANARY_DIFF
            demote_persisted(store, route, Stage.SERVING, ts=ts, evidence=cause.value, cause=cause)


def demote_persisted(
    store: StateStore,
    route: str,
    stage: Stage,
    *,
    ts: str = "",
    evidence: str | None = None,
    to: Stage = Stage.SHADOWING,
    cause: StageCause = StageCause.MANUAL,
) -> Stage:
    """`demote`, then persist the new stage and a history row, and clear the promoted candidate,
    in one transaction. TransitionLost is raised if the route has left `stage`.

    `cause` is recorded with the move. The library passes its own, so the default marks a direct
    call. With the cause MANUAL the route is held: automatic advancement does not promote it, with
    any candidate, until a promotion by hand."""
    next_stage = demote(stage, to=to)
    with store.transaction():
        state = store.get_route(route)
        if state is not None:
            promoted = state.promoted_candidate
            if promoted is not None:
                store.load_spent(route, promoted)
                if promoted not in state.spent_evidence:
                    store.set_spent_evidence(route, promoted, None)
                if cause is not StageCause.REPLACEMENT:  # a replaced function may stay on
                    store.restart_attempt(route, promoted)
        _persist_move(store, route, stage, next_stage, ts, evidence, cause)
        store.set_promoted_candidate(route, None)
        store.set_held(route, cause is StageCause.MANUAL)
    return next_stage


def replace_persisted(
    store: StateStore,
    route: str,
    promoted: str | None,
    *,
    window: ShadowWindow,
    ts: str = "",
    evidence: str | None = None,
    min_window: int | None = None,
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> Stage:
    """Promote the replacement that `window` belongs to on a SERVING route, in one transaction:
    `demote_persisted`, then `advance_persisted`, so no reader sees the route without a promoted
    candidate. The window is judged as in `advance_persisted`; if it is refused, `promoted` stays
    promoted. TransitionLost is raised if the route no longer serves `promoted`."""
    with store.transaction():
        state = store.get_route(route)
        if (
            state is None
            or state.stage != Stage.SERVING.value
            or state.promoted_candidate != promoted
        ):
            raise TransitionLost(route, Stage.SERVING)
        if _earned(store, route, window, min_window, error_limit):
            demote_persisted(
                store,
                route,
                Stage.SERVING,
                ts=ts,
                evidence="replacement is ready",
                cause=StageCause.REPLACEMENT,
            )
            if (
                promoted is not None
                and _is_code(promoted, _FUNCTION_CODE)
                and _is_code(window.candidate, _LOOKUP_CODE)
                and not route.endswith(_REDACTED)
            ):
                store.set_accepted_function(route, promoted)
            return advance_persisted(
                store,
                route,
                Stage.SHADOWING,
                ts=ts,
                evidence=evidence,
                window=window,
                min_window=min_window,
                cause=StageCause.REPLACEMENT,
                error_limit=error_limit,
            )
    # Raised after the commit, as in `advance_persisted`.
    raise TransitionRefused("candidate was demoted; only rows recorded from now on count")


def demote_unloadable(
    store: StateStore,
    route: str,
    unloadable: tuple[str, int],
    *,
    ts: str = "",
) -> bool:
    """Persist SERVING -> RECORDED for a promoted candidate that could not be loaded.

    `unloadable` is the promoted identity and the newest stored version seen when the load
    failed. False means another process was first, and nothing was changed. Every shadow row so
    far is marked used, for all candidates, because a rebuild of the same answers has the same
    identity."""
    with store.transaction():
        state = store.get_route(route)
        if (
            state is None
            or state.stage != Stage.SERVING.value
            or (state.promoted_candidate, store.newest_version(route)) != unloadable
        ):
            return False
        for candidate in sorted({unloadable[0], *store.compared_candidates(route)}):
            store.set_spent_evidence(route, candidate, _counts(_window(store, route, candidate)))
        demote_persisted(
            store,
            route,
            Stage.SERVING,
            ts=ts,
            evidence="promoted candidate could not be loaded",
            to=Stage.RECORDED,
            cause=StageCause.UNLOADABLE,
        )
    return True
