"""Route lifecycle — evidence-gated crystallization stages.

RECORDED -> SCOUTED -> BUILT -> SHADOWING -> SERVING -> RETIRED, with two
backward edges: SERVING -> SHADOWING (demotion on canary regression) and
SERVING -> RECORDED (the promoted candidate could not be loaded). Every
transition requires typed evidence; promotion to SERVING requires a clean
shadow window measured from ledger rows — never asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

from .announcements import StageCause
from .routes import _REDACTED
from .state import HistoryRow, StateStore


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


def matches_needed(route_key: str, candidate: str | None, min_window: int | None) -> int:
    """`min_window` if the caller set one. Otherwise 1 for a lookup built from the record on a route
    that does not redact, and DEFAULT_MIN_WINDOW for anything else."""
    if min_window is not None:
        return min_window
    is_lookup = (candidate or "").partition("@")[0] == _LOOKUP_CODE
    return 1 if is_lookup and not route_key.endswith(_REDACTED) else DEFAULT_MIN_WINDOW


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
) -> Stage:
    """`advance`, then persist the new stage and a history row, in one transaction.

    `stage` is the stage the caller read. TransitionLost is raised if the route has left it.
    `cause` is recorded with the move.

    BUILT -> SHADOWING is refused when `build_candidate` stored a candidate for the route: use
    `enter_shadow`, which checks it against the corpus first.

    Promotion to SERVING also records `window.candidate`, the only candidate `serve` will then
    let answer. To promote a replacement on a SERVING route, call `demote_persisted`, then this
    with the replacement's window, whose rows are gathered while the route is SERVING.
    `replace_persisted` does both in one transaction; automatic advancement uses it.

    Rows that already promoted a candidate cannot promote it again after a demotion. Pass the
    whole `shadow_window`; the used rows are subtracted here, so the ledger must only grow.

    Without a `min_window`, a lookup built from the record needs one match on a route that does not
    redact, and any other candidate, or any candidate of a redacting route, needs 20."""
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
        judged = window
        if stage is Stage.SHADOWING and window is not None:
            judged = _fresh_evidence(store, route, window)
        if window is None or judged is not None:
            next_stage = advance(stage, window=judged, min_window=needed)
            _persist_move(store, route, stage, next_stage, ts, evidence, cause)
            if next_stage is Stage.SERVING and window is not None:
                store.set_promoted_candidate(route, window.candidate)
                store.set_spent_evidence(route, window.candidate or "", _counts(window))
            return next_stage
    # Raised after the commit, which keeps the counts `_fresh_evidence` has just recorded.
    raise TransitionRefused("candidate was demoted; only rows recorded from now on count")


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
    call."""
    next_stage = demote(stage, to=to)
    with store.transaction():
        state = store.get_route(route)
        if state is not None:
            promoted = state.promoted_candidate
            if promoted is not None:
                store.load_spent(route, promoted)
                if promoted not in state.spent_evidence:
                    store.set_spent_evidence(route, promoted, None)
        _persist_move(store, route, stage, next_stage, ts, evidence, cause)
        store.set_promoted_candidate(route, None)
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
) -> Stage:
    """Promote the replacement that `window` belongs to on a SERVING route, in one transaction:
    `demote_persisted`, then `advance_persisted`, so no reader sees the route without a promoted
    candidate. The window is judged as in `advance_persisted`; if it is refused, `promoted` stays
    promoted. TransitionLost is raised if the route no longer serves `promoted`."""
    needed = matches_needed(route, window.candidate, min_window)
    with store.transaction():
        state = store.get_route(route)
        if (
            state is None
            or state.stage != Stage.SERVING.value
            or state.promoted_candidate != promoted
        ):
            raise TransitionLost(route, Stage.SERVING)
        judged = _fresh_evidence(store, route, window)
        if judged is not None:
            advance(Stage.SHADOWING, window=judged, min_window=needed)
            demote_persisted(
                store,
                route,
                Stage.SERVING,
                ts=ts,
                evidence="replacement is ready",
                cause=StageCause.REPLACEMENT,
            )
            return advance_persisted(
                store,
                route,
                Stage.SHADOWING,
                ts=ts,
                evidence=evidence,
                window=window,
                min_window=min_window,
                cause=StageCause.REPLACEMENT,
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
