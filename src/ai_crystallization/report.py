"""Per-route crystallization report: how far each route has crystallized and what it saved.

Read-only: every figure comes from the store `serve()` already writes. A figure with no
evidence behind it is None in the typed row and "unknown" in the text, never zero.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .announcements import StageChange
from .build import two_answer_counts
from .calls import CallRow, read_calls
from .corpus import read_corpus
from .lifecycle import Stage, _window
from .scout import score_route
from .shadow import read_ledger
from .state import StateStore

__all__ = [
    "RouteReport",
    "RouteStatus",
    "UnknownStage",
    "crystallization_report",
    "render_report",
    "render_table",
    "route_status",
]

UNKNOWN = "unknown"
_HEADER = (
    "route",
    "stage",
    "crystal calls",
    "model calls",
    "shadow match rate",
    "scout fitness",
    "estimated tokens avoided",
    "shadow coverage",
)


@dataclass(frozen=True)
class UnknownStage:
    """A stored stage this version does not know, which another version may have written."""

    value: str  # as stored; may be empty


@dataclass(frozen=True)
class RouteReport:
    route_key: str
    stage: Stage | UnknownStage
    crystal_calls: int | None  # both counts are None when the route has no call rows
    model_calls: int | None  # includes live functions and fallbacks after a crystal failure
    shadow_match_rate: float | None  # `ShadowWindow.match_share`; does not gate promotion
    scout_fitness: float | None  # None until the scout has enough rows to measure it
    estimated_tokens_avoided: float | None  # None when no model call recorded usage
    coverage: float | None = None  # `ShadowWindow.coverage`; None without shadow rows
    unreadable_rows: int = 0  # stored calls, comparisons and examples that could not be read
    # Inputs recorded with two answers, which stay with the function, and all inputs recorded more
    # than once. Both are None when no input has two answers (see `two_answer_counts`).
    two_answer_inputs: int | None = None
    repeated_inputs: int | None = None


@dataclass(frozen=True)
class RouteStatus:
    route_key: str
    stage: Stage | UnknownStage
    history: tuple[StageChange, ...]  # every recorded stage change, oldest first


def _stage(store: StateStore, route_key: str) -> Stage | UnknownStage:
    """As in `serve()`, a route with no persisted state is RECORDED. `serve()` does not act on a
    stage it does not know; a reader shows it, so that one route does not hide the others."""
    state = store.get_route(route_key)
    if state is None:
        return Stage.RECORDED
    try:
        return Stage(state.stage)
    except ValueError:
        return UnknownStage(state.stage)


def stage_text(stage: Stage | UnknownStage) -> str:
    """The stage as printed. The quotes keep an empty stored stage visible."""
    if isinstance(stage, UnknownStage):
        return f"{stage.value!r} (not known to this version)"
    return stage.value


def route_status(*, state_path: Path, route_key: str | None = None) -> list[RouteStatus]:
    """The stage and the whole history of `route_key`, or of every route, sorted by route key.

    Pass the same `state_path` as `serve()`; for `@crystallize` it is `root / "state.db"`. A route
    whose calls are recorded but whose stage never changed is RECORDED with an empty history.
    Nothing is written. No store at `state_path` raises FileNotFoundError, and a `route_key` the
    store does not hold raises LookupError. A stored stage this version does not know is given
    as an UnknownStage.
    """
    if not state_path.exists():
        raise FileNotFoundError(f"no store at {state_path}")
    store = StateStore(state_path, read_only=True)
    store.load()
    keys = store.route_keys()
    if route_key is not None:
        if route_key not in keys:
            raise LookupError(f"no route {route_key!r} in {state_path}")
        keys = [route_key]
    found = []
    for key in keys:
        state = store.get_route(key)
        rows = [] if state is None else state.history
        history = tuple(
            StageChange(key, r.from_stage, r.to, r.evidence, r.ts, r.cause) for r in rows
        )
        found.append(RouteStatus(key, _stage(store, key), history))
    return found


def _tokens_avoided(crystal_calls: int, model_rows: list[CallRow]) -> float | None:
    """Crystal calls x mean (input + output) tokens of the model calls that recorded usage."""
    totals = [
        r.usage.input_tokens + r.usage.output_tokens for r in model_rows if r.usage is not None
    ]
    return crystal_calls * sum(totals) / len(totals) if totals else None


def _scout_fitness(state_path: Path, route_key: str, unreadable: Counter[str]) -> float | None:
    score = score_route(read_corpus(route_key, state_path, unreadable=unreadable), route_key)
    # For these two outcomes the scout's 0.0 is a default, not a measurement.
    if score.verdict == "unmeasured" or score.reason == "corpus_thin":
        return None
    return score.fitness


def crystallization_report(
    *,
    state_path: Path,
    route_keys: Iterable[str] = (),
) -> list[RouteReport]:
    """One row per route, sorted by route key. Pass the same `state_path` as `serve()`.

    Routes are found in the persisted state, the call ledger and the shadow ledger. Name any
    others in `route_keys` (for example `registry.keys()`) to list them too. As in `serve()`,
    a route with no persisted state is RECORDED. A recorded row that cannot be read is logged,
    skipped and counted in `unreadable_rows`. A stored stage this version does not know is given
    as an UnknownStage.
    """
    unreadable: Counter[str] = Counter()
    calls = read_calls(state_path, unreadable=unreadable)
    shadow_rows = read_ledger(state_path, unreadable=unreadable)
    store = StateStore(state_path, read_only=True)
    store.load()
    keys = (
        set(route_keys)
        | set(store._routes)
        | {r.route_key for r in calls}
        | {r.route_key for r in shadow_rows}
        | set(unreadable)
    )

    report = []
    for key in sorted(keys):
        rows = [r for r in calls if r.route_key == key]
        model_rows = [r for r in rows if r.source == "model"]
        crystal_calls = len(rows) - len(model_rows)
        window = _window(store, key, store.newest_compared(key))
        fitness = _scout_fitness(state_path, key, unreadable)  # also counts unreadable examples
        two_answers, repeated = two_answer_counts(key, store) or (None, None)
        report.append(
            RouteReport(
                route_key=key,
                stage=_stage(store, key),
                crystal_calls=crystal_calls if rows else None,
                model_calls=len(model_rows) if rows else None,
                shadow_match_rate=window.match_share if window.total else None,
                scout_fitness=fitness,
                estimated_tokens_avoided=_tokens_avoided(crystal_calls, model_rows),
                coverage=window.coverage if window.total else None,
                unreadable_rows=unreadable[key],
                two_answer_inputs=two_answers,
                repeated_inputs=repeated,
            )
        )
    return report


def _cell(value: float | None, spec: str) -> str:
    return UNKNOWN if value is None else format(value, spec)


def render_table(table: Sequence[Sequence[str]]) -> str:
    """Rows of cells as left-aligned text columns."""
    widths = [max(len(cell) for cell in column) for column in zip(*table)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table
    )


def render_report(report: Sequence[RouteReport]) -> str:
    """The report as a plain-text table with one line per route, then a line that counts the
    repeated inputs with two answers and a last line that counts the unreadable rows, each only if
    there are any."""
    if not report:
        return "No routes recorded."
    table = [_HEADER] + [
        (
            r.route_key,
            stage_text(r.stage),
            _cell(r.crystal_calls, ",d"),
            _cell(r.model_calls, ",d"),
            _cell(r.shadow_match_rate, ".1%"),
            _cell(r.scout_fitness, ",.1f"),
            _cell(r.estimated_tokens_avoided, ",.0f"),
            _cell(r.coverage, ".1%"),
        )
        for r in report
    ]
    text = render_table(table)
    varying = [
        f"{r.route_key} {r.two_answer_inputs:,d} of {r.repeated_inputs:,d}"
        for r in report
        if r.two_answer_inputs is not None
    ]
    if varying:
        text += f"\nrepeated inputs with two answers: {', '.join(varying)}"
    skipped = [f"{r.route_key} {r.unreadable_rows:,d}" for r in report if r.unreadable_rows]
    return f"{text}\nunreadable rows skipped: {', '.join(skipped)}" if skipped else text
