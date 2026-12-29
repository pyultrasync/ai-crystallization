from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import BaseModel, computed_field

from ai_crystallization.corpus import CorpusRow

_MIN_ROWS_DEFAULT = 20
_MIN_DETERMINISM = 1.0


class FitnessScore(BaseModel):
    route_key: str
    verdict: Literal["accepted", "rejected", "unmeasured"]
    reason: str | None = None
    fitness: float = 0.0
    repetition: int = 0
    schema_bound: float = 1.0
    determinism: float | None = None

    @computed_field  # type: ignore[prop-decorator]  # mypy has no support for decorated properties
    @property
    def accepted(self) -> bool:
        return self.verdict == "accepted"


@dataclass(frozen=True)
class CorpusTotals:
    """What the scout needs to know of a route's validated rows."""

    rows: int
    repeated: int  # inputs recorded more than once
    conflicting: int  # inputs recorded with more than one output


def _totals(
    rows: Iterable[CorpusRow],
    route_key: str,
    fits: Callable[[CorpusRow], bool] | None,
    one_answer: bool,
) -> CorpusTotals:
    groups: dict[str, list[str]] = {}
    for row in rows:
        if row.route_key == route_key and row.validated and (fits is None or fits(row)):
            groups.setdefault(row.input_json, []).append(row.output_json)
    if one_answer:
        groups = {given: outs for given, outs in groups.items() if len(set(outs)) == 1}
    return CorpusTotals(
        rows=sum(map(len, groups.values())),
        repeated=sum(len(outs) > 1 for outs in groups.values()),
        conflicting=sum(len(set(outs)) > 1 for outs in groups.values()),
    )


def score_route(
    rows: Iterable[CorpusRow] | CorpusTotals,
    route_key: str,
    *,
    min_rows: int = _MIN_ROWS_DEFAULT,
    fits: Callable[[CorpusRow], bool] | None = None,
    one_answer: bool = False,
) -> FitnessScore:
    """Score the route's validated `rows` (see `read_corpus`); with `fits`, only the rows it accepts
    are scored. Rows of another route are ignored. Totals counted before are scored as they are.
    With `one_answer`, rows of inputs recorded with more than one output are left out."""
    totals = rows if isinstance(rows, CorpusTotals) else _totals(rows, route_key, fits, one_answer)
    n = totals.rows
    if n < min_rows:
        return FitnessScore(
            route_key=route_key,
            verdict="rejected",
            reason="corpus_thin",
            repetition=n,
            determinism=0.0,
        )

    if totals.repeated == 0:
        return FitnessScore(
            route_key=route_key,
            verdict="unmeasured",
            reason="no_repeated_inputs",
            repetition=n,
        )

    determinism = (totals.repeated - totals.conflicting) / totals.repeated
    accepted = determinism >= _MIN_DETERMINISM
    return FitnessScore(
        route_key=route_key,
        verdict="accepted" if accepted else "rejected",
        reason=None if accepted else "determinism_below_threshold",
        fitness=n * determinism,
        repetition=n,
        determinism=determinism,
    )
