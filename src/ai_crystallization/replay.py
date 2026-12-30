"""Offline check: does a candidate reproduce what was recorded? No model is called.

Every distinct validated input of the route is run through the candidate once and its answer is
compared with each output recorded for it, by the shadow comparison (1 is not 1.0 or True).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ValidationError

from .conformance import _by_field_name
from .corpus import CorpusRow
from .crystal import Crystal, CrystalMiss
from .routes import Route
from .shadow import _compare, _recorded_json
from .state import DEFAULT_ERROR_LIMIT

__all__ = ["ReplayMismatch", "ReplayResult", "replay_corpus"]

_SHOWN = 3  # mismatches spelled out by `describe`
_Kind = Literal["different", "malformed", "raised", "unreadable_record"]


@dataclass(frozen=True)
class ReplayMismatch:
    input_json: str
    recorded_output_json: str
    candidate_answer: str  # JSON text, else its repr; for "raised", the exception's repr
    # "unreadable_record": the recorded output does not reload, so the answer is unconfirmed
    kind: _Kind
    diff_fields: tuple[str, ...] = ()  # only for "different"


@dataclass(frozen=True)
class ReplayResult:
    """Counts are of distinct recorded inputs."""

    route_key: str
    answered: int  # the candidate returned something, right or wrong
    declined: int  # it raised CrystalMiss
    unreplayable: int  # the recorded input does not reload as it was recorded; not run
    mismatches: tuple[ReplayMismatch, ...]  # one per input and recorded output not reproduced
    allowed: int = 0  # so many mismatches do not fail it

    @property
    def reason(self) -> Literal["mismatch", "empty_corpus", "nothing_answered"] | None:
        """Why the candidate fails, or None when it passes."""
        if len(self.mismatches) > self.allowed:
            return "mismatch"
        if self.answered:
            return None
        return "nothing_answered" if self.declined or self.unreplayable else "empty_corpus"

    @property
    def passed(self) -> bool:
        return self.reason is None

    @property
    def counts(self) -> str:
        return (
            f"{self.reason or 'passed'} ({self.answered} answered, {self.declined} declined, "
            f"{self.unreplayable} unreplayable, {len(self.mismatches)} mismatches)"
        )

    def describe(self) -> str:
        """`counts`, then the first mismatches with their recorded data."""
        shown = [
            f"input {m.input_json}: recorded {m.recorded_output_json}, "
            f"candidate {m.kind} {m.candidate_answer}"
            for m in self.mismatches[:_SHOWN]
        ]
        more = len(self.mismatches) - len(shown)
        return "; ".join([self.counts, *shown, *([f"{more} more"] if more else [])])


def _reload(text: str, schema: type[BaseModel]) -> BaseModel | None:
    """The instance recorded as `text`, or None when it does not reload as it was recorded.
    Rows are recorded by field name, which an aliased schema does not accept by itself."""
    for loader in (schema, _by_field_name(schema)):
        try:
            value = loader.model_validate_json(text)
        except ValidationError:
            continue
        if value.model_dump_json() == text:
            return value
    return None


def _text(value: object) -> str:
    try:
        return _recorded_json(value) or repr(value)
    except Exception:
        return f"<{type(value).__name__}>"


def _judge(
    route: Route, answer: object, input_json: str, output_json: str
) -> ReplayMismatch | None:
    recorded = _reload(output_json, route.output_schema)
    diff: list[str] = []
    kind: _Kind
    if not isinstance(answer, route.output_schema):
        kind = "malformed"
    elif recorded is None:
        kind = "unreadable_record"
    else:
        try:
            diff = _compare(recorded, answer)
        except Exception:
            kind = "malformed"
        else:
            if not diff:
                return None
            kind = "different"
    return ReplayMismatch(input_json, output_json, _text(answer), kind, tuple(diff))


def replay_corpus(
    route: Route,
    crystal: Crystal,
    rows: Iterable[CorpusRow],
    error_limit: float = DEFAULT_ERROR_LIMIT,
) -> ReplayResult:
    """Run the route's validated `rows` (see `read_corpus`) through `crystal`.

    It passes when nothing differs from the record and at least one input was answered.
    CrystalMiss is a decline. Any other exception is a mismatch and does not escape. Rows that
    are not validated, or belong to another route, are ignored. An input recorded with two
    outputs fails a candidate that answers it.

    An `error_limit` above 0 applies only to a candidate that names the inputs its model was
    `shown`. Inputs recorded with two outputs are then left out, and that share of the inputs it
    answered without having been shown them may differ from the record. A difference on a shown
    input, or an answer that raised, is malformed or cannot be confirmed, allows none.

    The candidate must return `output_schema` instances, so the plain-value candidates of
    `@crystallize` are not covered.
    """
    outputs: dict[str, dict[str, None]] = {}  # in recorded order, without repeats
    for row in rows:
        if row.validated and row.route_key == route.key:
            outputs.setdefault(row.input_json, {})[row.output_json] = None
    shown = crystal.shown
    if error_limit and shown is not None:
        outputs = {given: said for given, said in outputs.items() if len(said) == 1}
    seen = frozenset(shown or ())
    answered = declined = unreplayable = unseen = 0
    mismatches: list[ReplayMismatch] = []
    for input_json, recorded in outputs.items():
        payload = _reload(input_json, route.input_schema)
        if payload is None:
            unreplayable += 1
            continue
        try:
            answer = crystal.impl(payload)
        except CrystalMiss:
            declined += 1
            continue
        except Exception as exc:
            mismatches += [
                ReplayMismatch(input_json, output, _text(exc), "raised") for output in recorded
            ]
            continue
        answered += 1
        unseen += input_json not in seen
        judged = (_judge(route, answer, input_json, output) for output in recorded)
        mismatches += [found for found in judged if found is not None]
    allowed = 0
    if shown is not None and all(
        found.kind == "different" and found.input_json not in seen for found in mismatches
    ):
        allowed = int(Fraction(str(error_limit)) * unseen)
    return ReplayResult(route.key, answered, declined, unreplayable, tuple(mismatches), allowed)
