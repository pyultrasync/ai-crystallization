"""The offline check of a candidate against recorded rows (hermetic, no model)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from ai_crystallization import Crystal, CrystalMiss, ReplayResult, Route, replay_corpus
from ai_crystallization.corpus import CorpusRow

pytestmark = pytest.mark.unit


class In(BaseModel):
    n: int


class Out(BaseModel):
    value: bool | int


ROUTE = Route(key="times", input_schema=In, output_schema=Out, instructions="")


def _row(n: int, value: object, *, route_key: str = "times", validated: bool = True) -> CorpusRow:
    return CorpusRow(
        ts="t",
        route_key=route_key,
        input_json=In(n=n).model_dump_json(),
        output_json=Out(value=value).model_dump_json(),
        validated=validated,
    )


ROWS = [_row(n, n * 10) for n in (1, 2, 3)]


def _faithful(payload: In) -> Out:
    return Out(value=payload.n * 10)


def _replay(impl, rows=ROWS, route: Route = ROUTE) -> ReplayResult:
    return replay_corpus(route, Crystal(route_key=route.key, impl=impl), rows)


def _on_two(act):
    """Faithful, except that input 2 is answered by `act`."""
    return lambda payload: act() if payload.n == 2 else _faithful(payload)


def _raise(exc: Exception):
    raise exc


def test_faithful_candidate_passes_and_each_input_runs_once():
    ran = []

    def impl(payload):
        ran.append(payload.n)
        return _faithful(payload)

    result = _replay(impl, [*ROWS, ROWS[0]])
    assert (result.passed, result.reason) == (True, None)
    assert (result.answered, result.declined, result.mismatches) == (3, 0, ())
    assert ran == [1, 2, 3]


def test_one_wrong_answer_fails_and_is_reported():
    result = _replay(_on_two(lambda: Out(value=99)))
    assert (result.passed, result.reason, result.answered) == (False, "mismatch", 3)
    [found] = result.mismatches
    assert (found.input_json, found.recorded_output_json) == ('{"n":2}', '{"value":20}')
    assert (found.candidate_answer, found.kind) == ('{"value":99}', "different")
    assert found.diff_fields == ("value",)
    assert '{"n":2}' in result.describe()
    assert '{"n":2}' not in result.counts


def test_describe_spells_out_the_first_mismatches_and_counts_the_rest():
    text = _replay(lambda _: Out(value=99), [_row(n, n) for n in range(5)]).describe()
    assert '{"n":2}' in text
    assert '{"n":3}' not in text
    assert text.endswith("; 2 more")


def test_declining_everything_fails():
    result = _replay(lambda _: _raise(CrystalMiss("unknown")))
    assert (result.passed, result.reason) == (False, "nothing_answered")
    assert (result.answered, result.declined) == (0, 3)


def test_declining_some_inputs_passes():
    result = _replay(_on_two(lambda: _raise(CrystalMiss("unknown"))))
    assert (result.passed, result.answered, result.declined) == (True, 2, 1)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_row(1, 10, validated=False), _row(1, 10, route_key="other")],
    ],
    ids=["no-rows", "only-ignored-rows"],
)
def test_empty_corpus_fails(rows):
    result = _replay(_faithful, rows)
    assert (result.passed, result.reason) == (False, "empty_corpus")


def test_equal_value_of_another_type_is_a_mismatch():
    assert Out(value=True) == Out(value=1)
    [found] = _replay(lambda _: Out(value=True), [_row(1, 1)]).mismatches
    assert (found.kind, found.diff_fields) == ("different", ("value",))


def test_exception_is_a_mismatch_and_does_not_escape():
    result = _replay(_on_two(lambda: _raise(RuntimeError("bug"))))
    assert (result.reason, result.answered, result.declined) == ("mismatch", 2, 0)
    [found] = result.mismatches
    assert (found.kind, found.input_json) == ("raised", '{"n":2}')
    assert "bug" in found.candidate_answer


@pytest.mark.parametrize("answer", [None, {"value": 10}], ids=["none", "dict"])
def test_answer_that_is_not_the_output_schema_is_malformed(answer):
    result = _replay(lambda _: answer, ROWS[:1])
    assert (result.reason, result.answered, result.declined) == ("mismatch", 1, 0)
    assert [found.kind for found in result.mismatches] == ["malformed"]


def test_input_recorded_with_two_outputs_fails_only_when_answered():
    rows = [*ROWS, _row(2, 21)]
    answered = _replay(_faithful, rows)
    assert answered.reason == "mismatch"
    assert [found.recorded_output_json for found in answered.mismatches] == ['{"value":21}']
    assert _replay(_on_two(lambda: _raise(CrystalMiss("conflict"))), rows).passed


def test_aliased_input_recorded_by_field_name_is_replayed():
    class AliasedIn(BaseModel):
        n: int = Field(default=0, alias="N")

    result = _replay(_faithful, route=Route("times", AliasedIn, Out, ""))
    assert (result.passed, result.answered) == (True, 3)


def test_recorded_output_that_does_not_reload_cannot_confirm_an_answer():
    row = ROWS[0].model_copy(update={"output_json": '{"other":1}'})
    [found] = _replay(_faithful, [row]).mismatches
    assert (found.kind, found.recorded_output_json) == ("unreadable_record", '{"other":1}')


def test_recorded_input_that_does_not_reload_is_not_run():
    row = ROWS[0].model_copy(update={"input_json": '{"other":1}'})
    result = _replay(lambda _: _raise(AssertionError("must not run")), [row])
    assert (result.unreplayable, result.reason) == (1, "nothing_answered")
