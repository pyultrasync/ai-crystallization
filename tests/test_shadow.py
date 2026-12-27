"""Shadow comparison isolates candidate failures from the caller (hermetic)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Route,
    Stage,
    TransitionRefused,
    advance,
    fake_model,
    read_ledger,
    serve_with_shadow,
    shadow_window,
)
from ai_crystallization.shadow import ShadowRow, append_row

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


class OtherOut(BaseModel):
    greeting: str


class UndumpableOut(GreetOut):
    def model_dump(self, **kwargs):
        raise RuntimeError("cannot dump")


LIVE = GreetOut(greeting="hello Amir")


def _raises(payload):
    raise RuntimeError("candidate bug")


def _shadow(impl, ledger):
    route = Route(
        key="greet",
        input_schema=GreetIn,
        output_schema=GreetOut,
        instructions="Return a greeting for the given name.",
    )
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=impl))
    return serve_with_shadow(
        route,
        GreetIn(name="Amir"),
        crystals,
        ledger,
        model=fake_model([LIVE.model_dump_json()]),
        now=lambda: 1.0,
    )


def test_raising_candidate_returns_live_and_records_one_failure_row(tmp_path):
    ledger = tmp_path / "shadow.jsonl"
    assert _shadow(_raises, ledger) == LIVE
    [row] = read_ledger(ledger)
    assert (row.outcome, row.failure_kind, row.diff_fields) == ("candidate_failure", "raised", [])


@pytest.mark.parametrize(
    "answer",
    [
        None,
        "hello Amir",
        {"greeting": "hello Amir"},
        OtherOut(greeting="hello Amir"),
        UndumpableOut(greeting="hello Amir"),
    ],
    ids=["none", "str", "dict", "other-model", "comparison-raises"],
)
def test_malformed_candidate_returns_live_and_records_one_failure_row(tmp_path, answer):
    ledger = tmp_path / "shadow.jsonl"
    assert _shadow(lambda payload: answer, ledger) == LIVE
    [row] = read_ledger(ledger)
    assert (row.outcome, row.failure_kind, row.diff_fields) == (
        "candidate_failure",
        "malformed",
        [],
    )


@pytest.mark.parametrize("impl", [_raises, lambda payload: None], ids=["raised", "malformed"])
def test_failure_rows_never_count_as_agreement(tmp_path, impl):
    ledger = tmp_path / "shadow.jsonl"
    for _ in range(20):
        _shadow(impl, ledger)
    win = shadow_window(ledger, "greet")
    assert (win.total, win.matches, win.match_share) == (20, 0, 0.0)
    with pytest.raises(TransitionRefused):
        advance(Stage.SHADOWING, window=win)


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_process_control_exceptions_still_propagate(tmp_path, exc):
    def impl(payload):
        raise exc()

    with pytest.raises(exc):
        _shadow(impl, tmp_path / "shadow.jsonl")


def test_ordinary_rows_carry_the_evidence_and_no_failure_keys(tmp_path):
    ledger = tmp_path / "shadow.jsonl"
    impls = [
        lambda payload: GreetOut(greeting="hello Amir"),
        lambda payload: GreetOut(greeting="yo"),
    ]
    for impl in impls:
        _shadow(impl, ledger)
    first, second = (Crystal("greet", impl).identity for impl in impls)
    sides = {"input_json": '{"name":"Amir"}', "live_output_json": '{"greeting":"hello Amir"}'}
    assert [json.loads(row.to_json()) for row in read_ledger(ledger)] == [
        {
            "ts": 1.0,
            "route_key": "greet",
            "outcome": "match",
            "diff_fields": [],
            "candidate": first,
            **sides,
            "candidate_output_json": '{"greeting":"hello Amir"}',
        },
        {
            "ts": 1.0,
            "route_key": "greet",
            "outcome": "diff",
            "diff_fields": ["greeting"],
            "candidate": second,
            **sides,
            "candidate_output_json": '{"greeting":"yo"}',
        },
    ]
    assert [r.failure_kind for r in read_ledger(ledger)] == [None, None]


@pytest.mark.parametrize(("greeting", "outcome"), [("yo", "diff"), ("hello Amir", "match")])
def test_row_read_back_carries_input_both_outputs_and_candidate(tmp_path, greeting, outcome):
    def impl(payload):
        answer = GreetOut(greeting=greeting)
        payload.name = "changed by the candidate"
        return answer

    ledger = tmp_path / "shadow.jsonl"
    assert _shadow(impl, ledger) == LIVE
    [row] = read_ledger(ledger)
    assert row.outcome == outcome
    assert GreetIn.model_validate_json(row.input_json) == GreetIn(name="Amir")
    assert GreetOut.model_validate_json(row.live_output_json) == LIVE
    assert GreetOut.model_validate_json(row.candidate_output_json) == GreetOut(greeting=greeting)
    assert row.candidate == Crystal("greet", impl).identity is not None


SWAPPED = CrystalRegistry()  # a global: a captured registry would leave _first no identity


def _first(payload):
    SWAPPED.register(Crystal(route_key="greet", impl=_second))  # replaced while it runs
    return GreetOut(greeting="first")


def _second(payload):
    return GreetOut(greeting="second")


def test_each_row_names_the_candidate_version_it_judged(tmp_path):
    ledger = tmp_path / "shadow.jsonl"
    route = Route(
        key="greet",
        input_schema=GreetIn,
        output_schema=GreetOut,
        instructions="Return a greeting for the given name.",
    )
    SWAPPED.register(Crystal(route_key="greet", impl=_first))
    for _ in range(2):
        serve_with_shadow(
            route,
            GreetIn(name="Amir"),
            SWAPPED,
            ledger,
            live_fn=lambda payload: LIVE,
            now=lambda: 1.0,
        )
    first, second = (Crystal("greet", impl).identity for impl in (_first, _second))
    assert None not in (first, second) and first != second
    assert [(r.candidate, r.candidate_output_json) for r in read_ledger(ledger)] == [
        (first, '{"greeting":"first"}'),
        (second, '{"greeting":"second"}'),
    ]


def _misses(payload):
    raise CrystalMiss("not recognized")


@pytest.mark.parametrize(
    ("impl", "outcome", "recorded"),
    [
        (_raises, "candidate_failure", None),
        (_misses, "miss", None),
        (lambda payload: None, "candidate_failure", None),
        (lambda payload: object(), "candidate_failure", None),
        (lambda payload: {"greeting": 1}, "candidate_failure", '{"greeting": 1}'),
    ],
    ids=["raised", "miss", "none", "no-json-form", "wrong-type"],
)
def test_rows_without_a_usable_answer_keep_the_rest(tmp_path, impl, outcome, recorded):
    ledger = tmp_path / "shadow.jsonl"
    assert _shadow(impl, ledger) == LIVE
    [row] = read_ledger(ledger)
    assert (row.outcome, row.candidate_output_json) == (outcome, recorded)
    assert (row.input_json, row.live_output_json) == (
        '{"name":"Amir"}',
        '{"greeting":"hello Amir"}',
    )
    assert row.candidate == Crystal("greet", impl).identity is not None


def test_input_without_a_json_form_is_absent_and_the_caller_gets_the_answer(tmp_path):
    class BytesIn(BaseModel):
        blob: bytes

    ledger = tmp_path / "shadow.jsonl"
    route = Route(key="greet", input_schema=BytesIn, output_schema=GreetOut, instructions="")
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=lambda payload: LIVE))
    assert (
        serve_with_shadow(
            route,
            BytesIn(blob=b"\xff"),
            crystals,
            ledger,
            live_fn=lambda payload: LIVE,
            now=lambda: 1.0,
        )
        == LIVE
    )
    [row] = read_ledger(ledger)
    assert (row.outcome, row.input_json) == ("match", None)
    assert row.live_output_json == row.candidate_output_json == '{"greeting":"hello Amir"}'


def test_rows_written_before_the_evidence_load_with_it_absent(tmp_path):
    ledger = tmp_path / "shadow.jsonl"
    append_row(ledger, ShadowRow(1.0, "greet", "match", []))
    append_row(ledger, ShadowRow(2.0, "greet", "diff", ["greeting"], candidate="m.f@abc"))
    rows = read_ledger(ledger)
    assert [(r.outcome, r.candidate) for r in rows] == [("match", None), ("diff", "m.f@abc")]
    assert [(r.input_json, r.live_output_json, r.candidate_output_json) for r in rows] == [
        (None, None, None)
    ] * 2


class AnyOut(BaseModel):
    value: Any


def _shadow_values(live, candidate, ledger):
    route = Route(key="any", input_schema=GreetIn, output_schema=AnyOut, instructions="")
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="any", impl=lambda payload: AnyOut(value=candidate)))
    answer = serve_with_shadow(
        route,
        GreetIn(name="Amir"),
        crystals,
        ledger,
        live_fn=lambda payload: AnyOut(value=live),
        now=lambda: 1.0,
    )
    assert type(answer.value) is type(live)
    [row] = read_ledger(ledger)
    return row


@pytest.mark.parametrize(
    "wrap",
    [
        lambda v: v,
        lambda v: {"n": v},
        lambda v: [v],
        lambda v: {"rows": [{"n": [0, v]}]},
        lambda v: (v,),
        lambda v: {v},
        lambda v: {v: "x"},
    ],
    ids=["top", "object", "list", "deep", "tuple", "set", "key"],
)
@pytest.mark.parametrize(("live", "candidate"), [(1, 1.0), (1.0, 1), (True, 1), (1, True)])
def test_equal_values_of_different_types_are_a_diff(tmp_path, wrap, live, candidate):
    row = _shadow_values(wrap(live), wrap(candidate), tmp_path / "shadow.jsonl")
    assert (row.outcome, row.diff_fields) == ("diff", ["value"])


NAN = float("nan")


@pytest.mark.parametrize(
    ("live", "candidate", "outcome"),
    [
        (1, 1, "match"),
        (1.0, 1.0, "match"),
        (True, True, "match"),
        (None, None, "match"),
        ({"a": [1, 2.0, {"b": True}], "c": None}, {"a": [1, 2.0, {"b": True}], "c": None}, "match"),
        ({"a": 1, "b": {"c": 2.0, "d": [True]}}, {"b": {"d": [True], "c": 2.0}, "a": 1}, "match"),
        ({1, 2.0}, {2.0, 1}, "match"),
        ([1, 2], [2, 1], "diff"),
        ([1], [1, 2], "diff"),
        (NAN, NAN, "diff"),
        ([NAN], [NAN], "match"),
    ],
    ids=[
        "int",
        "float",
        "bool",
        "none",
        "nested",
        "key-order",
        "set",
        "list-order",
        "longer",
        "nan",
        "nan-in-list",
    ],
)
def test_same_typed_values_keep_their_verdict(tmp_path, live, candidate, outcome):
    assert _shadow_values(live, candidate, tmp_path / "shadow.jsonl").outcome == outcome
