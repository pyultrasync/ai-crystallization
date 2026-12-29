"""BUILD: an exact-match candidate from the recorded corpus (hermetic, no model)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from ai_crystallization import (
    CorpusRecorder,
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Route,
    Stage,
    TransitionRefused,
    build_candidate,
    enter_shadow,
    read_ledger,
    serve,
    shadow_window,
)
from ai_crystallization.lifecycle import advance_persisted
from ai_crystallization.state import StateStore
from conftest import check_first_table

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


class OtherIn(BaseModel):
    name: str


ROUTE = Route(
    key="greet",
    input_schema=GreetIn,
    output_schema=GreetOut,
    instructions="Return a greeting for the given name.",
)


class Lab:
    def __init__(self, root: Path) -> None:
        self.state = root / "state.json"
        self.shadow = root / "state.json"
        self.corpus = CorpusRecorder(self.state, clock=lambda: "2026-01-01T00:00:00")
        self.crystals = CrystalRegistry()

    def call(self, name: str, greeting: str) -> str:
        """Serve one call whose live answer is `greeting`."""
        return serve(
            ROUTE,
            GreetIn(name=name),
            state_path=self.state,
            crystals=self.crystals,
            live=lambda _: GreetOut(greeting=greeting),
            auto_advance=False,
            canary_rng=lambda: 0.99,
        ).greeting

    def advance(self, stage: Stage, **evidence) -> Stage:
        store = StateStore(self.state)
        store.load()
        return advance_persisted(store, ROUTE.key, stage, **evidence)

    def build(self, route: Route = ROUTE, crystals: CrystalRegistry | None = None):
        return build_candidate(
            route,
            state_path=self.state,
            crystals=self.crystals if crystals is None else crystals,
        )


@pytest.fixture
def lab(tmp_path) -> Lab:
    return Lab(tmp_path)


def test_answers_a_recorded_input_and_misses_an_unseen_one(lab):
    for _ in range(3):
        lab.call("Amir", "hello Amir")
        lab.call("Bea", "yo Bea")
    for name in ("Cleo", "Cleo", "Dara"):  # fewer than three answers
        lab.call(name, "hey")
    lab.advance(Stage.RECORDED)

    result = lab.build()

    assert (result.outcome, result.answered_inputs, result.unusable_inputs) == ("built", 2, 2)
    assert lab.crystals.dispatch("greet", GreetIn(name="Amir")) == GreetOut(greeting="hello Amir")
    assert lab.crystals.dispatch("greet", GreetIn(name="Bea")) == GreetOut(greeting="yo Bea")
    names = ("amir", "Zed", "Cleo", "Dara")
    for declined in (*[GreetIn(name=name) for name in names], OtherIn(name="Amir")):
        with pytest.raises(CrystalMiss):
            lab.crystals.dispatch("greet", declined)


def test_conflicting_outputs_miss_and_repeated_equal_outputs_answer(lab):
    for greeting in ("hello", "hello", "hello", "hi"):  # a majority or latest vote would pick one
        lab.call("Amir", greeting)
    for _ in range(3):
        lab.call("Bea", "yo Bea")
    lab.advance(Stage.RECORDED)

    result = lab.build()

    assert (result.answered_inputs, result.conflicting_inputs) == (1, 1)
    assert lab.crystals.dispatch("greet", GreetIn(name="Bea")).greeting == "yo Bea"
    with pytest.raises(CrystalMiss):
        lab.crystals.dispatch("greet", GreetIn(name="Amir"))


def test_rows_not_validated_are_ignored(lab):
    for _ in range(3):
        lab.call("Amir", "hello")
    lab.corpus.append("greet", '{"name":"Amir"}', '{"greeting":"broken"}', False)
    lab.corpus.append("greet", '{"name":"Bea"}', '{"greeting":"broken"}', False)
    lab.advance(Stage.RECORDED)

    result = lab.build()

    assert (result.answered_inputs, result.conflicting_inputs) == (1, 0)
    assert lab.crystals.dispatch("greet", GreetIn(name="Amir")).greeting == "hello"


def test_registers_the_next_version_and_leaves_the_serving_one_unchanged(lab):
    for _ in range(3):
        lab.call("Amir", "recorded")
    first = lab.crystals.register(
        Crystal(route_key="greet", impl=lambda _: GreetOut(greeting="first"))
    )
    promoted = first.identity
    store = StateStore(lab.state)
    store.set_stage("greet", Stage.SERVING.value)
    store.set_promoted_candidate("greet", promoted)
    store.persist()
    assert lab.call("Amir", "live") == "first"
    before = store.get_route("greet")

    built = lab.build().crystal

    assert built is lab.crystals.get("greet")
    assert (first.version, built.version) == (1, 2)
    assert first.identity == promoted != built.identity
    store.load()
    assert store.get_route("greet") == before
    assert lab.call("Amir", "live") == "live"  # the new version is shadowed, not served
    row = read_ledger(lab.shadow)[-1]
    assert (row.outcome, row.candidate) == ("diff", built.identity)


def test_first_table_check_fails_on_an_input_recorded_twice(lab):
    for name in ("Amir", "Bea", "Amir", "Bea", "Amir"):
        lab.call(name, "hello")
    lab.advance(Stage.RECORDED)
    # Called directly: a build leaves an input recorded twice out of its table.
    table = (('{"name":"Bea"}', '{"greeting":"hello"}'),)
    with pytest.raises(pytest.fail.Exception, match="Bea"):
        check_first_table(ROUTE, StateStore(lab.state), table)
    assert lab.build().answered_inputs == 1
    lab.call("Bea", "hello")
    assert lab.build().answered_inputs == 2


def test_first_table_check_fails_on_three_answers_that_differ(lab):
    for greeting in ("hello", "hello", "hi"):
        lab.call("Amir", greeting)
    # Called directly: a build leaves an input with two answers out of its table.
    table = (('{"name":"Amir"}', '{"greeting":"hello"}'),)
    with pytest.raises(pytest.fail.Exception, match="Amir"):
        check_first_table(ROUTE, StateStore(lab.state), table)


def test_no_consistent_input_registers_nothing_and_says_so(lab):
    lab.call("Amir", "hello")
    lab.call("Amir", "hi")
    lab.advance(Stage.RECORDED)

    result = lab.build()

    assert result.outcome == "no_consistent_input"
    assert result.crystal is None
    assert (result.answered_inputs, result.conflicting_inputs) == (0, 1)
    assert lab.crystals.get("greet") is None


def test_empty_corpus_registers_nothing(lab):
    lab.advance(Stage.RECORDED)
    assert lab.build().outcome == "no_consistent_input"
    assert lab.crystals.get("greet") is None


def test_output_that_does_not_reload_is_not_answered(lab):
    class AliasedOut(BaseModel):
        greeting: str = Field(alias="g")  # recorded by field name, loaded by alias

    for _ in range(3):
        lab.call("Amir", "hello")
    lab.advance(Stage.RECORDED)

    result = lab.build(Route("greet", GreetIn, AliasedOut, ""))

    assert (result.outcome, result.unusable_inputs) == ("no_consistent_input", 1)


@pytest.mark.parametrize("stage", [None, Stage.RETIRED])
def test_refuses_a_route_that_is_not_scouted_or_is_retired(lab, stage):
    lab.call("Amir", "hello")
    if stage is not None:
        lab.advance(Stage.SERVING)
    with pytest.raises(TransitionRefused):
        lab.build()
    assert lab.crystals.get("greet") is None


def test_identity_follows_the_answers_not_the_recording_order(lab):
    for _ in range(3):
        lab.call("Amir", "hello")
        lab.call("Bea", "yo")
    lab.advance(Stage.RECORDED)
    first = lab.build().crystal.identity
    assert first is not None

    lab.call("Amir", "hello")  # repeats add no answer
    with closing(sqlite3.connect(lab.state)) as db, db:
        db.execute("UPDATE corpus SET id = -id")  # reverses the recorded order
    assert lab.build(crystals=CrystalRegistry()).crystal.identity == first

    for _ in range(3):
        lab.call("Cleo", "hey")
    assert lab.build().crystal.identity != first


def test_built_candidate_is_shadowed_promoted_and_survives_a_restart(lab):
    for _ in range(3):
        lab.call("Amir", "hello")
    lab.advance(Stage.RECORDED)
    lab.build()
    lab.advance(Stage.SCOUTED)
    enter_shadow(ROUTE, state_path=lab.state, crystals=lab.crystals)
    for _ in range(20):
        assert lab.call("Amir", "hello") == "hello"
    assert lab.advance(Stage.SHADOWING, window=shadow_window(lab.shadow, "greet")) is Stage.SERVING

    lab.crystals = CrystalRegistry()  # as after a restart
    lab.build()
    assert lab.call("Amir", "live") == "hello"  # the crystal answers
    assert lab.call("Zed", "live") == "live"  # a miss falls back to the live answer
    assert read_ledger(lab.shadow, "serving")[-1].outcome == "miss"
