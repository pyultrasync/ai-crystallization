"""A built candidate enters shadow only if it reproduces the recorded corpus (hermetic)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CorpusRecorder,
    Crystal,
    CrystalRegistry,
    Route,
    ShadowEntryRefused,
    Stage,
    TransitionRefused,
    build_candidate,
    enter_shadow,
    read_ledger,
    serve,
)
from ai_crystallization.lifecycle import advance_persisted
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route(
    key="greet",
    input_schema=GreetIn,
    output_schema=GreetOut,
    instructions="Return a greeting for the given name.",
)


def _by_hand(payload: GreetIn) -> GreetOut:
    return GreetOut(greeting="hello")


class App:
    def __init__(self, root: Path) -> None:
        self.state = root / "state.json"
        self.shadow = root / "state.json"
        self.corpus = CorpusRecorder(self.state)
        self.crystals = CrystalRegistry()

    def call(self, name: str = "Amir", greeting: str = "live") -> str:
        """Serve one call whose live answer is `greeting`."""
        return serve(
            ROUTE,
            GreetIn(name=name),
            state_path=self.state,
            crystals=self.crystals,
            live=lambda _: GreetOut(greeting=greeting),
        ).greeting

    def record(self, name: str, greeting: str) -> None:
        self.corpus.append(
            "greet",
            GreetIn(name=name).model_dump_json(),
            GreetOut(greeting=greeting).model_dump_json(),
            True,
        )

    def edit_corpus(self, sql: str) -> None:
        with closing(sqlite3.connect(self.state)) as db, db:
            db.execute(sql)

    def store(self) -> StateStore:
        store = StateStore(self.state)
        store.load()
        return store

    def stage(self) -> str:
        return self.store().get_route("greet").stage

    def set_stage(self, stage: Stage) -> None:
        store = self.store()
        store.set_stage("greet", stage.value)
        store.persist()

    def build(self) -> Crystal:
        return build_candidate(ROUTE, state_path=self.state, crystals=self.crystals).crystal

    def enter(self) -> Stage:
        return enter_shadow(ROUTE, state_path=self.state, crystals=self.crystals)

    def restart(self) -> None:
        self.crystals = CrystalRegistry()


@pytest.fixture
def app(tmp_path) -> App:
    """The route is BUILT; its candidate answers Amir and Bea with "hello"."""
    app = App(tmp_path)
    for _ in range(3):
        app.call("Amir", "hello")
        app.call("Bea", "hello")
    app.set_stage(Stage.SCOUTED)
    app.build()
    app.set_stage(Stage.BUILT)
    return app


@pytest.mark.parametrize("fresh", [False, True], ids=["same-registry", "fresh-registry"])
def test_passing_candidate_enters_shadow(app, fresh):
    identity = app.crystals.get("greet").identity
    if fresh:
        app.restart()
    assert app.enter() is Stage.SHADOWING
    assert app.stage() == "shadowing"
    last = app.store().get_route("greet").history[-1]
    assert (last.from_stage, last.to) == ("built", "shadowing")
    assert "2 answered" in last.evidence

    assert app.call("Amir", "hello") == "hello"
    [row] = read_ledger(app.shadow)
    assert (row.outcome, row.candidate) == ("match", identity)
    assert identity is not None


def test_one_wrong_answer_is_refused_and_the_model_keeps_answering(app):
    app.record("Amir", "hi")
    before = app.state.read_bytes()
    with pytest.raises(ShadowEntryRefused, match="Amir") as caught:
        app.enter()
    [found] = caught.value.result.mismatches
    assert found.input_json == '{"name":"Amir"}'
    assert found.recorded_output_json == '{"greeting":"hi"}'
    assert app.state.read_bytes() == before
    assert app.stage() == "built"
    assert app.call() == "live"
    assert read_ledger(app.shadow) == []

    app.build()  # leaves the conflicting input out
    assert app.enter() is Stage.SHADOWING


def test_declining_everything_is_refused_and_the_model_keeps_answering(app):
    app.edit_corpus("DELETE FROM corpus")
    app.record("Zed", "hello")
    with pytest.raises(ShadowEntryRefused, match="nothing_answered"):
        app.enter()
    assert app.stage() == "built"
    assert app.call() == "live"
    assert read_ledger(app.shadow) == []


def test_advance_persisted_does_not_go_around_the_check(app):
    before = app.state.read_bytes()
    with pytest.raises(TransitionRefused, match="enter_shadow"):
        advance_persisted(app.store(), "greet", Stage.BUILT)
    assert app.state.read_bytes() == before


@pytest.mark.parametrize("stage", [Stage.SHADOWING, Stage.SERVING])
def test_failing_replacement_is_not_stored_or_registered(app, monkeypatch, stage):
    app.set_stage(stage)
    current, stored = app.crystals.get("greet"), app.store().read_candidates("greet")
    monkeypatch.setattr(
        "ai_crystallization.build._recorded_output",
        lambda table, input_json: '{"greeting":"wrong"}',
    )
    with pytest.raises(ShadowEntryRefused):
        app.build()
    assert app.crystals.get("greet") is current
    assert app.store().read_candidates("greet") == stored
    assert len(stored) == 1


@pytest.mark.parametrize("fresh", [False, True], ids=["same-registry", "fresh-registry"])
@pytest.mark.parametrize("stage", [Stage.SHADOWING, Stage.SERVING])
def test_serve_does_not_shadow_a_failing_candidate(app, caplog, stage, fresh):
    app.record("Amir", "hi")
    app.set_stage(stage)
    if fresh:
        app.restart()
    assert [app.call(), app.call()] == ["live", "live"]
    assert [(row.outcome, row.candidate) for row in read_ledger(app.shadow)] == [("miss", None)] * 2
    [message] = [r.getMessage() for r in caplog.records if "is not shadowed" in r.getMessage()]
    assert "is not shadowed: mismatch" in message
    assert "Amir" not in caplog.text


def test_unreadable_corpus_does_not_cost_the_caller_the_answer(app, caplog):
    app.edit_corpus("UPDATE corpus SET validated = 'Cleo'")
    app.set_stage(Stage.SHADOWING)
    assert app.call() == "live"
    assert "6 unreadable rows skipped" in caplog.text
    assert "is not shadowed: empty_corpus" in caplog.text
    assert "Cleo" not in caplog.text  # the log names the rows, not their data
    assert [row.outcome for row in read_ledger(app.shadow)] == ["miss"]


def test_hand_written_candidate_is_not_checked(app):
    app.record("Amir", "hi")
    by_hand = app.crystals.register(Crystal(route_key="greet", impl=_by_hand))
    assert app.enter() is Stage.SHADOWING
    assert app.call("Amir", "hello") == "hello"
    [row] = read_ledger(app.shadow)
    assert (row.outcome, row.candidate) == ("match", by_hand.identity)


def test_refuses_a_route_that_is_not_built_or_has_no_candidate(app):
    app.state.unlink()
    app.set_stage(Stage.BUILT)
    app.restart()
    with pytest.raises(TransitionRefused, match="no candidate"):
        app.enter()
    assert app.stage() == "built"
    app.set_stage(Stage.SCOUTED)
    with pytest.raises(TransitionRefused, match="not built"):
        app.enter()
    assert app.stage() == "scouted"
