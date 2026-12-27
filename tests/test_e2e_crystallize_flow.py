"""The whole crystallization loop through `serve()`. Only the model is fake (hermetic).

The test never sets a stage: every transition is the library's own, made on recorded evidence.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CrystalRegistry,
    Route,
    read_calls,
    read_corpus,
    read_ledger,
    serve,
    shadow_window,
    wait_for_comparisons,
)
from ai_crystallization.state import RouteState, StateStore

pytestmark = pytest.mark.unit

# With this seed the canary, at its default rate, skips five served calls and samples the sixth.
CANARY_SEED = 103
UNSAMPLED_CALLS = 5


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


class FakeModel:
    """The only fake: answers every prompt with `greeting` and counts the calls."""

    def __init__(self, greeting: str) -> None:
        self.greeting = greeting
        self.calls = 0

    def __call__(self, *, system: str, prompt: str) -> str:
        self.calls += 1
        return json.dumps({"greeting": self.greeting})


class App:
    """One application holding the real library pieces; it only calls serve() and reads."""

    def __init__(self, root: Path, model: FakeModel) -> None:
        self.model = model
        self.state_path = root / "state.json"
        self.shadow = root / "state.json"
        self.crystals = CrystalRegistry()
        self.canary_rng = random.Random(CANARY_SEED).random

    def call(self) -> str:
        answer = serve(
            ROUTE,
            GreetIn(name="Amir"),
            state_path=self.state_path,
            crystals=self.crystals,
            canary_rng=self.canary_rng,
            model=self.model,
        )
        wait_for_comparisons()
        return answer.greeting

    def store(self) -> StateStore:
        store = StateStore(self.state_path)
        store.load()
        return store

    def route_state(self) -> RouteState | None:
        return self.store().get_route(ROUTE.key)

    def moves(self) -> list[tuple[str, str]]:
        return [(row.from_stage, row.to) for row in self.route_state().history]

    def last_source(self) -> str:
        return read_calls(self.state_path)[-1].source


def test_route_travels_the_whole_loop_on_evidence_alone(tmp_path):
    model = FakeModel("hello")
    app = App(tmp_path, model)

    # Record: the model answers and the scout waits for enough rows.
    for recorded in range(1, 20):
        assert app.call() == "hello"
        assert app.route_state() is None
        assert len(read_corpus(ROUTE.key, app.state_path)) == recorded

    # Scout, build and shadow entry: made by the library after the 20th recorded call.
    assert app.call() == "hello"
    assert app.route_state().stage == "shadowing"
    assert app.moves() == [("recorded", "scouted"), ("scouted", "built"), ("built", "shadowing")]

    # The candidate is a lookup of the recorded answer, not model-written source.
    [built] = app.store().read_candidates(ROUTE.key)
    assert built.source is None
    assert built.table == (('{"name":"Amir"}', '{"greeting":"hello"}'),)
    assert app.crystals.get(ROUTE.key).identity == built.identity

    # Shadow: the model still answers, and nothing is promoted before the window is full.
    for matches in range(1, 20):
        assert app.call() == "hello"
        assert app.last_source() == "model"
        window = shadow_window(app.shadow, ROUTE.key)
        assert (window.matches, window.total) == (matches, matches)
        assert app.route_state().stage == "shadowing"

    # Promote: the 20th match completes a clean window for this candidate.
    assert app.call() == "hello"
    window = shadow_window(app.shadow, ROUTE.key)
    assert window.clean
    assert (window.matches, window.total, window.candidate) == (20, 20, built.identity)
    assert app.route_state().stage == "serving"
    assert app.route_state().promoted_candidate == built.identity
    assert app.moves()[-1] == ("shadowing", "serving")
    assert model.calls == 40

    # Serve: the model would now answer differently, but it is not asked.
    model.greeting = "changed"
    for _ in range(UNSAMPLED_CALLS):
        assert app.call() == "hello"
        assert app.last_source() == "crystal"
    assert model.calls == 40
    assert app.route_state().stage == "serving"

    # Demote: the canary samples this call and sees the model disagree.
    assert app.call() == "hello"
    assert app.last_source() == "crystal"
    assert model.calls == 41
    diff = read_ledger(app.shadow)[-1]
    assert (diff.outcome, diff.diff_fields, diff.candidate) == (
        "canary_diff",
        ["greeting"],
        built.identity,
    )
    assert app.route_state().stage == "shadowing"
    assert app.route_state().promoted_candidate is None
    assert app.moves()[-1] == ("serving", "shadowing")

    # Still in shadow, answered by the model. The model agrees with the crystal again for more
    # than a full window, so only the canary diff can be what holds the route back.
    model.greeting = "hello"
    for further in range(1, 26):
        assert app.call() == "hello"
        assert app.last_source() == "model"
        assert model.calls == 41 + further
        assert read_ledger(app.shadow)[-1].outcome == "match"
        assert app.route_state().stage == "shadowing"
    model.greeting = "changed"
    assert app.call() == "changed"
    assert app.route_state().stage == "shadowing"
    assert len(app.moves()) == 5
