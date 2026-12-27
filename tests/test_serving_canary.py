"""The canary on SERVING routes, through the real serve() and @crystallize (hermetic)."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CallRow,
    Crystal,
    CrystalRegistry,
    ModelReply,
    Route,
    ShadowRow,
    Stage,
    StageCause,
    TokenUsage,
    TransitionRefused,
    crystallize,
    read_calls,
    read_corpus,
    read_ledger,
    serve,
    shadow_window,
    wait_for_comparisons,
)
from ai_crystallization.lifecycle import ShadowWindow, advance_persisted, demote_persisted
from ai_crystallization.state import HistoryRow, RouteState, StateStore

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
USAGE = TokenUsage(input_tokens=11, output_tokens=3)


def _greet(payload: GreetIn) -> GreetOut:
    return GreetOut(greeting="hi")


def _registry() -> CrystalRegistry:
    """A fresh registry, as after a restart."""
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_greet))
    return crystals


IDENTITY = _registry().get("greet").identity


class Lab:
    def __init__(self, root: Path) -> None:
        self.state = root / "state.db"
        self.shadow = root / "state.db"
        self.reply: str | Exception = "hi"  # the model's greeting, or what it raises
        self.model_calls = 0
        self.draw: float | None = 0.99

    def model(self, *, system: str, prompt: str) -> ModelReply:
        self.model_calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return ModelReply(json.dumps({"greeting": self.reply}), USAGE)

    def store(self) -> StateStore:
        store = StateStore(self.state)
        store.load()
        return store

    def route_state(self) -> RouteState:
        return self.store().get_route("greet")

    def call(self, model=None) -> str:
        options = {} if self.draw is None else {"canary_rng": lambda: self.draw}
        answer = serve(
            ROUTE,
            GreetIn(name="Amir"),
            state_path=self.state,
            crystals=_registry(),
            model=model or self.model,
            now=lambda: 5.0,
            **options,
        )
        wait_for_comparisons()
        return answer.greeting

    def last_call(self) -> CallRow:
        return read_calls(self.state)[-1]

    def window(self) -> ShadowWindow:
        return shadow_window(self.shadow, "greet")

    def ledgers(self) -> tuple[list[ShadowRow], list[ShadowRow]]:
        return read_ledger(self.shadow), read_ledger(self.shadow, "serving")

    def promote(self) -> None:
        advance_persisted(
            self.store(), "greet", Stage.SHADOWING, window=self.window(), min_window=1
        )


@pytest.fixture
def lab(tmp_path) -> Lab:
    """The route is SERVING, promoted on one matching shadow row."""
    lab = Lab(tmp_path)
    store = lab.store()
    store.set_stage("greet", Stage.SHADOWING.value)
    store.persist()
    assert lab.call() == "hi"
    lab.promote()
    assert lab.route_state().stage == "serving"
    assert lab.route_state().promoted_candidate == IDENTITY is not None
    return lab


def test_diff_persists_the_demotion_and_blocks_promoting_again(lab):
    before = lab.model_calls
    assert lab.call() == "hi"
    assert lab.model_calls == before
    assert lab.last_call().source == "crystal"

    lab.draw = 0.0
    lab.reply = "changed"
    assert lab.call() == "hi"  # the canary only compares
    assert lab.model_calls == before + 1
    assert (lab.last_call().source, lab.last_call().usage) == ("crystal", None)
    shadow, serving = lab.ledgers()
    assert shadow[-1] == ShadowRow(
        5.0,
        "greet",
        "canary_diff",
        ["greeting"],
        candidate=IDENTITY,
        input_json='{"name":"Amir"}',
        live_output_json='{"greeting":"changed"}',
        candidate_output_json='{"greeting":"hi"}',
    )
    assert serving == []
    state = lab.route_state()
    assert (state.stage, state.promoted_candidate) == ("shadowing", None)
    last = state.history[-1]
    assert (last.from_stage, last.to, last.evidence) == ("serving", "shadowing", "canary_diff")

    lab.reply = "hi"
    assert lab.call() == "hi"
    assert lab.model_calls == before + 2
    assert (lab.last_call().source, lab.last_call().usage) == ("model", USAGE)
    assert lab.call() == "hi"
    with pytest.raises(TransitionRefused, match="diff rows"):
        lab.promote()
    assert lab.route_state().stage == "shadowing"


def test_match_is_recorded_outside_the_promotion_evidence(lab):
    window, calls = lab.window(), lab.model_calls
    lab.draw = 0.0
    assert lab.call() == "hi"
    assert lab.model_calls == calls + 1
    assert read_ledger(lab.shadow, "serving") == [
        ShadowRow(
            5.0,
            "greet",
            "canary_match",
            [],
            candidate=IDENTITY,
            input_json='{"name":"Amir"}',
            live_output_json='{"greeting":"hi"}',
            candidate_output_json='{"greeting":"hi"}',
        )
    ]
    assert lab.window() == window
    assert read_corpus("greet", lab.state) == []
    assert lab.route_state().stage == "serving"

    lab.draw = 0.99
    assert lab.call() == "hi"
    assert lab.model_calls == calls + 1
    assert lab.last_call().source == "crystal"


def test_unsampled_call_neither_calls_the_model_nor_writes_a_row(lab):
    ledgers, calls = lab.ledgers(), lab.model_calls
    lab.draw = 0.99
    lab.reply = "changed"
    assert lab.call() == "hi"
    assert lab.model_calls == calls
    assert lab.ledgers() == ledgers


def test_failed_model_call_is_logged_and_is_not_a_diff(lab, caplog):
    ledgers, calls = lab.ledgers(), lab.model_calls
    lab.draw = 0.0
    lab.reply = RuntimeError("provider down")
    assert lab.call() == "hi"
    assert lab.model_calls == calls + 1
    assert "canary for 'greet' skipped" in caplog.text
    assert lab.ledgers() == ledgers
    assert lab.route_state().stage == "serving"


def test_failed_state_write_is_logged_after_the_diff_row(lab, monkeypatch, caplog):
    def full_disk(store):
        raise OSError("disk full")

    lab.draw = 0.0
    monkeypatch.setattr(StateStore, "persist", full_disk)
    lab.reply = "changed"
    assert lab.call() == "hi"
    assert "canary comparison for 'greet' failed (OSError)" in caplog.text
    assert read_ledger(lab.shadow)[-1].outcome == "canary_diff"


def test_route_demoted_during_the_live_call_is_not_demoted_again(lab):
    def demoting_model(*, system: str, prompt: str) -> ModelReply:
        demote_persisted(lab.store(), "greet", Stage.SERVING, evidence="other call")
        return lab.model(system=system, prompt=prompt)

    lab.draw = 0.0
    lab.reply = "changed"
    assert lab.call(demoting_model) == "hi"
    assert read_ledger(lab.shadow)[-1].outcome == "canary_diff"
    state = lab.route_state()
    assert state.stage == "shadowing"
    assert state.history[-1] == HistoryRow(
        "", "serving", "shadowing", "other call", StageCause.MANUAL
    )
    assert len(state.history) == 2  # the promotion and the other call's demotion


def test_default_sampling_compares_one_call_in_ten(lab):
    lab.draw = None
    random.seed(7)
    expected = sum(random.random() < 0.1 for _ in range(100))
    assert expected > 0
    calls = lab.model_calls
    random.seed(7)
    for _ in range(100):
        assert lab.call() == "hi"
    assert lab.model_calls == calls + expected
    assert [row.outcome for row in read_ledger(lab.shadow, "serving")] == [
        "canary_match"
    ] * expected


def test_crystallized_function_answers_only_after_the_diff(tmp_path):
    crystals = CrystalRegistry()

    @crystallize(crystals=crystals, root=tmp_path, name="shout", canary_rng=lambda: 0.0)
    def shout(text: str) -> str:
        return text.upper()

    crystal = crystals.register(Crystal(route_key="shout", impl=lambda payload: "crystal"))
    assert crystal.identity is not None
    store = StateStore(tmp_path / "state.db")
    store.set_stage("shout", Stage.SERVING.value)
    store.set_promoted_candidate("shout", crystal.identity)
    store.persist()

    assert shout("a") == "crystal"
    wait_for_comparisons()
    assert shout("a") == "A"


@pytest.mark.parametrize(
    ("reply", "ledger", "outcome", "stage"),
    [("changed", "shadow", "diff", "shadowing"), ("hi", "serving", "match", "serving")],
)
def test_canary_row_records_what_a_shadow_row_records(lab, reply, ledger, outcome, stage):
    lab.draw = 0.0
    lab.reply = reply
    assert lab.call() == "hi"
    canary = read_ledger(lab.shadow, ledger)[-1]
    assert canary.outcome == f"canary_{outcome}"
    assert GreetIn.model_validate_json(canary.input_json) == GreetIn(name="Amir")
    assert GreetOut.model_validate_json(canary.live_output_json) == GreetOut(greeting=reply)
    assert GreetOut.model_validate_json(canary.candidate_output_json) == GreetOut(greeting="hi")
    assert lab.route_state().stage == stage

    store = lab.store()
    store.set_stage("greet", Stage.SHADOWING.value)
    store.persist()
    assert lab.call() == reply
    assert read_ledger(lab.shadow)[-1] == replace(canary, outcome=outcome)


def test_canary_row_keeps_the_input_a_crystal_changes(tmp_path):
    def impl(payload: GreetIn) -> GreetOut:
        payload.name = "changed by the crystal"
        return GreetOut(greeting="hi")

    crystals = CrystalRegistry()
    crystal = crystals.register(Crystal(route_key="greet", impl=impl))
    path = tmp_path / "state.db"
    store = StateStore(path)
    store.set_stage("greet", Stage.SERVING.value)
    store.set_promoted_candidate("greet", crystal.identity)
    store.persist()
    serve(
        ROUTE,
        GreetIn(name="Amir"),
        state_path=path,
        crystals=crystals,
        live=lambda payload: GreetOut(greeting="hi"),
        canary_rng=lambda: 0.0,
    )
    wait_for_comparisons()
    [row] = read_ledger(path, "serving")
    assert (row.outcome, row.input_json) == ("canary_match", '{"name":"Amir"}')
