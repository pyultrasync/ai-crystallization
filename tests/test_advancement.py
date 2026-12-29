"""Automatic advancement: calls alone move a route as far as its evidence supports (hermetic).

No test calls the scout, the build, the shadow entry or the promotion itself.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Route,
    crystallize,
    read_ledger,
    serve,
)
from ai_crystallization.advancement import score_route
from ai_crystallization.state import HistoryRow, StateStore

pytestmark = pytest.mark.unit

TO_SHADOWING = [("recorded", "scouted"), ("scouted", "built"), ("built", "shadowing")]
TO_SERVING = [*TO_SHADOWING, ("shadowing", "serving")]
HAND_TO_SHADOWING = [("recorded", "shadowing")]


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


def hand_written(payload: GreetIn) -> GreetOut:
    return GreetOut(greeting=f"hello {payload.name}")


def hand_written_plain(payload) -> str:
    return f"hello {payload.name}"


class App:
    """Route 'greet' through serve(), with a counting live stub."""

    candidate = staticmethod(hand_written)

    def __init__(self, root: Path, **settings) -> None:
        self.root = root
        self.settings = {"canary_rng": lambda: 0.99} | settings
        self.crystals = CrystalRegistry()
        self.prefix = "hello"
        self.live_calls = 0

    def _live(self, payload: GreetIn) -> GreetOut:
        self.live_calls += 1
        return GreetOut(greeting=f"{self.prefix} {payload.name}")

    def call(self, name: str = "Amir") -> str:
        return serve(
            ROUTE,
            GreetIn(name=name),
            state_path=self.root / "state.db",
            crystals=self.crystals,
            live=self._live,
            **self.settings,
        ).greeting

    def repeat(self, times: int) -> None:
        for _ in range(times):
            self.call()

    def register_by_hand(self) -> None:
        self.crystals.register(Crystal(route_key="greet", impl=self.candidate))

    def store(self) -> StateStore:
        store = StateStore(self.root / "state.db")
        store.load()
        return store

    def history(self) -> list[HistoryRow]:
        state = self.store().get_route("greet")
        return [] if state is None else state.history

    def moves(self) -> list[tuple[str, str]]:
        return [(row.from_stage, row.to) for row in self.history()]

    def stored_versions(self) -> list[int]:
        return [row.version for row in self.store().read_candidates("greet")]


class DecoratedApp(App):
    """The same route through @crystallize."""

    candidate = staticmethod(hand_written_plain)

    def __init__(self, root: Path, **settings) -> None:
        super().__init__(root, **settings)

        @crystallize(crystals=self.crystals, root=root, name="greet", **self.settings)
        def greet(name: str) -> str:
            self.live_calls += 1
            return f"{self.prefix} {name}"

        self._greet = greet

    def call(self, name: str = "Amir") -> str:
        return self._greet(name)


both = pytest.mark.parametrize("app_type", [App, DecoratedApp])


@both
def test_repeated_calls_alone_take_a_route_to_serving(app_type, tmp_path):
    app = app_type(tmp_path / "not" / "there" / "yet")
    assert not app.root.exists()

    app.repeat(19)
    assert app.moves() == []
    app.call()
    assert app.moves() == TO_SHADOWING
    app.call()
    assert app.moves() == TO_SERVING

    app.prefix = "live"
    assert app.call("Amir") == "hello Amir"
    assert app.live_calls == 21
    assert app.call("Zed") == "live Zed"

    history = app.history()
    assert app.moves() == TO_SERVING
    expected = [
        "scout accepted: 20 rows",
        "lookup candidate version 1 answers 1 recorded inputs",
        "offline check passed",
        "1 matches, 0 diffs",
    ]
    for row, text in zip(history, expected, strict=True):
        assert text in row.evidence
        assert row.ts


@both
def test_registered_candidate_is_shadowed_without_the_scout(app_type, tmp_path):
    app = app_type(tmp_path)
    app.register_by_hand()
    for name in ("Amir", "Zed", "Mia"):
        app.call(name)

    assert app.moves() == HAND_TO_SHADOWING
    assert app.candidate.__qualname__ in app.history()[0].evidence.split(".")
    assert [row.outcome for row in read_ledger(tmp_path / "state.db")] == ["match", "match"]
    assert app.stored_versions() == []


@both
def test_registered_candidate_needs_twenty_matches_by_default(app_type, tmp_path):
    app = app_type(tmp_path)
    app.register_by_hand()
    app.call()
    assert app.moves() == HAND_TO_SHADOWING
    app.repeat(19)
    assert app.moves() == HAND_TO_SHADOWING
    app.call()
    assert app.moves() == [*HAND_TO_SHADOWING, ("shadowing", "serving")]


def test_window_with_a_diff_is_not_promoted(tmp_path):
    app = App(tmp_path)
    app.register_by_hand()
    app.call()
    app.prefix = "goodbye"
    app.call()
    app.prefix = "hello"
    app.repeat(25)

    outcomes = [row.outcome for row in read_ledger(tmp_path / "state.db")]
    assert outcomes == ["diff"] + ["match"] * 25
    assert app.moves() == HAND_TO_SHADOWING


def test_candidate_that_could_never_serve_is_not_promoted(tmp_path):
    prefixes = ["hello"]

    def capturing(payload: GreetIn) -> GreetOut:
        return GreetOut(greeting=f"{prefixes[0]} {payload.name}")

    app = App(tmp_path)
    crystal = app.crystals.register(Crystal(route_key="greet", impl=capturing))
    assert crystal.identity is None
    app.call()
    app.repeat(25)

    outcomes = [row.outcome for row in read_ledger(tmp_path / "state.db")]
    assert outcomes == ["match"] * 25
    assert app.moves() == HAND_TO_SHADOWING
    assert app.store().get_route("greet").stage == "shadowing"


@both
def test_setting_off_makes_no_transition(app_type, tmp_path):
    app = app_type(tmp_path, auto_advance=False)
    app.repeat(45)
    app.register_by_hand()
    app.call()

    assert app.live_calls == 46
    assert app.store().get_route("greet") is None
    assert app.stored_versions() == []


def test_failing_step_keeps_the_answer_and_the_stage_and_is_tried_again(
    tmp_path, monkeypatch, caplog
):
    def failing(*args, **kwargs):
        raise RuntimeError("quotes Amir")

    app = App(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr("ai_crystallization.advancement.build_candidate", failing)
        assert [app.call() for _ in range(21)] == ["hello Amir"] * 21

    assert app.live_calls == 21
    assert app.moves() == [("recorded", "scouted")]
    assert "advancing route 'greet' failed (RuntimeError)" in caplog.text
    assert "Amir" not in caplog.text

    app.call()
    assert app.moves() == TO_SHADOWING


@both
def test_advancement_continues_after_a_restart(app_type, tmp_path):
    app_type(tmp_path).repeat(20)
    restarted = app_type(tmp_path)
    assert restarted.moves() == TO_SHADOWING
    restarted.repeat(1)
    assert restarted.moves() == TO_SERVING

    assert restarted.call() == "hello Amir"
    assert restarted.live_calls == 1
    assert restarted.stored_versions() == [1]


def test_concurrent_calls_make_each_transition_once(tmp_path, monkeypatch):
    def slow_score(*args, **kwargs):
        score = score_route(*args, **kwargs)
        time.sleep(0.02)  # widens the gap between reading the stage and persisting the next
        return score

    monkeypatch.setattr("ai_crystallization.advancement.score_route", slow_score)
    app = App(tmp_path)
    app.repeat(19)

    barrier = threading.Barrier(8)
    answers: list[str] = []

    def work() -> None:
        barrier.wait(timeout=30)
        for _ in range(5):
            answers.append(app.call())

    threads = [threading.Thread(target=work, daemon=True) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads)
    assert answers == ["hello Amir"] * 40

    app.repeat(20)
    assert app.moves() == TO_SERVING
    assert app.stored_versions() == [1]
