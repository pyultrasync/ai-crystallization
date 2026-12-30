"""A replacement earns its own promotion while the promoted candidate keeps answering (hermetic)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Route,
    Stage,
    StageCause,
    StageChange,
    TransitionRefused,
    build_candidate,
    crystallize,
    read_ledger,
    serve,
    shadow_window,
    wait_for_comparisons,
)
from ai_crystallization.lifecycle import (
    TransitionLost,
    advance_persisted,
    demote_persisted,
    replace_persisted,
)
from ai_crystallization.state import RouteState, StateStore

pytestmark = pytest.mark.unit

SWITCH = [("serving", "shadowing"), ("shadowing", "serving")]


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


def _hand_written(payload: GreetIn) -> GreetOut:
    return GreetOut(greeting=f"hello {payload.name}")


def _changed(payload: GreetIn) -> GreetOut:
    return GreetOut(greeting="hello " + payload.name)


def _changed_plain(payload) -> str:
    return "hello " + payload.name


def _disagreeing(payload: GreetIn) -> GreetOut:
    return GreetOut(greeting="wrong")


def _raising(payload: GreetIn) -> GreetOut:
    raise RuntimeError("broken replacement")


class App:
    """One process that serves 'greet'. Another App on the same root is a restart."""

    changed = staticmethod(_changed)

    def __init__(self, root: Path, **settings) -> None:
        self.root = root
        self.shadow = root / "state.db"
        self.settings = {"canary_rng": lambda: 0.99, "min_window": 3, "min_rows": 3} | settings
        self.crystals = CrystalRegistry()
        self.prefix = "hello"
        self.live_calls = 0

    def _live(self, payload: GreetIn) -> GreetOut:
        self.live_calls += 1
        return GreetOut(greeting=f"{self.prefix} {payload.name}")

    def call(self, name: str) -> str:
        return serve(
            ROUTE,
            GreetIn(name=name),
            state_path=self.root / "state.db",
            crystals=self.crystals,
            live=self._live,
            **self.settings,
        ).greeting

    def answered_live(self, name: str) -> bool:
        """Call once, and tell whether that took the one live call allowed."""
        before = self.live_calls
        assert self.call(name) == f"hello {name}"
        assert self.live_calls - before in (0, 1)
        return self.live_calls > before

    def register(self, impl) -> str:
        return self.crystals.register(Crystal(route_key="greet", impl=impl)).identity

    def store(self) -> StateStore:
        store = StateStore(self.root / "state.db")
        store.load()
        return store

    def state(self) -> RouteState:
        return self.store().get_route("greet")

    def promoted(self) -> str | None:
        return self.state().promoted_candidate

    def moves(self) -> list[tuple[str, str]]:
        return [(row.from_stage, row.to) for row in self.state().history]


class DecoratedApp(App):
    """The same route through @crystallize."""

    changed = staticmethod(_changed_plain)

    def __init__(self, root: Path, **settings) -> None:
        super().__init__(root, **settings)

        @crystallize(crystals=self.crystals, root=root, name="greet", **self.settings)
        def greet(name: str) -> str:
            self.live_calls += 1
            return f"{self.prefix} {name}"

        self.call = greet


def _serving(app: App) -> str:
    """Calls alone promote the built version 1, which answers only Amir. Returns its identity."""
    assert [app.answered_live("Amir") for _ in range(6)] == [True] * 6
    assert app.state().stage == "serving"
    return app.promoted()


def _build_replacement(app: App) -> str:
    """Version 2, which also answers Bea. Returns its identity."""
    recorder = App(app.root, auto_advance=False)
    assert [recorder.answered_live("Bea") for _ in range(3)] == [True] * 3
    crystal = build_candidate(
        ROUTE, state_path=app.root / "state.db", crystals=app.crystals
    ).crystal
    assert crystal.version == 2
    assert crystal.identity != app.promoted()
    return crystal.identity


def test_promoted_candidate_answers_until_the_built_replacement_takes_over(tmp_path):
    app = App(tmp_path)
    first = _serving(app)
    second = _build_replacement(app)
    old_rows = read_ledger(app.shadow)
    assert [(row.outcome, row.candidate) for row in old_rows] == [("match", first)] * 3
    before = app.state()

    assert not app.answered_live("Amir")
    assert read_ledger(app.shadow) == old_rows
    assert all(app.answered_live(name) for name in ("Bea", "Zed", "Bea"))
    assert [(row.outcome, row.candidate) for row in read_ledger(app.shadow)[3:]] == [
        ("match", second),
        ("miss", second),
        ("match", second),
    ]
    assert app.state() == before
    assert not app.answered_live("Amir")

    assert app.answered_live("Bea")
    assert app.promoted() == second
    assert app.moves()[len(before.history) :] == SWITCH
    assert "3 matches, 0 diffs, 1 misses" in app.state().history[-1].evidence
    assert not app.answered_live("Bea")


def test_replacement_and_its_window_outlive_a_restart(tmp_path):
    app = App(tmp_path)
    first = _serving(app)
    second = _build_replacement(app)
    assert app.answered_live("Bea")

    restarted = App(tmp_path)
    assert not restarted.answered_live("Amir")
    assert restarted.answered_live("Bea")
    assert restarted.promoted() == first
    assert restarted.answered_live("Bea")
    assert restarted.promoted() == second
    assert not restarted.answered_live("Bea")


@pytest.mark.parametrize("app_type", [App, DecoratedApp])
def test_changed_code_takes_over_after_a_restart(app_type, tmp_path):
    first = _serving(app_type(tmp_path))
    restarted = app_type(tmp_path)
    changed = restarted.register(restarted.changed)
    for name in ("Bea", "Cleo", "Dara"):
        assert not restarted.answered_live("Amir")
        assert restarted.promoted() == first
        assert restarted.answered_live(name)
    assert restarted.promoted() == changed
    assert restarted.moves()[-2:] == SWITCH
    assert not restarted.answered_live("Zed")


def test_replacement_of_code_that_is_not_stored(tmp_path):
    app = App(tmp_path)
    by_hand = app.register(_hand_written)
    assert [app.answered_live("Amir") for _ in range(5)] == [True] * 4 + [False]
    assert app.promoted() == by_hand

    restarted = App(tmp_path)
    changed = restarted.register(_changed)
    assert changed != by_hand
    assert [restarted.answered_live("Amir") for _ in range(4)] == [True] * 3 + [False]
    assert restarted.promoted() == changed


@pytest.mark.parametrize(
    ("impl", "outcome"), [(_disagreeing, "diff"), (_raising, "candidate_failure")]
)
def test_bad_replacement_changes_nothing(tmp_path, impl, outcome):
    app = App(tmp_path)
    _serving(app)
    before = app.state()
    bad = app.register(impl)
    for _ in range(4):
        assert app.answered_live("Bea")
        assert not app.answered_live("Amir")
    rows = read_ledger(app.shadow)[3:]
    assert [(row.outcome, row.candidate) for row in rows] == [(outcome, bad)] * 4
    assert app.state() == before


def test_setting_off_keeps_the_promotion_by_hand(tmp_path):
    app = App(tmp_path)
    first = _serving(app)
    second = _build_replacement(app)
    before = app.state()
    app.settings["auto_advance"] = False
    assert [app.answered_live("Amir") for _ in range(3)] == [True] * 3
    window = shadow_window(app.shadow, "greet")
    assert (window.candidate, window.matches, window.clean) == (second, 3, True)
    assert app.state() == before

    restarted = App(tmp_path, auto_advance=False)
    assert not restarted.answered_live("Amir")
    assert restarted.crystals.get("greet").identity == first

    demote_persisted(app.store(), "greet", Stage.SERVING)
    advance_persisted(app.store(), "greet", Stage.SHADOWING, window=window, min_window=3)
    assert app.promoted() == second
    assert not app.answered_live("Bea")


def test_canary_diff_still_demotes_the_promoted_candidate(tmp_path):
    app = App(tmp_path)
    first = _serving(app)
    second = _build_replacement(app)
    app.settings["canary_rng"] = lambda: 0.0
    app.prefix = "changed"
    before = app.live_calls
    assert app.call("Amir") == "hello Amir"
    wait_for_comparisons()
    assert app.live_calls == before + 1
    row = read_ledger(app.shadow)[-1]
    assert (row.outcome, row.candidate) == ("canary_diff", first)
    assert (app.state().stage, app.promoted()) == ("shadowing", None)

    app.settings["canary_rng"] = lambda: 0.99
    app.prefix = "hello"
    assert [app.answered_live("Amir") for _ in range(4)] == [True] * 3 + [False]
    assert app.promoted() == second


def test_direct_demotion_holds_any_candidate_until_a_direct_promotion(tmp_path):
    app = App(tmp_path)
    first = _serving(app)
    demote_persisted(app.store(), "greet", Stage.SERVING)
    assert [app.answered_live("Amir") for _ in range(5)] == [True] * 5
    by_hand = app.register(_hand_written)
    assert [app.answered_live("Bea") for _ in range(5)] == [True] * 5

    window = shadow_window(app.shadow, "greet")
    assert by_hand != first
    assert (window.candidate, window.matches, window.clean) == (by_hand, 5, True)
    assert (app.state().stage, app.state().held) == ("shadowing", True)

    with pytest.raises(TransitionRefused):
        advance_persisted(app.store(), "greet", Stage.SHADOWING, window=window, min_window=6)
    assert app.state().held is True
    advance_persisted(app.store(), "greet", Stage.SHADOWING, window=window, min_window=3)
    assert (app.state().stage, app.state().held) == ("serving", False)
    assert not app.answered_live("Bea")


def test_canary_demotion_after_a_promotion_by_hand_does_not_hold(tmp_path):
    app = App(tmp_path)
    _serving(app)
    demote_persisted(app.store(), "greet", Stage.SERVING)
    for name in ("Bea", "Amir"):
        assert [app.answered_live(name) for _ in range(3)] == [True] * 3
    window = shadow_window(app.shadow, "greet")
    advance_persisted(app.store(), "greet", Stage.SHADOWING, window=window, min_window=3)

    app.settings["canary_rng"] = lambda: 0.0
    app.prefix = "changed"
    app.call("Amir")
    wait_for_comparisons()
    assert (app.state().stage, app.state().held) == ("shadowing", False)

    app.settings["canary_rng"] = lambda: 0.99
    app.prefix = "hello"
    assert [app.answered_live("Bea") for _ in range(5)] == [True] * 4 + [False]


def test_switch_is_one_stored_change(tmp_path):
    app = App(tmp_path)
    _serving(app)
    second = _build_replacement(app)
    seen = []

    def on_stage_change(change) -> None:
        state = app.state()
        seen.append((change.from_stage, change.to_stage, state.stage, state.promoted_candidate))

    app.settings["on_stage_change"] = on_stage_change
    for _ in range(3):
        app.call("Bea")
    assert seen == [(*move, "serving", second) for move in SWITCH]


def test_cause_alone_tells_a_replacement_from_a_canary_demotion(tmp_path):
    app = App(tmp_path)
    _serving(app)
    _build_replacement(app)
    seen: list[StageChange] = []
    app.settings["on_stage_change"] = seen.append
    for _ in range(3):
        app.call("Bea")
    assert [(c.from_stage, c.to_stage) for c in seen] == SWITCH
    assert [c.cause for c in seen] == [StageCause.REPLACEMENT] * 2

    app.settings["canary_rng"] = lambda: 0.0
    app.prefix = "changed"
    assert app.call("Bea") == "hello Bea"
    wait_for_comparisons()
    alerts = [c for c in seen if c.cause is StageCause.CANARY_DIFF]
    assert alerts == seen[2:]
    assert [(c.from_stage, c.to_stage) for c in alerts] == [("serving", "shadowing")]


def test_only_the_canary_demotion_is_logged_as_a_warning(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="ai_crystallization")
    app = App(tmp_path)
    _serving(app)
    _build_replacement(app)
    for _ in range(3):
        app.call("Bea")
    app.settings["canary_rng"] = lambda: 0.0
    app.prefix = "changed"
    assert app.call("Bea") == "hello Bea"
    wait_for_comparisons()

    causes = [row.cause for row in app.state().history]
    assert causes[-3:] == [StageCause.REPLACEMENT] * 2 + [StageCause.CANARY_DIFF]
    assert causes.count(StageCause.CANARY_DIFF) == 1
    records = [r for r in caplog.records if r.name.split(".")[0] == "ai_crystallization"]
    lines = [r for r in records if r.name == "ai_crystallization.announcements"]
    assert [r.cause for r in lines] == causes
    assert [r.levelno for r in lines[:-1]] == [logging.INFO] * (len(causes) - 1)
    assert [r for r in records if r.levelno >= logging.WARNING] == lines[-1:]


def test_process_that_still_holds_the_replaced_candidate(tmp_path):
    app, other = App(tmp_path), App(tmp_path)
    first = _serving(app)
    assert not other.answered_live("Amir")
    assert other.crystals.get("greet").identity == first
    second = _build_replacement(app)
    for _ in range(3):
        app.call("Bea")
    assert app.promoted() == second

    rows = read_ledger(app.shadow)
    assert not other.answered_live("Bea")
    assert read_ledger(app.shadow) == rows
    current = other.crystals.get("greet")
    assert (current.identity, current.version) == (second, 2)


def test_refused_replacement_changes_nothing(tmp_path):
    app = App(tmp_path)
    first = _serving(app)
    _build_replacement(app)
    app.call("Bea")
    before = app.state()
    window = shadow_window(app.shadow, "greet")
    with pytest.raises(TransitionRefused, match="window 1 < min 2"):
        replace_persisted(app.store(), "greet", first, window=window, min_window=2)
    with pytest.raises(TransitionLost):
        replace_persisted(app.store(), "greet", "m.f@other", window=window, min_window=1)
    assert app.state() == before
