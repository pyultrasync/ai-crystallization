"""Per-route settings of serve() and @crystallize: canary rate, canary draws, shadow window and
scout minimum (hermetic)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CrystalRegistry,
    Route,
    crystallize,
    read_calls,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit

QUICK = {"min_rows": 3, "min_window": 1}  # serving on call 4


class EchoIn(BaseModel):
    text: str


class EchoOut(BaseModel):
    text: str


class ServeApp:
    """One route through serve(), with a counting live function."""

    def __init__(self, root: Path, key: str = "echo", **settings) -> None:
        self.root = root
        self.key = key
        self.settings = settings
        self.live_calls = 0
        self.crystals = CrystalRegistry()
        self.route = Route(
            key=key, input_schema=EchoIn, output_schema=EchoOut, instructions="Echo the text."
        )

    def _live(self, payload: EchoIn) -> EchoOut:
        self.live_calls += 1
        return EchoOut(text=payload.text)

    def call(self) -> str:
        return serve(
            self.route,
            EchoIn(text="hi"),
            state_path=self.root / "state.db",
            crystals=self.crystals,
            live=self._live,
            **self.settings,
        ).text

    def stage(self) -> str:
        store = StateStore(self.root / "state.db")
        store.load()
        state = store.get_route(self.key)
        return "recorded" if state is None else state.stage

    def stages(self, n: int) -> list[str]:
        """The stage after each of `n` calls."""
        seen = []
        for _ in range(n):
            assert self.call() == "hi"
            seen.append(self.stage())
        return seen

    def checks(self, n: int) -> list[bool]:
        """For each of `n` calls, all answered by the crystal: did the live function also run?"""
        seen = []
        for _ in range(n):
            before = self.live_calls
            assert self.call() == "hi"
            wait_for_comparisons()
            row = read_calls(self.root / "state.db")[-1]
            assert (row.route_key, row.source) == (self.key, "crystal")
            seen.append(self.live_calls > before)
        return seen


class DecoratedApp(ServeApp):
    """The same route through @crystallize."""

    def __init__(self, root: Path, key: str = "echo", **settings) -> None:
        super().__init__(root, key, **settings)

        @crystallize(crystals=self.crystals, root=root, name=key, **settings)
        def echo(text: str) -> str:
            self.live_calls += 1
            return text

        self._echo = echo

    def call(self) -> str:
        return self._echo("hi")


both = pytest.mark.parametrize("app_type", [ServeApp, DecoratedApp])


def _serving(app: ServeApp) -> ServeApp:
    """Bring an app with QUICK settings to serving; no canary draw is used on the way."""
    assert app.stages(4) == ["recorded", "recorded", "shadowing", "serving"]
    return app


@both
def test_answer_is_checked_when_the_draw_is_below_the_rate(app_type, tmp_path):
    draws = iter([0.49, 0.5, 0.0])
    app = _serving(app_type(tmp_path, canary_rate=0.5, canary_rng=lambda: next(draws), **QUICK))
    assert app.checks(3) == [True, False, True]


@both
def test_default_rate_is_one_in_ten(app_type, tmp_path):
    draws = iter([0.0999, 0.1])
    app = _serving(app_type(tmp_path, canary_rng=lambda: next(draws), **QUICK))
    assert app.checks(2) == [True, False]


@both
def test_seeded_generator_repeats_the_same_checks(app_type, tmp_path):
    def run(root: Path) -> list[bool]:
        root.mkdir()
        rng = random.Random(7).random
        return _serving(app_type(root, canary_rate=0.5, canary_rng=rng, **QUICK)).checks(20)

    first = run(tmp_path / "first")
    assert run(tmp_path / "second") == first
    assert set(first) == {True, False}


@both
def test_rate_of_one_checks_every_answer(app_type, tmp_path):
    rng = random.Random(7).random
    app = _serving(app_type(tmp_path, canary_rate=1, canary_rng=rng, **QUICK))
    assert app.checks(20) == [True] * 20


@both
@pytest.mark.parametrize("min_window", [3, 20, 25])
def test_min_window_sets_the_matches_needed_to_serve(app_type, min_window, tmp_path):
    app = app_type(tmp_path, min_rows=3, min_window=min_window)
    expected = ["recorded", "recorded", *["shadowing"] * min_window, "serving"]
    assert app.stages(min_window + 3) == expected


@both
def test_min_rows_sets_the_rows_needed_to_shadow(app_type, tmp_path):
    app = app_type(tmp_path, min_rows=4)
    assert app.stages(4) == ["recorded"] * 3 + ["shadowing"]


@both
def test_defaults_are_twenty_rows_and_one_match_for_a_lookup(app_type, tmp_path):
    assert app_type(tmp_path).stages(21) == ["recorded"] * 19 + ["shadowing", "serving"]


@both
def test_two_routes_on_one_root_keep_their_own_settings(app_type, tmp_path):
    first = app_type(tmp_path, "first", canary_rate=1, canary_rng=lambda: 0.5, **QUICK)
    second = app_type(
        tmp_path, "second", canary_rate=0.25, canary_rng=lambda: 0.5, min_rows=4, min_window=2
    )

    stages = [(*first.stages(1), *second.stages(1)) for _ in range(6)]
    assert stages == [
        ("recorded", "recorded"),
        ("recorded", "recorded"),
        ("shadowing", "recorded"),
        ("serving", "shadowing"),
        ("serving", "shadowing"),
        ("serving", "serving"),
    ]
    checks = [(*first.checks(1), *second.checks(1)) for _ in range(3)]
    assert checks == [(True, False)] * 3


@both
def test_window_of_the_current_call_governs_after_a_restart(app_type, tmp_path):
    before = app_type(tmp_path, min_rows=3, min_window=9)
    assert before.stages(6) == ["recorded"] * 2 + ["shadowing"] * 4

    after = app_type(tmp_path, min_rows=3, min_window=4)
    assert after.stages(1) == ["serving"]


NAN = float("nan")
BAD_MINIMUMS = [0, -1, 2.0, 2.5, NAN, "2", True]
refused = pytest.mark.parametrize(
    ("setting", "value"),
    [
        *[
            ("canary_rate", value)
            for value in [0, 0.0, -0.1, 1.01, NAN, float("inf"), "0.5", None, True]
        ],
        ("canary_rng", 7),
        *[("min_window", value) for value in BAD_MINIMUMS],
        *[("min_rows", value) for value in [*BAD_MINIMUMS, None]],
    ],
)


@refused
def test_serve_refuses_a_bad_value_before_answering(setting, value, tmp_path):
    app = ServeApp(tmp_path, **{setting: value})
    with pytest.raises(ValueError, match=setting):
        app.call()
    assert app.live_calls == 0
    assert list(tmp_path.iterdir()) == []


@refused
def test_crystallize_refuses_a_bad_value_when_applied(setting, value, tmp_path):
    with pytest.raises(ValueError, match=setting):
        crystallize(crystals=CrystalRegistry(), root=tmp_path, **{setting: value})
    assert list(tmp_path.iterdir()) == []
