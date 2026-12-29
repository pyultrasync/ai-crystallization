"""Each committed history row is logged once and passed once to `on_stage_change` (hermetic)."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CrystalRegistry,
    Route,
    Stage,
    StageCause,
    StageChange,
    TransitionRefused,
    advancement,
    build_candidate,
    crystal,
    crystallize,
    enter_shadow,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.announcements import announce
from ai_crystallization.lifecycle import advance_persisted
from ai_crystallization.state import HistoryRow, StateStore

pytestmark = pytest.mark.unit

LOGGER = "ai_crystallization.announcements"
TO_SHADOWING = [("recorded", "scouted"), ("scouted", "built"), ("built", "shadowing")]
LOOP = TO_SHADOWING + [("shadowing", "serving"), ("serving", "shadowing")]


class EchoIn(BaseModel):
    text: str


class EchoOut(BaseModel):
    text: str


class ServeApp:
    """One route. Calls 1 and 2 stay recorded, call 3 reaches shadowing, call 4 reaches serving,
    and the canary checks every later crystal answer."""

    def __init__(self, root: Path, key: str = "echo", **settings: Any) -> None:
        self.root = root
        self.key = key
        self.settings = {"min_rows": 3, "min_window": 1, "canary_rate": 1} | settings
        self.reply = "hi"
        self.route = Route(key, EchoIn, EchoOut, "Echo the text.")
        self.crystals = CrystalRegistry()
        self.state_path = root / "state.db"

    def call(self) -> str:
        return serve(
            self.route,
            EchoIn(text="hi"),
            state_path=self.state_path,
            crystals=self.crystals,
            live=lambda _: EchoOut(text=self.reply),
            **self.settings,
        ).text

    def loop(self) -> None:
        assert [self.call() for _ in range(4)] == ["hi"] * 4
        self.reply = "changed"
        assert self.call() == "hi"  # the crystal's answer; the canary demotes the route
        wait_for_comparisons()

    def history(self) -> list[StageChange]:
        store = StateStore(self.state_path)
        store.load()
        state = store.get_route(self.key)
        rows = [] if state is None else state.history
        return [StageChange(self.key, r.from_stage, r.to, r.evidence, r.ts, r.cause) for r in rows]


class DecoratedApp(ServeApp):
    """The same route through @crystallize."""

    def __init__(self, root: Path, key: str = "echo", **settings: Any) -> None:
        super().__init__(root, key, **settings)

        @crystallize(crystals=self.crystals, root=root, name=key, **self.settings)
        def echo(text: str) -> str:
            return self.reply

        self._echo = echo

    def call(self) -> str:
        return self._echo("hi")


both = pytest.mark.parametrize("app_type", [ServeApp, DecoratedApp])


@pytest.fixture(autouse=True)
def _info_level(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)


def _moves(changes: list[StageChange]) -> list[tuple[str, str]]:
    return [(c.from_stage, c.to_stage) for c in changes]


def _logged(caplog, level: int = logging.INFO) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


def _lines(changes: list[StageChange]) -> list[str]:
    return [
        f"route {c.route_key!r} moved {c.from_stage} -> {c.to_stage}: {c.evidence!r}"
        for c in changes
    ]


@both
def test_whole_loop_is_announced_once_per_history_row(tmp_path, caplog, app_type):
    seen: list[StageChange] = []
    app = app_type(tmp_path, on_stage_change=seen.append)
    assert [app.call(), app.call()] == ["hi", "hi"]
    assert (app.history(), seen, _logged(caplog)) == ([], [], [])

    assert [app.call(), app.call()] == ["hi", "hi"]
    promoted = app.history()
    assert _moves(promoted) == LOOP[:-1]
    assert seen == promoted

    assert app.call() == "hi"  # the canary matches
    wait_for_comparisons()
    assert app.history() == seen == promoted
    assert _logged(caplog) == _lines(promoted)

    app.reply = "changed"
    assert app.call() == "hi"
    wait_for_comparisons()
    demoted = app.history()
    assert demoted[:-1] == promoted
    assert _moves(demoted[-1:]) == LOOP[-1:]
    assert demoted[-1].evidence == "canary_diff"
    assert seen == demoted
    assert _logged(caplog) == _lines(promoted)
    assert _logged(caplog, logging.WARNING) == _lines(demoted[-1:])

    assert app.call() == "changed"  # a shadow diff
    assert app.history() == seen == demoted
    assert _logged(caplog) == _lines(promoted)
    assert _logged(caplog, logging.WARNING) == _lines(seen[-1:])
    assert all(change.evidence and change.ts for change in seen)
    causes = [StageCause.ADVANCEMENT] * 4 + [StageCause.CANARY_DIFF]
    assert [c.cause for c in seen] == causes
    assert [r.cause for r in caplog.records if r.name == LOGGER] == causes


@both
def test_raising_callback_costs_neither_the_answer_nor_the_change(tmp_path, caplog, app_type):
    def fail(change: StageChange) -> None:
        raise RuntimeError("callback failed")

    app = app_type(tmp_path, on_stage_change=fail)
    app.loop()
    assert _moves(app.history()) == LOOP
    assert _logged(caplog) == _lines(app.history()[:-1])
    assert _logged(caplog, logging.WARNING) == _lines(app.history()[-1:])
    assert _logged(caplog, logging.ERROR) == [
        f"stage callback for route 'echo' failed on {a} -> {b}" for a, b in LOOP
    ]


@both
def test_changes_are_logged_without_a_callback(tmp_path, caplog, app_type):
    app = app_type(tmp_path)
    app.loop()
    assert _moves(app.history()) == LOOP
    assert _logged(caplog) == _lines(app.history()[:-1])
    assert _logged(caplog, logging.WARNING) == _lines(app.history()[-1:])


def test_interrupt_in_a_callback_reaches_the_caller(tmp_path):
    def interrupt(change: StageChange) -> None:
        raise KeyboardInterrupt

    app = ServeApp(tmp_path, on_stage_change=interrupt)
    assert [app.call(), app.call()] == ["hi", "hi"]
    with pytest.raises(KeyboardInterrupt):
        app.call()
    assert _moves(app.history()) == TO_SHADOWING


def test_callback_sees_the_stored_change_and_may_use_the_library(tmp_path):
    seen: list[tuple[bool, str]] = []

    def use_library(change: StageChange) -> None:
        if advancement.STATE_LOCK.locked() or crystal._REGISTER_LOCK.locked():
            return  # the call below would hang; the missing entry fails the test instead
        other = ServeApp(tmp_path, "other", min_rows=99)
        seen.append((change in app.history(), other.call()))

    app = ServeApp(tmp_path, on_stage_change=use_library)
    app.loop()
    assert seen == [(True, "hi")] * len(LOOP)


def test_recovery_of_an_unloadable_candidate_is_announced(tmp_path, caplog):
    before = ServeApp(tmp_path)
    assert [before.call() for _ in range(4)] == ["hi"] * 4
    old = before.history()
    assert _moves(old) == LOOP[:-1]
    with closing(sqlite3.connect(before.state_path)) as db:
        db.execute("UPDATE candidates SET candidate = ''")
        db.commit()
    caplog.clear()

    seen: list[StageChange] = []
    app = ServeApp(tmp_path, on_stage_change=seen.append)
    assert app.call() == "hi"
    assert _moves(seen) == [("serving", "recorded"), *TO_SHADOWING]
    assert [c.cause for c in seen] == [StageCause.UNLOADABLE] + [StageCause.ADVANCEMENT] * 3
    assert app.history() == old + seen
    assert _logged(caplog) == _lines(seen)


def test_moves_made_by_hand_are_announced(tmp_path, caplog):
    seen: list[StageChange] = []
    locked: list[bool] = []

    def record(change: StageChange) -> None:
        seen.append(change)
        locked.append(crystal._REGISTER_LOCK.locked())

    app = ServeApp(tmp_path, auto_advance=False)
    assert [app.call() for _ in range(3)] == ["hi"] * 3
    paths = {"state_path": app.state_path, "crystals": app.crystals}

    store = StateStore(app.state_path, record)
    advance_persisted(store, "echo", Stage.RECORDED)
    build_candidate(app.route, **paths, move_ts="2", on_stage_change=record)
    enter_shadow(app.route, **paths, ts="3", on_stage_change=record)
    with pytest.raises(TransitionRefused):
        advance_persisted(store, "echo", Stage.SHADOWING)

    assert _moves(seen) == TO_SHADOWING
    assert seen[0].evidence == ""
    assert seen == app.history()
    assert locked == [False] * len(TO_SHADOWING)
    assert _logged(caplog) == _lines(seen)


def test_only_committed_rows_are_announced(tmp_path, caplog):
    seen: list[StageChange] = []
    store = StateStore(tmp_path / "state.db", seen.append)
    with pytest.raises(RuntimeError, match="rolled back"):
        with store.transaction():
            store.append_history(
                "r", HistoryRow("1", "recorded", "scouted", "lost", StageCause.ADVANCEMENT)
            )
            store.persist()
            raise RuntimeError("rolled back")
    assert (seen, _logged(caplog)) == ([], [])
    store.persist()
    assert (seen, _logged(caplog)) == ([], [])

    store.append_history(
        "r", HistoryRow("2", "recorded", "scouted", "kept", StageCause.ADVANCEMENT)
    )
    assert (seen, _logged(caplog)) == ([], [])
    kept = [StageChange("r", "recorded", "scouted", "kept", "2", StageCause.ADVANCEMENT)]
    store.persist()
    assert (seen, _logged(caplog)) == (kept, _lines(kept))
    store.persist()
    assert (seen, _logged(caplog)) == (kept, _lines(kept))


@pytest.mark.parametrize("cause", StageCause)
def test_only_the_cause_decides_the_level(caplog, cause):
    change = StageChange("r", "serving", "shadowing", "canary_diff", "1", cause)
    announce(change, None)
    level = logging.WARNING if cause is StageCause.CANARY_DIFF else logging.INFO
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [(level, *_lines([change]))]


def test_a_callback_that_is_not_callable_is_refused(tmp_path):
    with pytest.raises(ValueError, match="on_stage_change"):
        ServeApp(tmp_path, on_stage_change=7).call()
    with pytest.raises(ValueError, match="on_stage_change"):
        crystallize(crystals=CrystalRegistry(), root=tmp_path, on_stage_change=7)
    assert list(tmp_path.iterdir()) == []
