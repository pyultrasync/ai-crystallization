"""A serving route whose promoted built candidate cannot be loaded recovers by itself (hermetic)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import CrystalRegistry, Route, crystallize, serve
from ai_crystallization import crystal as crystal_module
from ai_crystallization.calls import read_calls
from ai_crystallization.lifecycle import demote_unloadable
from ai_crystallization.shadow import ShadowRow, append_row
from ai_crystallization.state import RouteState, StateStore, StoredCandidate

pytestmark = pytest.mark.unit

DEMOTION = ("serving", "recorded", "promoted candidate could not be loaded")


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


class MoodyOut(GreetOut):
    mood: str = "fine"


class App:
    """One process. A second App on the same root is that process after a restart."""

    def __init__(self, root: Path, output_schema: type[GreetOut] = GreetOut) -> None:
        self.root = root
        self.route = Route("greet", GreetIn, output_schema, "Return a greeting.")
        self.crystals = CrystalRegistry()
        self.reply = "hello"
        self.model_calls = 0

    def _model(self, *, system: str, prompt: str) -> str:
        self.model_calls += 1
        return json.dumps({"greeting": self.reply})

    def call(self) -> str:
        return serve(
            self.route,
            GreetIn(name="Amir"),
            state_path=self.root / "state.db",
            crystals=self.crystals,
            model=self._model,
            canary_rng=lambda: 0.99,
        ).greeting

    def repeat(self, times: int) -> None:
        for _ in range(times):
            assert self.call() == self.reply

    def store(self) -> StateStore:
        store = StateStore(self.root / "state.db")
        store.load()
        return store

    def state(self) -> RouteState:
        return self.store().get_route("greet")

    def stage(self) -> str:
        return self.state().stage

    def demotions(self) -> list[tuple[str, str, str]]:
        return [
            (row.from_stage, row.to, row.evidence)
            for row in self.state().history
            if row.from_stage == "serving"
        ]

    def stored(self) -> list[StoredCandidate]:
        return self.store().read_candidates("greet")

    def damage(self, old: str, new: str) -> None:
        with closing(sqlite3.connect(self.root / "state.db")) as db, db:
            changed = db.execute(
                "UPDATE candidates SET candidate = replace(candidate, ?, ?) "
                "WHERE instr(candidate, ?)",
                (old, new, old),
            )
            assert changed.rowcount == 1

    def dump_without_calls(self) -> list[str]:
        """The whole database as SQL, without the row that every answered call adds."""
        with closing(sqlite3.connect(self.root / "state.db")) as db:
            return [line for line in db.iterdump() if not line.startswith('INSERT INTO "calls"')]

    def last_source(self) -> str:
        return read_calls(self.root / "state.db")[-1].source


class DecoratedApp(App):
    """The same route through @crystallize."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)

        @crystallize(crystals=self.crystals, root=root, name="greet", canary_rng=lambda: 0.99)
        def greet(name: str) -> str:
            self.model_calls += 1
            return self.reply

        self._greet = greet

    def call(self) -> str:
        return self._greet("Amir")


def _serving(root: Path, app_type: type[App] = App) -> App:
    app = app_type(root)
    app.repeat(40)
    assert app.stage() == "serving"
    assert app.state().promoted_candidate is not None
    return app


@pytest.mark.parametrize("app_type", [App, DecoratedApp])
def test_damaged_answer_is_rebuilt_and_serves_after_a_new_window(tmp_path, app_type):
    promoted = _serving(tmp_path, app_type).state().promoted_candidate
    app = app_type(tmp_path)
    app.damage("hello", "jello")

    app.repeat(1)
    assert app.demotions() == [DEMOTION]
    assert app.stage() == "shadowing"
    assert app.state().promoted_candidate is None
    assert [(row.version, row.identity) for row in app.stored()] == [(1, promoted), (2, promoted)]
    app.repeat(19)
    assert app.stage() == "shadowing"
    app.repeat(1)
    assert app.stage() == "serving"
    assert app.model_calls == 21

    app.reply = "changed"
    assert app.call() == "hello"
    assert app.last_source() == "crystal"
    assert app.model_calls == 21


def test_unparseable_record_recovers(tmp_path):
    _serving(tmp_path)
    app = App(tmp_path)
    app.damage("{", "")
    app.repeat(21)
    assert app.demotions() == [DEMOTION]
    assert app.stage() == "serving"


def test_identity_from_another_python_or_library_version_recovers(tmp_path, monkeypatch):
    real = crystal_module.candidate_identity
    with monkeypatch.context() as patch:
        patch.setattr(crystal_module, "candidate_identity", lambda impl: f"{real(impl)}0")
        old = _serving(tmp_path).state().promoted_candidate
    app = App(tmp_path)
    app.repeat(20)
    assert app.demotions() == [DEMOTION]
    assert app.stage() == "shadowing"
    app.repeat(1)
    assert app.stage() == "serving"
    assert app.state().promoted_candidate not in (None, old)


def test_changed_output_schema_recovers_from_new_recordings_only(tmp_path, caplog):
    _serving(tmp_path)
    app = App(tmp_path, MoodyOut)
    app.repeat(19)
    assert app.stage() == "recorded"

    app = App(tmp_path, MoodyOut)
    app.repeat(1)
    assert app.stage() == "shadowing"
    assert app.stored()[-1].table == (('{"name":"Amir"}', '{"greeting":"hello","mood":"fine"}'),)

    app = App(tmp_path, MoodyOut)
    app.repeat(20)
    assert app.stage() == "serving"
    app.repeat(1)
    assert app.model_calls == 20
    assert app.demotions() == [DEMOTION]
    assert "two answers" not in caplog.text  # the older schema's outputs are no second answer


def test_mismatch_in_the_new_window_blocks_serving(tmp_path):
    _serving(tmp_path)
    app = App(tmp_path)
    app.damage("hello", "jello")
    app.repeat(1)
    app.reply = "goodbye"
    app.repeat(1)
    app.reply = "hello"
    app.repeat(25)
    assert app.stage() == "shadowing"


def test_recovery_continues_after_a_restart(tmp_path):
    _serving(tmp_path)
    app = App(tmp_path)
    app.damage("hello", "jello")
    app.repeat(6)

    app = App(tmp_path)
    app.repeat(14)
    assert app.stage() == "shadowing"
    app.repeat(1)
    assert app.stage() == "serving"
    assert app.demotions() == [DEMOTION]


def test_loadable_candidate_keeps_serving_and_writes_no_state(tmp_path):
    before = _serving(tmp_path).dump_without_calls()
    app = App(tmp_path)
    app.repeat(3)
    assert app.model_calls == 0
    assert app.dump_without_calls() == before


def test_locked_database_does_not_demote(tmp_path, monkeypatch):
    def locked(store, route):
        raise sqlite3.OperationalError("database is locked")

    _serving(tmp_path)
    app = App(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(StateStore, "read_candidates", locked)
        app.repeat(1)
    assert app.model_calls == 1
    assert app.last_source() == "model"
    assert app.demotions() == []
    assert app.stage() == "serving"

    app.repeat(1)
    assert app.model_calls == 1
    assert app.last_source() == "crystal"


def test_demotion_is_all_or_nothing_and_made_once(tmp_path, monkeypatch):
    def failing(store, route, row):
        raise OSError("disk full")

    app = _serving(tmp_path)
    append_row(tmp_path / "state.db", ShadowRow(1.0, "greet", "miss", [], candidate="m.f@other"))
    before = app.state()
    promoted = before.promoted_candidate

    with monkeypatch.context() as patch:
        patch.setattr(StateStore, "append_history", failing)
        with pytest.raises(OSError, match="disk full"):
            demote_unloadable(app.store(), "greet", (promoted, 1))
    assert app.state() == before
    assert not demote_unloadable(app.store(), "greet", (promoted, 2))
    assert app.state() == before

    assert demote_unloadable(app.store(), "greet", (promoted, 1))
    assert not demote_unloadable(app.store(), "greet", (promoted, 1))
    assert app.demotions() == [DEMOTION]
    assert (app.stage(), app.state().promoted_candidate) == ("recorded", None)
    assert app.state().spent_evidence == {
        promoted: {"total": 20, "matches": 20, "misses": 0},
        "m.f@other": {"total": 1, "matches": 0, "misses": 1},
    }
