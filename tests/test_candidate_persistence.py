"""Built candidates are stored with the route state and outlive the process (hermetic)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Route,
    Stage,
    TransitionRefused,
    build_candidate,
    crystallize,
    enter_shadow,
    read_ledger,
    serve,
    shadow_window,
)
from ai_crystallization.lifecycle import advance_persisted, demote_persisted
from ai_crystallization.state import RouteState, StateStore

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


class MoodyOut(GreetOut):
    mood: str = "fine"


ROUTE = Route(
    key="greet",
    input_schema=GreetIn,
    output_schema=GreetOut,
    instructions="Return a greeting for the given name.",
)


def _by_hand(payload: GreetIn) -> GreetOut:
    return GreetOut(greeting="hello")


class App:
    """One process. A second App on the same root is that process after a restart."""

    def __init__(self, root: Path, reply: str = "hello") -> None:
        self.root = root
        self.state = root / "state.db"
        self.shadow = root / "state.db"
        self.crystals = CrystalRegistry()
        self.reply = reply  # the model's greeting
        self.model_calls = 0

    def model(self, *, system: str, prompt: str) -> str:
        self.model_calls += 1
        return json.dumps({"greeting": self.reply})

    def call(self, name: str = "Amir", route: Route = ROUTE) -> str:
        return serve(
            route,
            GreetIn(name=name),
            state_path=self.state,
            crystals=self.crystals,
            model=self.model,
            canary_rng=lambda: 0.99,
            min_window=20,
        ).greeting

    def store(self) -> StateStore:
        store = StateStore(self.state)
        store.load()
        return store

    def sql(self, statement: str, *values: object) -> list[tuple]:
        """Run one statement on the state database, past the store."""
        with closing(sqlite3.connect(self.state)) as db, db:
            return db.execute(statement, values).fetchall()

    def dump_without_calls(self) -> list[str]:
        """The whole database as SQL, without the row that every answered call adds."""
        with closing(sqlite3.connect(self.state)) as db:
            return [line for line in db.iterdump() if not line.startswith('INSERT INTO "calls"')]

    def route_state(self) -> RouteState:
        return self.store().get_route("greet")

    def current(self) -> Crystal | None:
        return self.crystals.get("greet")

    def versions(self) -> list[int]:
        return [row.version for row in self.store().read_candidates("greet")]

    def advance(self, stage: Stage) -> None:
        advance_persisted(self.store(), "greet", stage)

    def build(self) -> Crystal:
        return build_candidate(ROUTE, state_path=self.state, crystals=self.crystals).crystal

    def build_replacement(self) -> Crystal:
        """Version 2, which also answers Bea and is not promoted."""
        for _ in range(3):
            self.call("Bea")
        replacement = self.build()
        assert replacement.version == 2
        return replacement

    def promote(self, min_window: int = 1) -> None:
        advance_persisted(
            self.store(),
            "greet",
            Stage.SHADOWING,
            window=shadow_window(self.shadow, "greet"),
            min_window=min_window,
        )

    def demote(self) -> None:
        demote_persisted(self.store(), "greet", Stage.SERVING)


@pytest.fixture
def app(tmp_path) -> App:
    """The route is SERVING and its built version 1, which answers Amir, is promoted."""
    app = App(tmp_path)
    for _ in range(3):
        app.call()
    app.advance(Stage.RECORDED)
    app.build()
    app.advance(Stage.SCOUTED)
    enter_shadow(ROUTE, state_path=app.state, crystals=app.crystals)
    app.call()
    app.promote()
    return app


def test_serving_route_is_served_by_its_crystal_after_a_restart(app):
    before = app.dump_without_calls()
    restarted = App(app.root, reply="live")
    assert restarted.call() == "hello"
    assert restarted.model_calls == 0
    assert restarted.current().version == 1
    assert app.dump_without_calls() == before
    assert restarted.call("Zed") == "live"


@pytest.mark.parametrize("by_hand", [False, True], ids=["built", "by-hand"])
def test_candidate_after_a_restart_gets_a_higher_version_and_no_evidence(app, by_hand):
    app.build_replacement()
    restarted = App(app.root)
    for _ in range(3):
        restarted.call("Cleo")  # a miss, so it is recorded and the next build differs
    if by_hand:
        new = restarted.crystals.register(Crystal(route_key="greet", impl=_by_hand))
    else:
        new = restarted.build()
    assert new.version == 3
    assert new.identity is not None
    assert new.identity not in {row.candidate for row in read_ledger(app.shadow)}

    calls = restarted.model_calls
    assert restarted.call() == "hello"  # the promoted version 1, loaded from the store
    assert restarted.model_calls == calls
    assert restarted.call("Cleo") == "hello"
    assert restarted.model_calls == calls + 1
    window = shadow_window(app.shadow, "greet")
    assert (window.candidate, window.total) == (new.identity, 1)
    restarted.demote()
    with pytest.raises(TransitionRefused, match="window 1 < min 2"):
        restarted.promote(min_window=2)


def test_newer_unpromoted_candidate_does_not_serve_after_a_restart(app):
    replacement = app.build_replacement()
    restarted = App(app.root, reply="live")
    assert restarted.call("Bea") == "live"
    assert restarted.call() == "hello"
    assert restarted.current().identity == replacement.identity
    assert app.route_state().promoted_candidate != replacement.identity


def test_demotion_holds_after_a_restart(app):
    replacement = app.build_replacement()
    app.demote()
    restarted = App(app.root, reply="live")
    assert restarted.call() == "live"
    assert restarted.route_state().stage == "shadowing"
    assert read_ledger(app.shadow)[-1].candidate == replacement.identity


def test_candidate_is_stored_before_it_is_registered(app, monkeypatch):
    def full_disk(store, candidate):
        raise OSError("disk full")

    current = app.current()
    monkeypatch.setattr(StateStore, "append_candidate", full_disk)
    with pytest.raises(OSError, match="disk full"):
        app.build()
    assert app.current() is current


def test_store_loaded_before_the_build_does_not_erase_the_candidate(app):
    stale = app.store()
    app.build_replacement()
    stale.persist()
    assert app.versions() == [1, 2]


def test_store_without_candidates_opens_and_names_the_route(app, caplog):
    """As written before candidates were stored."""
    store = app.store()
    app.sql("DELETE FROM candidates")
    store.set_spent_evidence("greet", "m.f@other", None)
    store.persist()
    restarted = App(app.root)
    for _ in range(2):
        assert restarted.call() == "hello"
    assert restarted.model_calls == 2
    assert caplog.text.count("route 'greet' is serving but has no crystal") == 1
    restarted.advance(Stage.RECORDED)
    assert restarted.build().version == 3


@pytest.mark.parametrize(
    "damage",
    [
        lambda data: data[:-20],
        lambda data: data.replace("hello", "jello"),
    ],
    ids=["cut-short", "changed-answer"],
)
def test_damaged_candidate_leaves_the_route_on_the_model(app, caplog, damage):
    [(data,)] = app.sql("SELECT candidate FROM candidates")
    assert damage(data) != data
    app.sql("UPDATE candidates SET candidate = ?", damage(data))
    restarted = App(app.root)
    assert restarted.call() == "hello"
    assert restarted.model_calls == 1
    assert "route 'greet' is serving but has no crystal" in caplog.text

    assert restarted.route_state().stage == "recorded"
    restarted.advance(Stage.RECORDED)
    rebuilt = restarted.build()
    again = App(app.root)
    again.call()
    assert rebuilt.version == again.current().version == 2
    assert rebuilt.identity == again.current().identity


def test_unreadable_candidate_table_leaves_the_route_on_the_model(app, caplog):
    app.sql("ALTER TABLE candidates RENAME COLUMN candidate TO other")
    assert App(app.root, reply="live").call() == "live"
    assert "stored candidates of route 'greet' could not be read" in caplog.text


def test_candidate_another_process_stores_is_loaded_by_the_next_call(tmp_path, monkeypatch):
    app = App(tmp_path)
    for _ in range(3):
        app.call()
    app.advance(Stage.RECORDED)
    built = app.build()
    app.advance(Stage.SCOUTED)
    enter_shadow(ROUTE, state_path=app.state, crystals=app.crystals)
    [row] = app.sql("SELECT route, version, candidate FROM candidates")
    app.sql("DELETE FROM candidates")
    read = StateStore.read_candidates

    def stored_just_after(store, route):
        found = read(store, route)
        app.sql("INSERT OR IGNORE INTO candidates VALUES (?, ?, ?)", *row)
        return found

    monkeypatch.setattr(StateStore, "read_candidates", stored_just_after)
    other = App(tmp_path)
    assert other.call() == "hello"
    assert other.current() is None
    assert other.call() == "hello"
    assert other.current().identity == built.identity


def test_candidate_is_not_loaded_under_a_changed_output_schema(app, caplog):
    changed = Route(
        key="greet", input_schema=GreetIn, output_schema=MoodyOut, instructions=ROUTE.instructions
    )
    assert App(app.root, reply="live").call(route=changed) == "live"
    assert "stored candidate 1 of route 'greet' is not used" in caplog.text


def test_adopted_function_without_a_candidate_warns_once(tmp_path, caplog):
    @crystallize(crystals=CrystalRegistry(), root=tmp_path, name="shout")
    def shout(text: str) -> str:
        return text.upper()

    store = StateStore(tmp_path / "state.db")
    store.set_stage("shout", Stage.SERVING.value)
    store.persist()
    assert [shout("a"), shout("b")] == ["A", "B"]
    assert caplog.text.count("has no crystal") == 1
