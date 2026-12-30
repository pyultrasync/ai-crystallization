"""A lookup that declines a repeated input is rebuilt to cover it, by ordinary calls (hermetic)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import CrystalRegistry, Route, crystallize, read_ledger, serve
from ai_crystallization.corpus import read_corpus
from ai_crystallization.state import RouteState, StateStore, StoredCandidate

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route("greet", GreetIn, GreetOut, "Return a greeting.")


class App:
    """One process that serves 'greet'. Another App on the same root is another process."""

    def __init__(self, root: Path, **settings) -> None:
        self.root = root
        self.state_path = root / "state.db"
        self.settings = {"canary_rng": lambda: 0.99, "min_window": 3, "min_rows": 4} | settings
        self.crystals = CrystalRegistry()
        self.replies: dict[str, str] = {}
        self.model_calls = 0

    def _reply(self, name: str) -> str:
        self.model_calls += 1
        return self.replies.get(name, "hello")

    def _model(self, *, system: str, prompt: str) -> str:
        name = json.loads(prompt.rsplit("Input: ", 1)[1])["name"]
        return json.dumps({"greeting": self._reply(name)})

    def call(self, name: str) -> str:
        return serve(
            ROUTE,
            GreetIn(name=name),
            state_path=self.state_path,
            crystals=self.crystals,
            model=self._model,
            **self.settings,
        ).greeting

    def calls(self, *names: str) -> int:
        """Call once per name, and return how many model calls that took."""
        before = self.model_calls
        for name in names:
            assert self.call(name) == self.replies.get(name, "hello")
        return self.model_calls - before

    def state(self) -> RouteState:
        store = StateStore(self.state_path)
        store.load()
        return store.get_route("greet")

    def stored(self) -> list[StoredCandidate]:
        return StateStore(self.state_path).read_candidates("greet")

    def answers(self) -> list[list[str]]:
        """The names each stored lookup answers, oldest version first."""
        return [[json.loads(given)["name"] for given, _ in row.table] for row in self.stored()]

    def promoted(self) -> int | None:
        """The version that serves, or None."""
        state = self.state()
        if state.stage != "serving":
            return None
        [version] = [r.version for r in self.stored() if r.identity == state.promoted_candidate]
        return version

    def recorded(self, name: str) -> int:
        rows = read_corpus("greet", self.state_path)
        return sum(json.loads(row.input_json)["name"] == name for row in rows)

    def outcomes(self, version: int) -> list[str]:
        """The shadow-ledger outcomes of the identity stored as `version`."""
        identity = self.stored()[version - 1].identity
        return [r.outcome for r in read_ledger(self.state_path) if r.candidate == identity]

    def sql(self, statement: str) -> None:
        with closing(sqlite3.connect(self.state_path)) as db, db:
            db.execute(statement)

    def refuse_inserts(self, table: str) -> None:
        self.sql(
            f"CREATE TRIGGER refuse BEFORE INSERT ON {table} "
            "BEGIN SELECT RAISE(ABORT, 'refused'); END"
        )


class DecoratedApp(App):
    """The same route through @crystallize."""

    def __init__(self, root: Path, **settings) -> None:
        super().__init__(root, **settings)

        @crystallize(crystals=self.crystals, root=root, name="greet", **self.settings)
        def greet(name: str) -> str:
            return self._reply(name)

        self.call = greet


both_apps = pytest.mark.parametrize("app_type", [App, DecoratedApp])
ALL = ["Amir", "Bea", "Cleo"]


def _shadowing(app: App) -> App:
    """Version 1 is built from three identical answers for each name."""
    recorder = type(app)(app.root, auto_advance=False)
    assert recorder.calls(*ALL, *ALL, "Amir", "Bea") == 8
    assert app.calls("Cleo") == 1
    assert (app.state().stage, app.answers()) == ("shadowing", [ALL])
    return app


def _serving(app: App) -> App:
    assert _shadowing(app).calls(*ALL) == 3
    assert app.promoted() == 1
    return app


def _version_2_takes_over(app: App) -> None:
    """From the call that builds version 2 until it serves."""
    assert app.answers() == [ALL, [*ALL, "Dara"]]
    assert app.outcomes(2) == []
    assert app.calls(*ALL) == 0
    assert app.calls("Dara", "Dara") == 2
    assert app.promoted() == 1
    assert app.calls("Dara") == 1
    assert app.outcomes(2) == ["match"] * 3
    assert app.promoted() == 2
    assert app.calls(*ALL, "Dara") == 0


@both_apps
def test_serving_route_learns_a_repeated_input(tmp_path, app_type):
    app = _serving(app_type(tmp_path))
    assert app.calls("Dara", "Dara", "Dara") == 3
    _version_2_takes_over(app)


@both_apps
def test_input_first_seen_in_shadow_is_learned_once_the_route_serves(tmp_path, app_type):
    app = _shadowing(app_type(tmp_path))
    app.calls("Dara", "Dara", *ALL)
    assert (app.promoted(), len(app.stored())) == (1, 1)
    app.calls("Dara")
    _version_2_takes_over(app)


@both_apps
def test_each_declined_call_adds_one_corpus_row(tmp_path, app_type):
    app = _shadowing(app_type(tmp_path))
    app.calls("Dara")
    assert app.recorded("Dara") == 1
    app.calls("Dara")
    assert app.recorded("Dara") == 2
    app.calls(*ALL)
    assert app.promoted() == 1
    assert [app.recorded(name) for name in ALL] == [3, 3, 3]
    for rows in (3, 4, 5, 6):  # version 2 is built by the first and shadowed by the others
        app.calls("Dara")
        assert app.recorded("Dara") == rows
    assert app.promoted() == 2
    app.calls("Dara")
    assert app.recorded("Dara") == 6


@pytest.mark.parametrize(("gap", "rebuilt"), [(2, False), (4, True), (10, True)])
def test_a_steady_input_among_new_ones_reaches_serving(tmp_path, gap, rebuilt):
    app = _shadowing(App(tmp_path))
    for turn in range(12):
        app.calls(*[f"new {turn} {n // 3}" for n in range(gap)])
        app.calls("Amir")
        if app.promoted() is not None:
            break
    winner = app.promoted()
    assert winner is not None
    assert (winner > 1) is rebuilt
    assert app.outcomes(winner).count("match") >= 3
    assert app.calls("Amir") == 0


def test_matches_of_the_old_lookup_do_not_count_for_the_new_one(tmp_path):
    app = _shadowing(App(tmp_path))
    app.calls("Amir", "Bea", "Dara", "Dara")
    assert len(app.stored()) == 1  # two misses in a row: its window may still complete
    app.calls("Dara")
    assert app.outcomes(1) == ["match"] * 2 + ["miss"] * 3
    assert (app.answers()[1:], app.outcomes(2)) == ([[*ALL, "Dara"]], [])
    app.calls("Amir", "Bea")
    assert app.promoted() is None
    app.calls("Dara")
    assert app.promoted() == 2


def test_learning_never_adds_model_calls_on_a_serving_route(tmp_path, monkeypatch):
    names = ["Dara", "Amir", "Dara", "Eve", "Bea", "Dara", "Eve", "Finn", "Cleo", "Dara"] * 4
    learning = _serving(App(tmp_path / "learning")).calls(*names)
    monkeypatch.setattr("ai_crystallization.advancement.is_outgrown_lookup", lambda *_: False)
    fixed = _serving(App(tmp_path / "fixed")).calls(*names)
    assert fixed == 28  # every call but those of the three inputs version 1 covers
    assert learning < fixed


def test_input_with_disagreeing_answers_stays_with_the_model(tmp_path):
    app = _serving(App(tmp_path))
    app.calls("Dara")
    app.replies["Dara"] = "changed"
    app.calls("Dara", "Dara", "Dara")
    assert len(app.stored()) == 1
    app.calls("Eve", "Eve", "Eve")
    assert app.answers()[1:] == [[*ALL, "Eve"]]
    app.calls("Eve", "Eve", "Eve")
    assert app.promoted() == 2
    assert app.calls("Dara", "Dara", "Dara") == 3
    assert not any("Dara" in names for names in app.answers())


@pytest.mark.parametrize(
    ("start", "table"),
    [(_shadowing, "corpus"), (_serving, "corpus"), (_serving, "candidates")],
)
def test_refused_write_costs_neither_the_answer_nor_the_crystal(tmp_path, start, table):
    app = start(App(tmp_path))
    crystal = app.crystals.get("greet")
    app.refuse_inserts(table)
    assert app.calls("Dara", "Dara", "Dara", "Dara") == 4
    assert app.crystals.get("greet") is crystal
    assert len(app.stored()) == 1
    assert app.recorded("Dara") == (0 if table == "corpus" else 4)

    app.sql("DROP TRIGGER refuse")
    app.calls("Dara", "Dara", "Dara")
    assert app.answers()[1:] == [[*ALL, "Dara"]]


@pytest.mark.parametrize("start", [_shadowing, _serving])
def test_inputs_seen_once_cause_no_rebuild(tmp_path, start):
    app = start(App(tmp_path))
    app.calls(*(f"new {i}" for i in range(8)))
    assert len(app.stored()) == 1


@both_apps
def test_input_recorded_twice_stays_out_of_a_rebuilt_table(tmp_path, app_type):
    app = _serving(app_type(tmp_path))
    assert app.calls("Eve", "Eve", "Finn", "Dara", "Dara") == 5
    assert len(app.stored()) == 1
    app.calls("Dara")
    _version_2_takes_over(app)
    assert app.calls("Finn", "Eve") == 2  # the third recording of Eve builds version 3
    assert app.answers()[2:] == [[*ALL, "Dara", "Eve"]]


def test_waiting_model_written_candidate_does_not_stop_the_table_from_learning(tmp_path):
    app = _serving(App(tmp_path))
    written = StoredCandidate(
        route_key="greet", version=2, identity="written", table=(), source="written by a model"
    )
    StateStore(app.state_path).append_candidate(written)
    app.calls("Dara", "Dara", "Dara")
    assert [(row.version, row.source) for row in app.stored()[:2]] == [
        (1, None),
        (2, "written by a model"),
    ]
    assert app.crystals.get("greet").version == 3
    assert app.answers() == [ALL, [], [*ALL, "Dara"]]
    app.calls("Dara", "Dara", "Dara")
    assert app.promoted() == 3


def test_two_processes_share_one_rebuild(tmp_path):
    app, other = _serving(App(tmp_path)), App(tmp_path)
    assert other.calls(*ALL) == 0
    app.calls("Dara", "Dara", "Dara")
    assert other.crystals.get("greet").version == 1
    other.calls("Dara")
    assert [a.crystals.get("greet").version for a in (app, other)] == [2, 2]
    app.calls("Dara")
    other.calls("Dara")
    app.calls("Dara")
    assert app.promoted() == 2
    assert [a.calls(*ALL, "Dara") for a in (app, other)] == [0, 0]
    assert len(app.stored()) == 2
