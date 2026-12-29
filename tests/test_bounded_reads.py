"""The rows a call reads do not grow with the history (hermetic, no timing)."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import CrystalRegistry, Route, StageCause, serve, shadow_window
from ai_crystallization.build import corpus_totals
from ai_crystallization.corpus import read_corpus
from ai_crystallization.lifecycle import candidate_window, misses_in_a_row
from ai_crystallization.scout import score_route
from ai_crystallization.state import (
    MAX_ROWS_PER_CALL,
    RECENT_CANDIDATES,
    RECENT_INPUTS,
    ROWS_PER_CALL,
    HistoryRow,
    StateStore,
    StoredCandidate,
    utc_text,
)

pytestmark = pytest.mark.unit

SHORT, LONG = 2 * RECENT_INPUTS, 20 * RECENT_INPUTS
TS = utc_text(0)
SUMMARIES = ("answers", "corpus_totals", "outcomes")


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route("greet", GreetIn, GreetOut, "Return a greeting.")


def _given(name: str) -> str:
    return GreetIn(name=name).model_dump_json()


def _said(greeting: str) -> str:
    return GreetOut(greeting=greeting).model_dump_json()


class App:
    """One process that serves 'greet'. Another App on the same root is a restart."""

    def __init__(self, root: Path, route: Route = ROUTE) -> None:
        root.mkdir(exist_ok=True)
        self.route = route
        self.path = root / "state.db"
        self.crystals = CrystalRegistry()
        self.model_calls = 0

    def _model(self, *, system: str, prompt: str) -> str:
        self.model_calls += 1
        return _said("hello")

    def call(self, name: str) -> bool:
        """Did the crystal answer?"""
        before = self.model_calls
        answer = serve(
            self.route,
            GreetIn(name=name),
            state_path=self.path,
            crystals=self.crystals,
            model=self._model,
            canary_rng=lambda: 0.99,
            min_window=3,
            min_rows=4,
        )
        assert answer == GreetOut(greeting="hello")
        return self.model_calls == before

    def state(self):
        store = StateStore(self.path)
        store.load()
        return store.get_route(self.route.key)

    def stage(self) -> str | None:
        state = self.state()
        return None if state is None else state.stage

    def stored(self) -> list[StoredCandidate]:
        return StateStore(self.path).read_candidates(self.route.key)

    def record(self, rows: Iterable[tuple[str, str]], shadow: Iterable[tuple] = ()) -> None:
        """Add corpus rows (name, greeting) and shadow rows (outcome, candidate)."""
        store = StateStore(self.path)
        with store.transaction():
            for name, greeting in rows:
                store.append_corpus(self.route.key, TS, _given(name), _said(greeting), True)
            for outcome, candidate in shadow:
                fields = (outcome, "[]", None, None, candidate, None, None, None)
                store.append_ledger("shadow", self.route.key, TS, *fields)

    def sql(self, *statements: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            for statement in statements:
                db.execute(statement)


@pytest.fixture
def metered(monkeypatch) -> Callable[[App, str], tuple[bool, int, int]]:
    """Make one call, and give whether the crystal answered, the rows SQLite returned and the steps
    it took. A scan that returns few rows still takes many steps."""
    connect = StateStore._connect
    rows = steps = 0

    def counted_row(cursor, row):
        nonlocal rows
        rows += 1
        return row

    def counted_step() -> int:
        nonlocal steps
        steps += 1
        return 0

    def metering(store: StateStore) -> sqlite3.Connection:
        db = connect(store)
        db.row_factory = counted_row
        db.set_progress_handler(counted_step, 1)
        return db

    monkeypatch.setattr(StateStore, "_connect", metering)

    def call(app: App, name: str) -> tuple[bool, int, int]:
        nonlocal rows, steps
        rows = steps = 0
        by_crystal = app.call(name)
        assert rows and steps
        return by_crystal, rows, steps

    return call


def _once(n: int) -> list[tuple[str, str]]:
    """Inputs recorded once each, counting down: the newest ones are the same for every `n`."""
    return [(f"old {i}", "hello") for i in reversed(range(n))]


def _shadowing(root: Path) -> App:
    """The call builds version 1, from three identical answers for each name."""
    app = App(root)
    app.record([(name, "hello") for name in ("Amir", "Bea", "Cleo", "Amir", "Bea", "Cleo")])
    app.record([("Amir", "hello"), ("Bea", "hello")])
    assert not app.call("Cleo")
    assert app.stage() == "shadowing"
    return app


def _serving(root: Path) -> App:
    app = _shadowing(root)
    for name in ("Amir", "Bea", "Cleo"):
        assert not app.call(name)
    assert app.stage() == "serving"
    return app


@pytest.mark.parametrize(
    ("route", "stage", "most"),
    [
        (ROUTE, "scouted", MAX_ROWS_PER_CALL),  # accepted, so each call tries to build
        (replace(ROUTE, redact=lambda value: value), None, ROWS_PER_CALL),  # the scout refuses it
    ],
    ids=["plain", "redacting"],
)
def test_unpromoted_route_reads_the_same_for_any_history(tmp_path, metered, route, stage, most):
    names = ["new 0", "new 1", "new 1", *(f"new {i}" for i in range(2, 9)), "old 0", "old 1"]
    seen = {}
    for n in (SHORT, LONG):
        app = App(tmp_path / str(n), route)
        app.record(
            _once(n) + [(f"old {i}", "changed") for i in reversed(range(0, n, 2))],
            [("miss", None)] * n,
        )
        app = App(tmp_path / str(n), route)
        seen[n] = [metered(app, name) for name in names]
        assert (app.stage(), app.stored(), app.model_calls) == (stage, [], len(names))
    assert seen[SHORT] == seen[LONG]
    assert max(rows for _, rows, _ in seen[LONG]) <= most


def test_serving_route_reads_the_same_for_any_history(tmp_path, metered):
    names = ["Amir", "Bea", "new 0", "new 1", "new 2", "Cleo", "Amir"]  # covered and new
    names += ["Dara"] * 6 + ["Eve", "Eve", "Amir", *["Eve"] * 4]  # learned, one by one
    names += ["Dara", "Eve", "Bea", "new 3", "new 4"]
    identities = {}
    seen = {}
    for n in (SHORT, LONG):
        app = _serving(tmp_path / str(n))
        promoted = app.state().promoted_candidate
        app.record(_once(n), [("match", "m.f@older"), ("miss", promoted)] * n)
        store = StateStore(app.path)
        for i in range(n):
            store.append_history(
                "greet", HistoryRow(TS, "shadowing", "shadowing", str(i), StageCause.MANUAL)
            )
        store.persist()
        app = App(tmp_path / str(n))
        seen[n] = [metered(app, name) for name in names]
        assert app.stage() == "serving"
        assert app.state().promoted_candidate == app.stored()[-1].identity != promoted
        assert len(app.stored()) == 3
        identities[n] = [row.identity for row in app.stored()]
    assert identities[SHORT] == identities[LONG]  # else an index lookup may take another step
    assert seen[SHORT] == seen[LONG]
    calls = list(zip(names, seen[LONG]))
    assert max(rows for _, (_, rows, _) in calls) <= MAX_ROWS_PER_CALL
    assert max(rows for _, (by_crystal, rows, _) in calls if by_crystal) <= ROWS_PER_CALL
    assert max(rows for name, (_, rows, _) in calls if name.startswith("new")) <= ROWS_PER_CALL
    assert [by_crystal for _, (by_crystal, _, _) in calls[-5:]] == [True] * 3 + [False] * 2


def test_first_lookup_covers_the_recent_inputs_and_learns_older_ones(tmp_path, metered):
    App(tmp_path).record(_once(LONG) * 3)
    app = App(tmp_path)
    newest, oldest = "old 0", f"old {LONG - 1}"
    _, rows, _ = metered(app, newest)
    assert RECENT_INPUTS <= rows <= MAX_ROWS_PER_CALL
    assert (app.stage(), len(app.stored()[0].table)) == ("shadowing", RECENT_INPUTS)
    for _ in range(3):
        metered(app, newest)
    assert app.stage() == "serving"
    assert app.call(newest)

    calls = [metered(app, oldest) for _ in range(5)]
    assert [by_crystal for by_crystal, _, _ in calls] == [False] * 4 + [True]
    assert max(rows for _, rows, _ in calls) <= MAX_ROWS_PER_CALL
    assert len(app.stored()[1].table) == RECENT_INPUTS + 1  # nothing learned before is lost
    assert app.call(newest)


def test_lookup_that_declines_all_recent_inputs_is_not_refused(tmp_path, caplog):
    app = _shadowing(tmp_path)
    app.record(_once(RECENT_INPUTS + 1))
    app = App(tmp_path)
    for name in ("Amir", "Bea", "Cleo"):
        assert not app.call(name)
    assert app.stage() == "serving"
    assert app.call("Amir")
    assert "is not shadowed" not in caplog.text


def test_recovery_of_a_lost_candidate_is_bounded(tmp_path, metered):
    app = _serving(tmp_path)
    app.record(_once(LONG))
    app.sql("UPDATE candidates SET candidate = replace(candidate, 'hello', 'jello')")
    app = App(tmp_path)
    calls = [metered(app, "Amir") for _ in range(5)]
    assert max(rows for _, rows, _ in calls) <= MAX_ROWS_PER_CALL
    assert calls[-1][0]
    assert [row.to for row in app.state().history[-4:]] == [
        *("scouted", "built", "shadowing", "serving")
    ]


def test_promoted_candidate_is_found_below_many_newer_ones(tmp_path):
    app = _serving(tmp_path)
    [first] = app.stored()
    store = StateStore(app.path)
    for version in range(2, 3 * RECENT_CANDIDATES):
        store.append_candidate(
            first.model_copy(update={"version": version, "identity": f"other {version}"})
        )
    scoped = StateStore(app.path, only="greet")
    scoped.load()
    found = [row.version for row in scoped.read_candidates("greet")]
    assert found == [1, *range(3 * RECENT_CANDIDATES - RECENT_CANDIDATES, 3 * RECENT_CANDIDATES)]
    assert App(tmp_path).call("Amir")


def _dump(path: Path) -> dict[str, list[tuple]]:
    with closing(sqlite3.connect(path)) as db:
        return {t: sorted(db.execute(f"SELECT * FROM {t}"), key=repr) for t in SUMMARIES}


def _mixed(app: App) -> None:
    app.record(
        [
            *[("Amir", "hello"), ("Amir", "changed"), ("Amir", "hello"), ("Amir", "hello")],
            *[("Bea", "hello")] * 3,
            *[("Cleo", "hello"), ("Cleo", "changed"), ("Dara", "hello")],
        ],
        [
            *[("match", "a"), ("miss", "a"), ("miss", "b"), ("miss", "a"), ("diff", "b")],
            *[("miss", None), ("match", "b"), ("candidate_failure", "b"), ("miss", "a")],
        ],
    )
    store = StateStore(app.path)
    store.append_corpus("greet", TS, _given("Bea"), _said("not checked"), False)
    store.append_corpus("other", TS, _given("Bea"), _said("changed"), True)


def test_summaries_of_an_older_store_equal_the_kept_ones(tmp_path):
    app = App(tmp_path)
    _mixed(app)
    kept = _dump(app.path)
    assert dict((row[0], row[1:]) for row in kept["corpus_totals"]) == {
        "greet": (10, 3, 2, 6),
        "other": (1, 0, 0, 0),
    }
    amir = StateStore(app.path).recorded_answer("greet", _given("Amir"))
    assert (amir.output_json, amir.other_json, amir.times) == (_said("hello"), _said("changed"), 2)
    assert misses_in_a_row(app.path, "greet", "a") == 3
    assert misses_in_a_row(app.path, "greet", "b") == 0

    with closing(sqlite3.connect(app.path)) as db:
        triggers = [n for (n,) in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")]
    assert len(triggers) == 6
    app.sql(
        *(f"DROP TRIGGER {name}" for name in triggers),
        *(f"DROP TABLE {name}" for name in (*SUMMARIES, "summarized")),
    )
    StateStore(app.path).read_corpus("greet")
    assert _dump(app.path) == kept


def test_rows_deleted_by_hand_leave_the_figures(tmp_path):
    app = App(tmp_path)
    _mixed(app)
    window = candidate_window(app.path, "greet", "b")
    assert (window.total, window.matches, window.diffs, window.failures) == (4, 1, 2, 1)
    app.sql(
        "DELETE FROM corpus WHERE output_json LIKE '%changed%'",
        "DELETE FROM shadow_ledger WHERE outcome IN ('diff', 'candidate_failure')",
    )
    assert StateStore(app.path).corpus_totals("greet") == (8, 2, 0, 0)
    window = candidate_window(app.path, "greet", "b")
    assert (window.total, window.matches, window.diffs, window.misses) == (2, 1, 0, 1)
    newest = shadow_window(app.path, "greet")
    assert (newest.candidate, newest.total, newest.misses) == ("a", 4, 3)


@pytest.mark.parametrize(
    ("names", "verdict"),
    [
        ("A B", "rejected"),
        ("A B C D", "unmeasured"),
        ("A B A C B", "accepted"),
        ("A B A a C B B", "rejected"),
    ],
)
def test_stored_totals_score_as_the_rows_do(tmp_path, names, verdict):
    app = App(tmp_path)
    app.record((name.upper(), "changed" if name.islower() else "hello") for name in names.split())
    totals = corpus_totals(ROUTE, StateStore(app.path, only="greet"), min_rows=4)
    score = score_route(totals, "greet", min_rows=4)
    assert score == score_route(read_corpus("greet", app.path), "greet", min_rows=4)
    assert score.verdict == verdict
