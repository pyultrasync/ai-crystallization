"""Every answered serve() call leaves one call row: its source and its latency (hermetic)."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CallRow,
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Route,
    Stage,
    TokenUsage,
    crystallization_report,
    crystallize,
    read_calls,
    read_corpus,
    read_ledger,
    render_report,
    serve,
)
from ai_crystallization.calls import append_call
from ai_crystallization.state import StateStore, utc_text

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
LIVE = GreetOut(greeting="live")
CRYSTAL = GreetOut(greeting="crystal")
LIVE_S, CRYSTAL_S = 2.0, 0.5  # exact in binary, so sums compare with ==


def _candidate(payload):
    """Stands in as the identity of test candidates that capture live objects."""


class Harness:
    """A fake timer that only the live function and the crystal move forward."""

    def __init__(self, root) -> None:
        self.root = root
        self.time = 100.0
        self.crystals = CrystalRegistry()
        self.calls_path = root / "state.db"

    def stage(self, stage: Stage, key: str = "greet") -> None:
        store = StateStore(self.root / "state.db")
        store.set_stage(key, stage.value)
        current = self.crystals.get(key)
        store.set_promoted_candidate(key, current and current.identity)
        store.persist()

    def crystal(self, outcome) -> None:
        def impl(payload):
            self.time += CRYSTAL_S
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        self.crystals.register(Crystal(route_key="greet", impl=impl, adapts=_candidate))

    def live(self, payload):
        self.time += LIVE_S
        return LIVE

    def serve(self, live=None):
        return serve(
            ROUTE,
            GreetIn(name="Amir"),
            state_path=self.root / "state.db",
            crystals=self.crystals,
            live=live or self.live,
            now=lambda: 1.0,
            timer=lambda: self.time,
            canary_rng=lambda: 0.99,
        )

    def rows(self) -> list[tuple[float, str, str, float]]:
        return [(r.ts, r.route_key, r.source, r.latency_s) for r in read_calls(self.calls_path)]


@pytest.fixture
def h(tmp_path) -> Harness:
    return Harness(tmp_path)


@pytest.mark.parametrize("stage", [s for s in Stage if s is not Stage.SERVING])
def test_model_served_call_records_the_model_and_its_latency(h, stage):
    h.crystal(CRYSTAL)  # while shadowing it runs, and its time must not be counted
    h.stage(stage)
    assert h.serve() is LIVE
    assert h.rows() == [(1.0, "greet", "model", LIVE_S)]


def test_crystal_served_call_records_the_crystal_and_its_latency(h):
    h.crystal(CRYSTAL)
    h.stage(Stage.SERVING)
    assert h.serve() is CRYSTAL
    assert h.rows() == [(1.0, "greet", "crystal", CRYSTAL_S)]
    assert [row.crystal_kind for row in read_calls(h.calls_path)] == [None]  # registered by hand
    assert read_corpus("greet", h.root / "state.db") == []  # never a scout example
    assert read_ledger(h.root / "state.db") == []  # never promotion evidence


@pytest.mark.parametrize(
    "outcome",
    [CrystalMiss("unknown"), RuntimeError("bug"), None],
    ids=["miss", "raises", "malformed"],
)
def test_fallback_is_one_model_row_covering_the_whole_wait(h, outcome):
    h.crystal(outcome)
    h.stage(Stage.SERVING)
    assert h.serve() is LIVE
    assert h.rows() == [(1.0, "greet", "model", CRYSTAL_S + LIVE_S)]


@pytest.mark.parametrize("stage", list(Stage))
def test_failed_call_raises_unchanged_and_records_no_row(h, stage):
    error = ValueError("provider down")

    def broken(payload):
        raise error

    h.stage(stage)
    with pytest.raises(ValueError) as caught:
        h.serve(live=broken)
    assert caught.value is error
    assert h.rows() == []


def test_unwritable_call_ledger_does_not_lose_the_answer(h, caplog):
    h.stage(Stage.RECORDED)
    with closing(sqlite3.connect(h.calls_path)) as db, db:
        db.execute(
            "CREATE TRIGGER refuse BEFORE INSERT ON calls BEGIN SELECT RAISE(ABORT, 'full'); END"
        )
    assert h.serve() is LIVE
    assert "call row for 'greet' was not written" in caplog.text
    assert h.rows() == []


def test_decorated_function_records_one_row_per_call_by_default(h):
    @crystallize(crystals=h.crystals, root=h.root, name="shout", canary_rng=lambda: 0.99)
    def shout(text: str) -> str:
        return text.upper()

    h.crystals.register(Crystal(route_key="shout", impl=lambda p: p.text.upper()))
    assert shout("a") == "A"
    h.stage(Stage.SERVING, "shout")
    assert shout("b") == "B"
    rows = read_calls(h.root / "state.db")
    assert [(r.route_key, r.source) for r in rows] == [("shout", "model"), ("shout", "crystal")]
    assert all(r.latency_s >= 0 for r in rows)


def test_rows_read_back_equal_in_append_order_from_the_store_alone(tmp_path):
    path = tmp_path / "missing" / "state.db"
    zero = TokenUsage(input_tokens=0, output_tokens=0)
    rows = [  # the clock goes back and ties
        CallRow(ts=1766500000.25, route_key="a", source="model", latency_s=0.1, usage=zero),
        CallRow(ts=1.0, route_key="b", source="crystal", latency_s=0.5, crystal_kind="table"),
        CallRow(ts=1.0, route_key="a", source="crystal", latency_s=0.25),
        CallRow(ts=2.0, route_key="b", source="model", latency_s=2.0),
    ]
    for row in rows:
        append_call(path, row)
    assert read_calls(path) == rows
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]


def test_missing_store_reads_empty_and_creates_nothing(tmp_path):
    assert read_calls(tmp_path / "state.db") == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("stage", list(Stage))
def test_served_call_is_stored_with_utc_text_and_no_call_file(h, stage):
    h.crystal(CRYSTAL)
    h.stage(stage)
    h.serve()
    with closing(sqlite3.connect(h.calls_path)) as db:
        columns = [(row[1], row[2]) for row in db.execute("PRAGMA table_info(calls)")]
        [(ts,)] = db.execute("SELECT ts FROM calls").fetchall()
    assert columns == [
        ("id", "INTEGER"),
        ("route", "TEXT"),
        ("ts", "TEXT"),
        ("source", "TEXT"),
        ("latency_s", "REAL"),
        ("usage", "TEXT"),
        ("crystal_kind", "TEXT"),
    ]
    assert ts == utc_text(1.0) == "1970-01-01T00:00:01.000000+00:00"
    assert [p.name for p in h.root.iterdir()] == ["state.db"]


def test_store_from_before_the_call_table_gains_it_and_keeps_its_state(h):
    h.stage(Stage.SHADOWING)
    with closing(sqlite3.connect(h.calls_path)) as db, db:
        db.execute("DROP TABLE calls")
    assert h.rows() == []
    row = CallRow(ts=1.0, route_key="greet", source="model", latency_s=2.0)
    append_call(h.calls_path, row)
    assert read_calls(h.calls_path) == [row]
    store = StateStore(h.calls_path)
    store.load()
    assert store.get_route("greet").stage == "shadowing"


def test_call_file_of_an_earlier_version_is_neither_read_nor_changed(h):
    line = '{"ts":9.0,"route_key":"greet","source":"crystal","latency_s":9.0}\n'
    old = h.root / "serving-calls.jsonl"
    old.write_text(line)
    h.serve()
    assert h.rows() == [(1.0, "greet", "model", LIVE_S)]
    assert old.read_text() == line


def test_rows_from_before_the_kind_was_recorded_load_and_are_reported_without_one(tmp_path):
    path = tmp_path / "state.db"
    old = [
        CallRow(ts=1.0, route_key="a", source="model", latency_s=2.0),
        CallRow(ts=2.0, route_key="a", source="crystal", latency_s=0.5),
    ]
    for row in old:
        append_call(path, row)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("ALTER TABLE calls DROP COLUMN crystal_kind")
    assert read_calls(path) == old
    report = crystallization_report(state_path=path)
    [figures] = report
    assert (figures.crystal_calls, figures.model_calls, figures.unreadable_rows) == (1, 1, 0)
    assert (figures.table_calls, figures.model_written_calls) == (None, None)
    assert "answers by source" not in render_report(report)
    new = CallRow(
        ts=3.0, route_key="a", source="crystal", latency_s=0.5, crystal_kind="model_written"
    )
    append_call(path, new)
    assert read_calls(path) == [*old, new]
