"""The corpus is rows of the one store file: order, format, upgrade (hermetic)."""

import sqlite3
import time
from contextlib import closing
from datetime import datetime

import pytest

from ai_crystallization import CrystalRegistry, StageCause, crystallize
from ai_crystallization.corpus import CorpusRecorder, CorpusRow, read_corpus
from ai_crystallization.state import HistoryRow, RouteState, StateStore, utc_text

pytestmark = pytest.mark.unit

# The tables as they were before the corpus moved into the store.
OLDER_SCHEMA = """
CREATE TABLE routes (
    route TEXT PRIMARY KEY, stage TEXT NOT NULL DEFAULT '', promoted_candidate TEXT
);
CREATE TABLE history (
    id INTEGER PRIMARY KEY, route TEXT NOT NULL, ts TEXT NOT NULL,
    from_stage TEXT NOT NULL, to_stage TEXT NOT NULL, evidence TEXT NOT NULL
);
CREATE TABLE spent_evidence (
    route TEXT NOT NULL, candidate TEXT NOT NULL, counts TEXT, PRIMARY KEY (route, candidate)
);
CREATE TABLE candidates (
    route TEXT NOT NULL, version INTEGER NOT NULL, candidate TEXT NOT NULL,
    PRIMARY KEY (route, version)
);
INSERT INTO routes (route, stage) VALUES ('r', 'scouted');
INSERT INTO history (route, ts, from_stage, to_stage, evidence)
    VALUES ('r', '1766500000.25', 'recorded', 'scouted', 'e');
"""


def test_append_writes_one_row_that_reads_back_unchanged(tmp_path):
    path = tmp_path / "missing" / "state.db"
    input_json = '{"x": "a\u2028b \\u00e9 é"}'
    CorpusRecorder(path, clock=lambda: "2024-01-01T00:00:00").append(
        "route_a", input_json, '{"y": 2}', True
    )
    assert read_corpus("route_a", path) == [
        CorpusRow(
            ts="2024-01-01T00:00:00",
            route_key="route_a",
            input_json=input_json,
            output_json='{"y": 2}',
            validated=True,
        )
    ]
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]


def test_rows_keep_recorded_order_even_when_the_clock_goes_back(tmp_path):
    times = iter(["3", "1", "2"])
    recorder = CorpusRecorder(tmp_path / "state.db", clock=lambda: next(times))
    for validated in (True, False, True):
        recorder.append("r", "{}", "{}", validated)
    rows = read_corpus("r", tmp_path / "state.db")
    assert [(row.ts, row.validated) for row in rows] == [("3", True), ("1", False), ("2", True)]


def test_read_corpus_missing_store_returns_empty_and_creates_nothing(tmp_path):
    assert read_corpus("route_missing", tmp_path / "state.db") == []
    assert list(tmp_path.iterdir()) == []


def test_store_from_before_the_corpus_table_keeps_its_state(tmp_path):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(OLDER_SCHEMA)

    assert read_corpus("r", path) == []
    CorpusRecorder(path).append("r", "{}", "{}", True)
    assert len(read_corpus("r", path)) == 1

    store = StateStore(path)
    store.load()
    assert store.get_route("r") == RouteState(
        "r",
        "scouted",
        history=[HistoryRow("1766500000.25", "recorded", "scouted", "e", StageCause.UNRECORDED)],
    )


def test_utc_text_is_one_fixed_format():
    assert utc_text(0) == "1970-01-01T00:00:00.000000+00:00"
    assert utc_text(1766500000.25) == "2025-12-23T14:26:40.250000+00:00"


def test_corpus_and_route_state_times_are_utc_in_that_format(tmp_path):
    @crystallize(crystals=CrystalRegistry(), root=tmp_path, name="shout", min_rows=3)
    def shout(text: str) -> str:
        return text.upper()

    assert [shout("a") for _ in range(3)] == ["A"] * 3

    store = StateStore(tmp_path / "state.db")
    store.load()
    history = [row.ts for row in store.get_route("shout").history]
    corpus = [row.ts for row in read_corpus("shout", tmp_path / "state.db")]
    assert (len(history), len(corpus)) == (3, 3)
    for text in history + corpus:
        seconds = datetime.fromisoformat(text).timestamp()
        assert utc_text(seconds) == text
        assert abs(time.time() - seconds) < 60
    assert not (tmp_path / "corpus").exists()
