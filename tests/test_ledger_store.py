"""The shadow and serving ledgers are tables of the one store file (hermetic)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Route,
    Stage,
    read_ledger,
    serve,
)
from ai_crystallization.shadow import ShadowRow, append_row
from ai_crystallization.state import StateStore, utc_text

pytestmark = pytest.mark.unit

OTHER = {"shadow": "serving", "serving": "shadow"}
TABLES = {"shadow": "shadow_ledger", "serving": "serving_ledger"}
both = pytest.mark.parametrize("ledger", list(OTHER))


class Text(BaseModel):
    text: str


ROUTE = Route(key="echo", input_schema=Text, output_schema=Text, instructions="Echo.")


def _declines(payload: Text) -> Text:
    raise CrystalMiss("unknown")


def _serve_at_both_stages(root: Path) -> None:
    """One call while SHADOWING, then one while SERVING, with a crystal that declines both."""
    crystals = CrystalRegistry()
    crystal = crystals.register(Crystal(route_key="echo", impl=_declines))
    for stage in (Stage.SHADOWING, Stage.SERVING):
        store = StateStore(root / "state.db")
        store.set_stage("echo", stage.value)
        store.set_promoted_candidate("echo", crystal.identity)
        store.persist()
        answer = serve(
            ROUTE,
            Text(text="a"),
            state_path=root / "state.db",
            crystals=crystals,
            live=lambda payload: payload,
        )
        assert answer == Text(text="a")


def _outcomes(root: Path) -> dict[str, list[str]]:
    return {name: [r.outcome for r in read_ledger(root / "state.db", name)] for name in OTHER}


@both
def test_rows_read_back_equal_from_their_own_ledger(tmp_path, ledger):
    path = tmp_path / "missing" / "state.db"
    full = ShadowRow(
        ts=1766500000.25,
        route_key="a",
        outcome="candidate_failure",
        diff_fields=["x", "é"],
        failure_kind="malformed",
        crystal="m.f",
        candidate="m.f@abc",
        input_json='{"x": "a b"}',
        live_output_json='{"y": 1}',
        candidate_output_json='{"y": 2}',
    )
    bare = ShadowRow(2.0, "b", "miss", [])
    append_row(path, full, ledger)
    append_row(path, bare, ledger)

    assert read_ledger(path, ledger) == [full, bare]
    assert read_ledger(path, ledger, route_key="a") == [full]
    assert read_ledger(path, ledger, route_key="A") == []
    assert read_ledger(path, OTHER[ledger]) == []
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]


@both
def test_rows_keep_append_order_when_the_clock_goes_back_or_ties(tmp_path, ledger):
    path = tmp_path / "state.db"
    rows = [ShadowRow(ts, "r", "diff", [str(i)]) for i, ts in enumerate((3.0, 1.0, 1.0, 2.0))]
    for row in rows:
        append_row(path, row, ledger)
    assert read_ledger(path, ledger) == rows
    assert read_ledger(path, ledger, route_key="r") == rows


@both
def test_missing_store_reads_empty_and_creates_nothing(tmp_path, ledger):
    assert read_ledger(tmp_path / "state.db", ledger) == []
    assert list(tmp_path.iterdir()) == []


def test_serve_writes_one_row_to_each_ledger_and_no_ledger_file(tmp_path):
    _serve_at_both_stages(tmp_path)
    assert _outcomes(tmp_path) == {"shadow": ["miss"], "serving": ["miss"]}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.db"]


@both
def test_ledger_times_are_utc_text_in_the_format_of_the_store(tmp_path, ledger):
    _serve_at_both_stages(tmp_path)
    with closing(sqlite3.connect(tmp_path / "state.db")) as db:
        columns = {row[1]: row[2] for row in db.execute(f"PRAGMA table_info({TABLES[ledger]})")}
        [(text,)] = db.execute(f"SELECT ts FROM {TABLES[ledger]}").fetchall()
    assert columns.pop("id") == "INTEGER"
    names = (  # ts is the only time column
        "route ts outcome diff_fields failure_kind crystal candidate "
        "input_json live_output_json candidate_output_json"
    )
    assert columns == dict.fromkeys(names.split(), "TEXT")
    assert utc_text(datetime.fromisoformat(text).timestamp()) == text


def test_store_from_before_the_ledger_tables_gains_them_and_keeps_its_state(tmp_path):
    path = tmp_path / "state.db"
    store = StateStore(path)
    store.set_stage("r", "shadowing")
    store.persist()
    with closing(sqlite3.connect(path)) as db, db:
        for table in TABLES.values():
            db.execute(f"DROP TABLE {table}")

    row = ShadowRow(1.0, "r", "match", [])
    for ledger in OTHER:
        assert read_ledger(path, ledger) == []
        append_row(path, row, ledger)
        assert read_ledger(path, ledger) == [row]
    store = StateStore(path)
    store.load()
    assert store.get_route("r").stage == "shadowing"


def test_ledger_files_of_earlier_versions_are_neither_read_nor_changed(tmp_path):
    line = '{"ts": 1.0, "route_key": "echo", "outcome": "diff", "diff_fields": ["text"]}\n'
    files = [tmp_path / "shadow.jsonl", tmp_path / "serving.jsonl"]
    for file in files:
        file.write_text(line)
    _serve_at_both_stages(tmp_path)
    assert _outcomes(tmp_path) == {"shadow": ["miss"], "serving": ["miss"]}
    assert [file.read_text() for file in files] == [line, line]
