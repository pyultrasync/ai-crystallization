"""A stored row that cannot be read costs only itself, and is counted (hermetic)."""

from __future__ import annotations

import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest

from ai_crystallization import (
    CallRow,
    CorpusRecorder,
    CrystalRegistry,
    ShadowRow,
    crystallization_report,
    crystallize,
    read_calls,
    read_corpus,
    read_ledger,
    render_report,
)
from ai_crystallization.calls import append_call
from ai_crystallization.shadow import append_row
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit

NOT_UTF8 = "CAST(X'ff' AS TEXT)"  # sqlite3 cannot decode this text
DAMAGE = [
    ("calls", "usage", "'{\"secr'"),
    ("calls", "ts", "'secret'"),
    ("calls", "source", "'secret'"),
    ("calls", "source", NOT_UTF8),
    ("corpus", "output_json", "'\"secr'"),
    ("corpus", "input_json", NOT_UTF8),
    ("corpus", "validated", "'secret'"),
    ("shadow_ledger", "diff_fields", "'[secr'"),
    ("shadow_ledger", "diff_fields", "NULL"),
    ("shadow_ledger", "ts", "'secret'"),
    ("shadow_ledger", "outcome", "NULL"),
    ("shadow_ledger", "candidate", NOT_UTF8),
    ("serving_ledger", "diff_fields", "'[secr'"),
]


def _sql(path: Path, statement: str) -> list[tuple]:
    with closing(sqlite3.connect(path)) as db, db:
        return db.execute(statement).fetchall()


def _fill(path: Path, table: str) -> None:
    """Five rows of route 'r', told apart by their time."""
    for i in range(1, 6):
        if table == "calls":
            append_call(path, CallRow(ts=i, route_key="r", source="model", latency_s=i))
        elif table == "corpus":
            CorpusRecorder(path, clock=lambda: str(i)).append("r", "1", "2", True)
        else:
            row = ShadowRow(float(i), "r", "match", [], candidate="c")
            append_row(path, row, "shadow" if table == "shadow_ledger" else "serving")


def _read(path: Path, table: str, unreadable: Counter[str] | None = None) -> list:
    if table == "calls":
        return read_calls(path, unreadable=unreadable)
    if table == "corpus":
        return read_corpus("r", path, unreadable=unreadable)
    ledger = "shadow" if table == "shadow_ledger" else "serving"
    return read_ledger(path, ledger, unreadable=unreadable)


@pytest.mark.parametrize("ids", [(), (3,), (1, 3, 4)], ids=["none", "one", "several"])
@pytest.mark.parametrize(("table", "column", "value"), DAMAGE)
def test_reader_skips_and_counts_only_the_unreadable_rows(
    tmp_path, caplog, table, column, value, ids
):
    path = tmp_path / "state.db"
    _fill(path, table)
    rows = _read(path, table)
    assert len(rows) == 5
    for i in ids:
        _sql(path, f"UPDATE {table} SET {column} = {value} WHERE id = {i}")

    unreadable: Counter[str] = Counter()
    expected = [row for i, row in enumerate(rows, 1) if i not in ids]
    assert _read(path, table, unreadable) == expected
    assert _read(path, table) == expected
    assert unreadable["r"] == unreadable.total() == len(ids)
    assert ("unreadable rows skipped" in caplog.text) == bool(ids)
    assert "secr" not in caplog.text
    damaged = f"SELECT count(*) FROM {table} WHERE {column} IS {value}"
    assert not ids or _sql(path, damaged) == [(len(ids),)]  # still stored as it was


@pytest.mark.parametrize("table", ["calls", "corpus", "shadow_ledger"])
def test_failure_of_the_whole_store_is_raised_and_not_counted(tmp_path, table):
    path = tmp_path / "state.db"
    path.write_bytes(b"not a database" * 100)
    unreadable: Counter[str] = Counter()
    with pytest.raises(sqlite3.DatabaseError):
        _read(path, table, unreadable)
    assert not unreadable


@pytest.mark.parametrize(
    ("column", "value"), [(column, value) for table, column, value in DAMAGE if table == "corpus"]
)
def test_route_advances_on_the_readable_rows_only(tmp_path, caplog, column, value):
    path = tmp_path / "state.db"

    @crystallize(crystals=CrystalRegistry(), root=tmp_path, name="shout", min_rows=3)
    def shout(text: str) -> str:
        return text.upper()

    def stage() -> str | None:
        store = StateStore(path)
        store.load()
        state = store.get_route("shout")
        return None if state is None else state.stage

    shout("a")
    shout("a")
    _sql(path, f"UPDATE corpus SET {column} = {value} WHERE id = 1")
    shout("a")
    assert stage() is None  # three rows, of which two count
    shout("a")
    assert stage() == "shadowing"
    assert "1 unreadable rows skipped" in caplog.text
    assert "secr" not in caplog.text

    report = crystallization_report(state_path=path)
    assert [(r.route_key, r.model_calls, r.unreadable_rows) for r in report] == [("shout", 4, 1)]
    assert render_report(report).splitlines()[-1] == "unreadable rows skipped: shout 1"
    assert _sql(path, f"SELECT id FROM corpus WHERE {column} IS {value}") == [(1,)]


def test_report_adds_up_the_unreadable_rows_of_each_route(tmp_path):
    path = tmp_path / "state.db"
    for table in ("calls", "corpus", "shadow_ledger"):
        _fill(path, table)
    append_call(path, CallRow(ts=1, route_key="other", source="model", latency_s=1))
    [other, row] = crystallization_report(state_path=path)
    assert (other.unreadable_rows, row.unreadable_rows) == (0, 0)
    assert "unreadable" not in render_report([other, row])

    _sql(path, "UPDATE calls SET ts = 'x' WHERE id IN (1, 6)")
    _sql(path, "UPDATE corpus SET output_json = '{' WHERE id = 2")
    _sql(path, "UPDATE shadow_ledger SET diff_fields = '[' WHERE id IN (3, 4)")
    [other, row] = crystallization_report(state_path=path)
    assert (other.route_key, other.model_calls, other.unreadable_rows) == ("other", None, 1)
    assert (row.route_key, row.model_calls, row.unreadable_rows) == ("r", 4, 4)
    assert render_report([other, row]).endswith("\nunreadable rows skipped: other 1, r 4")
