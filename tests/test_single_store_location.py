"""One store location holds everything `serve()` and `@crystallize` record (hermetic)."""

from __future__ import annotations

import inspect
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

import ai_crystallization
from ai_crystallization import (
    CrystalRegistry,
    Route,
    build_candidate,
    crystallization_report,
    crystallize,
    enter_shadow,
    generate_candidate,
    read_calls,
    read_corpus,
    read_ledger,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.state import StateStore, utc_text

pytestmark = pytest.mark.unit

TIME_COLUMNS = {
    (table, "ts") for table in ("history", "corpus", "calls", "shadow_ledger", "serving_ledger")
}


class Text(BaseModel):
    text: str


ECHO = Route(key="echo", input_schema=Text, output_schema=Text, instructions="Echo.")


def _run(root: Path) -> None:
    """Take one route through `serve()` and one through `@crystallize`, both on the store of
    `root`: 3 recorded calls, 1 shadowed, then 1 crystal answer (canary match) and 1 miss."""
    settings = {"min_rows": 3, "min_window": 1, "canary_rng": lambda: 0.0}
    served, decorated = CrystalRegistry(), CrystalRegistry()

    @crystallize(crystals=decorated, root=root, name="shout", **settings)
    def shout(text: str) -> str:
        return text.upper()

    for text in ("a", "a", "a", "a", "a", "b"):
        answer = serve(
            ECHO,
            Text(text=text),
            state_path=root / "state.db",
            crystals=served,
            live=lambda payload: payload,
            **settings,
        )
        assert answer == Text(text=text)
        assert shout(text) == text.upper()
        wait_for_comparisons()


def test_no_public_call_takes_a_second_store_location():
    location = {
        serve: "state_path",
        crystallize: "root",
        build_candidate: "state_path",
        enter_shadow: "state_path",
        generate_candidate: "state_path",
        crystallization_report: "state_path",
    }
    for call, name in location.items():
        parameters = inspect.signature(call, eval_str=True).parameters
        found = {
            p.name
            for p in parameters.values()
            if "Path" in str(p.annotation)
            or any(word in p.name for word in ("path", "root", "corpus", "ledger"))
        }
        assert found == {name}, call.__name__


def test_serve_and_the_decorator_keep_every_record_in_one_store(tmp_path):
    _run(tmp_path)
    path = tmp_path / "state.db"

    store = StateStore(path)
    store.load()
    for key in ("echo", "shout"):
        assert store.get_route(key).stage == "serving"
        assert len(store.read_candidates(key)) == 1
        assert len(read_corpus(key, path)) == 4  # three recorded calls and the miss
        assert [r.outcome for r in read_ledger(path, route_key=key)] == ["match"]
        assert [r.outcome for r in read_ledger(path, "serving", route_key=key)] == [
            "canary_match",
            "miss",
        ]
    assert Counter((r.route_key, r.source) for r in read_calls(path)) == {
        (key, source): count
        for key in ("echo", "shout")
        for source, count in (("model", 5), ("crystal", 1))
    }

    # SQLite's companion files may be gone after a clean close, so they are allowed, not required.
    files = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert "state.db" in files
    assert files <= {"state.db", "state.db-wal", "state.db-shm", "state.db-journal"}


def _is_time(value: object) -> bool:
    try:
        return isinstance(value, str) and bool(datetime.fromisoformat(value))
    except ValueError:
        return False


def test_every_stored_time_is_utc_text_in_the_one_format(tmp_path):
    _run(tmp_path)
    times: dict[tuple[str, str], list[object]] = {}
    with closing(sqlite3.connect(tmp_path / "state.db")) as db:
        tables = [n for (n,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        for table in tables:
            for column in [row[1] for row in db.execute(f"PRAGMA table_info({table})")]:
                values = [v for (v,) in db.execute(f"SELECT {column} FROM {table}")]
                # Found by name or by content, so a new time column cannot go unnoticed.
                if column == "ts" or any(map(_is_time, values)):
                    times[table, column] = values
    assert set(times) == TIME_COLUMNS
    for where, values in times.items():
        assert values, where
        for value in values:
            assert utc_text(datetime.fromisoformat(value).timestamp()) == value, where


def test_no_source_file_names_a_flat_record_file():
    for source in Path(ai_crystallization.__file__).parent.glob("*.py"):
        assert ".jsonl" not in source.read_text(encoding="utf-8"), source.name
