"""A storage fault does not cost the caller the answer, through serve() and @crystallize
(hermetic). The faults are real SQLite errors, except in the test that patches `load`."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Route,
    Stage,
    build_candidate,
    cli,
    crystallize,
    read_calls,
    read_corpus,
    read_ledger,
    route_status,
    serve,
    state,
    wait_for_comparisons,
)
from ai_crystallization.state import STORE_FORMAT, StateStore, StoreTooNew

pytestmark = pytest.mark.unit


DAMAGED = b"not a database" * 100  # a store file that SQLite cannot read


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route(key="greet", input_schema=GreetIn, output_schema=GreetOut, instructions="Greet.")


def _greet_text(payload: BaseModel) -> str:
    if payload.name == "Bea":
        raise CrystalMiss("not recognized")
    return "hello Amir"


def _greet(payload: BaseModel) -> GreetOut:
    return GreetOut(greeting=_greet_text(payload))


class App:
    """The route `greet` through serve()."""

    candidate = staticmethod(_greet)

    def __init__(self, root: Path) -> None:
        self.path = root / "state.db"
        self.crystals = CrystalRegistry()
        self.model_calls = 0
        self.reply: str | Exception = "hello Amir"  # the live greeting, or what it raises
        self.draw = 0.99  # not sampled by the canary

    def live(self) -> str:
        self.model_calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def call(self, name: str = "Amir") -> str:
        return serve(
            ROUTE,
            GreetIn(name=name),
            state_path=self.path,
            crystals=self.crystals,
            live=lambda _: GreetOut(greeting=self.live()),
            canary_rng=lambda: self.draw,
        ).greeting

    def set_stage(self, value: str, promoted: str | None = None) -> None:
        store = StateStore(self.path)
        store.set_stage("greet", value)
        store.set_promoted_candidate("greet", promoted)
        store.persist()

    def stage(self, value: str) -> None:
        """Put the route in stage `value` with a registered candidate."""
        crystal = self.crystals.register(Crystal(route_key="greet", impl=self.candidate))
        assert crystal.identity is not None
        self.set_stage(value, crystal.identity if value == "serving" else None)

    def stored_stage(self) -> str:
        store = StateStore(self.path)
        store.load()
        return store.get_route("greet").stage

    def refuse(self, *tables: str) -> None:
        """Make every insert into `tables` fail. Call it once the store exists."""
        with closing(sqlite3.connect(self.path)) as db:
            for table in tables:
                db.execute(
                    f"CREATE TRIGGER refuse_{table} BEFORE INSERT ON {table} "
                    "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
                )

    def sources(self) -> list[str]:
        return [row.source for row in read_calls(self.path)]


class DecoratedApp(App):
    """The same route through @crystallize."""

    candidate = staticmethod(_greet_text)

    def __init__(self, root: Path) -> None:
        super().__init__(root)

        @crystallize(crystals=self.crystals, root=root, name="greet", canary_rng=lambda: self.draw)
        def greet(name: str = "Amir") -> str:
            return self.live()

        self.greet = greet

    def call(self, name: str = "Amir") -> str:
        return self.greet(name)


class AsyncApp(DecoratedApp):
    """The same route through @crystallize on an async function."""

    def call(self, name: str = "Amir") -> str:
        @crystallize(crystals=self.crystals, root=self.path.parent, name="greet")
        async def greet(name: str) -> str:
            return self.live()

        return asyncio.run(greet(name))


@pytest.fixture(params=[App, DecoratedApp])
def app(request, tmp_path) -> App:
    return request.param(tmp_path)


def test_failed_corpus_write_keeps_the_answer(app, caplog):
    app.stage("recorded")
    app.refuse("corpus")
    app.reply = "live"
    assert app.call() == "live"
    assert app.model_calls == 1
    assert "corpus row for 'greet' was not written" in caplog.text
    assert "Amir" not in caplog.text
    assert read_corpus("greet", app.path) == []
    assert app.sources() == ["model"]


def test_failed_shadow_write_keeps_the_answer(app, caplog):
    app.stage("shadowing")
    app.refuse("shadow_ledger")
    app.reply = "live"
    assert app.call() == "live"
    assert app.model_calls == 1
    assert "shadow row (diff) for 'greet' was not written" in caplog.text
    assert "Amir" not in caplog.text
    assert read_ledger(app.path) == []
    assert app.stored_stage() == "shadowing"


def test_failed_serving_write_still_calls_the_model_once(app, caplog):
    app.stage("serving")
    app.refuse("serving_ledger")
    app.reply = "live"
    assert app.call("Bea") == "live"
    assert app.model_calls == 1
    assert "serving row (miss) for 'greet' was not written" in caplog.text
    assert "Bea" not in caplog.text
    assert len(read_corpus("greet", app.path)) == 1


def test_failed_canary_match_write_keeps_the_crystal_answer(app, caplog):
    app.stage("serving")
    app.refuse("serving_ledger")
    app.draw = 0.0
    assert app.call() == "hello Amir"
    wait_for_comparisons()
    assert "serving row (canary_match)" in caplog.text
    assert app.stored_stage() == "serving"
    assert app.sources() == ["crystal"]


def test_unreadable_store_leaves_the_call_to_the_model(app, caplog):
    app.stage("serving")
    app.path.write_bytes(DAMAGED)
    app.reply = "live"
    assert app.call() == "live"
    assert app.model_calls == 1
    assert "the state of route 'greet' could not be read" in caplog.text
    assert "Amir" not in caplog.text
    assert app.path.read_bytes() == DAMAGED


@pytest.mark.parametrize("stage", ["polishing", ""])
@pytest.mark.parametrize("kind", [App, DecoratedApp, AsyncApp])
def test_unknown_stage_leaves_the_call_to_the_model(tmp_path, caplog, kind, stage):
    app = kind(tmp_path)
    app.stage(stage)
    app.reply = "live"
    assert app.call() == "live"
    assert app.model_calls == 1
    assert "the state of route 'greet' could not be read" in caplog.text
    assert "Amir" not in caplog.text
    assert app.stored_stage() == stage
    assert app.sources() == ["model"]
    assert read_corpus("greet", app.path) == []
    error = ValueError("live failed")
    app.reply = error
    with pytest.raises(ValueError) as raised:
        app.call()
    assert raised.value is error
    assert app.model_calls == 2


@pytest.mark.parametrize("stage", ["polishing", ""])
def test_stage_that_becomes_unknown_during_a_call_is_left_alone(app, caplog, monkeypatch, stage):
    app.set_stage(stage)
    monkeypatch.setattr("ai_crystallization.dispatch._persisted", lambda *_: (Stage.RECORDED, None))
    app.reply = "live"
    assert app.call() == "live"
    assert app.model_calls == 1
    assert "stored candidates of route 'greet' could not be read" in caplog.text
    assert app.stored_stage() == stage


def test_store_that_fails_after_the_stage_was_read_leaves_the_call_to_the_model(
    app, caplog, monkeypatch
):
    app.set_stage("built")  # no candidate is registered, so the call looks for a stored one
    load, loads = StateStore.load, []

    def failing_load(store: StateStore) -> None:
        loads.append(store)
        if len(loads) > 1:
            raise sqlite3.OperationalError("disk I/O error")
        load(store)

    monkeypatch.setattr(StateStore, "load", failing_load)
    app.reply = "live"
    assert app.call() == "live"
    assert app.model_calls == 1
    assert "stored candidates of route 'greet' could not be read" in caplog.text


def test_lost_canary_diff_still_demotes(app, caplog):
    app.stage("serving")
    app.refuse("shadow_ledger")
    app.draw = 0.0
    app.reply = "changed"
    assert app.call() == "hello Amir"  # the canary only compares
    wait_for_comparisons()
    assert "shadow row (canary_diff)" in caplog.text
    assert app.stored_stage() == "shadowing"


@pytest.mark.parametrize("others", [(), ("corpus", "shadow_ledger", "serving_ledger")])
def test_unsaved_canary_demotion_is_logged(app, caplog, others):
    app.stage("serving")
    app.refuse("history", *others)
    app.draw = 0.0
    app.reply = "changed"
    assert app.call() == "hello Amir"
    wait_for_comparisons()
    assert "canary comparison for 'greet' failed (IntegrityError)" in caplog.text
    assert app.stored_stage() == "serving"


def test_explicit_build_that_cannot_be_stored_still_raises(tmp_path):
    app = App(tmp_path)
    for _ in range(3):
        app.call()
    app.set_stage("scouted")
    app.refuse("candidates")
    with pytest.raises(sqlite3.IntegrityError, match="disk full"):
        build_candidate(ROUTE, state_path=app.path, crystals=app.crystals)
    assert app.crystals.get("greet") is None


@pytest.mark.parametrize("stage", ["recorded", "shadowing", "serving", "retired", "unreadable"])
@pytest.mark.parametrize("kind", [OSError, sqlite3.OperationalError])
def test_model_error_of_a_storage_type_reaches_the_caller_unchanged(app, kind, stage):
    if stage == "unreadable":
        app.stage("serving")
        app.path.write_bytes(DAMAGED)
    else:
        app.stage(stage)
        app.refuse("corpus", "shadow_ledger", "serving_ledger")
    app.reply = error = kind("the model's own error")
    with pytest.raises(kind) as caught:
        app.call("Bea")
    assert caught.value is error
    assert error.__context__ is None
    assert app.model_calls == 1


NEWER = STORE_FORMAT + 1
TRIGGER = "corpus_added"


@pytest.fixture(params=[App, DecoratedApp])
def serving_app(request, tmp_path) -> App:
    app = request.param(tmp_path)
    app.stage("serving")
    return app


@pytest.fixture
def copies(monkeypatch) -> list[str]:
    """The stores opened in memory, which is where a read-only open upgrades a copy."""
    connect, opened = sqlite3.connect, []

    def recording(target, *args, **kwargs):
        if target == ":memory:":
            opened.append(target)
        return connect(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", recording)
    return opened


def _sql(path: Path, *statements: str) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        for statement in statements:
            db.execute(statement)


def _set_number(path: Path, number: int) -> None:
    _sql(path, f"PRAGMA user_version = {number}")


def _number(path: Path) -> int:
    with closing(sqlite3.connect(path)) as db:
        return db.execute("PRAGMA user_version").fetchone()[0]


def _triggers(path: Path) -> set[str]:
    with closing(sqlite3.connect(path)) as db:
        return {
            name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
        }


def _make_newer(path: Path) -> bytes:
    """A newer version dropped a trigger that this one would put back."""
    _sql(path, f"DROP TRIGGER {TRIGGER}")
    _set_number(path, NEWER)
    return path.read_bytes()


def test_newer_store_leaves_the_call_to_the_function_and_is_not_changed(serving_app):
    path = serving_app.path
    before = _make_newer(path)
    serving_app.reply = "live"
    assert serving_app.call() == "live"
    assert serving_app.model_calls == 1
    assert path.read_bytes() == before
    assert TRIGGER not in _triggers(path)
    assert list(path.parent.iterdir()) == [path]


def test_newer_store_fails_readers_writers_and_commands(serving_app, copies, capsys):
    path = serving_app.path
    before = _make_newer(path)
    assert issubclass(StoreTooNew, sqlite3.Error)
    writer = StateStore(path)
    writer.set_stage("greet", "retired")  # only queued until `persist`
    for use in (
        StateStore(path).load,
        writer.persist,
        lambda: read_corpus("greet", path),
        lambda: read_calls(path),
        lambda: route_status(state_path=path),
    ):
        with pytest.raises(StoreTooNew):
            use()
    for command in (["status"], ["report"], ["retire", "greet"]):
        assert cli.main([*command, "--state", str(path)]) == 1
        out, err = capsys.readouterr()
        assert out == ""
        [line] = err.splitlines()
        assert "newer version" in line
    assert copies == []
    assert path.read_bytes() == before


@pytest.mark.parametrize("number", [0, STORE_FORMAT])
def test_store_without_write_permission_still_serves(serving_app, caplog, number):
    path = serving_app.path
    _set_number(path, number)
    before = path.read_bytes()
    path.chmod(0o444)
    if os.access(path, os.W_OK):
        pytest.skip("this user can write to a file without write permission")
    assert serving_app.call() == "hello Amir"
    assert serving_app.model_calls == 0
    assert caplog.messages == ["call row for 'greet' was not written"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("number", [0, STORE_FORMAT])
def test_read_only_open_takes_no_copy_and_writes_nothing(serving_app, copies, number):
    path = serving_app.path
    _set_number(path, number)
    before = path.read_bytes()
    assert [status.route_key for status in route_status(state_path=path)] == ["greet"]
    assert copies == []
    assert path.read_bytes() == before


def test_missing_number_is_recorded_once(serving_app):
    path = serving_app.path
    assert _number(path) == STORE_FORMAT  # a new store
    _set_number(path, 0)
    assert serving_app.stored_stage() == "serving"
    assert _number(path) == STORE_FORMAT
    before = path.read_bytes()
    assert serving_app.stored_stage() == "serving"
    assert path.read_bytes() == before


def test_number_waits_for_a_later_open_while_another_writer_holds_the_store(serving_app, copies):
    path = serving_app.path
    _set_number(path, 0)
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert serving_app.stored_stage() == "serving"
        assert copies == []
        with closing(StateStore(path)._connect()) as db:
            assert db.execute("PRAGMA busy_timeout").fetchone() == (30_000,)
    assert _number(path) == 0
    assert serving_app.stored_stage() == "serving"
    assert _number(path) == STORE_FORMAT


@pytest.mark.parametrize("number", [0, STORE_FORMAT])
def test_older_shape_is_upgraded_whatever_the_number(serving_app, number):
    path = serving_app.path
    triggers = _triggers(path)
    assert TRIGGER in triggers
    _sql(
        path,
        # First, as SQLite refuses the ALTER while a trigger names a missing table.
        *(f"DROP TRIGGER {name}" for name in triggers),
        "DROP TABLE outcomes",
        "DELETE FROM summarized",
        "ALTER TABLE history DROP COLUMN cause",
        "ALTER TABLE routes DROP COLUMN held",
        "ALTER TABLE routes DROP COLUMN accepted_function",
    )
    _set_number(path, number)
    assert serving_app.stored_stage() == "serving"
    assert _triggers(path) == triggers
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM outcomes").fetchone() == (0,)
        assert "cause" in [column[1] for column in db.execute("PRAGMA table_info(history)")]
        assert db.execute("SELECT count(*) FROM summarized").fetchone() == (1,)
        assert db.execute("SELECT held, accepted_function FROM routes").fetchall() == [(0, None)]
    assert _number(path) == STORE_FORMAT


@pytest.mark.parametrize("change", ["DROP TABLE outcomes", "PRAGMA user_version = 0"])
def test_newer_version_that_comes_first_is_not_overwritten(serving_app, monkeypatch, change):
    path = serving_app.path
    _sql(path, change)
    has_current_shape = state._has_current_shape

    def then_newer(db: sqlite3.Connection) -> bool:
        current = has_current_shape(db)
        _make_newer(path)  # another process, between the check and the write
        return current

    monkeypatch.setattr(state, "_has_current_shape", then_newer)
    with pytest.raises(StoreTooNew):
        StateStore(path).load()
    assert _number(path) == NEWER
    assert TRIGGER not in _triggers(path)


def test_every_object_of_a_new_store_is_in_the_shape_check(serving_app):
    with closing(sqlite3.connect(serving_app.path)) as db:
        names = {name for (name,) in db.execute("SELECT name FROM sqlite_master")}
    assert {name for name in names if not name.startswith("sqlite_")} == state._SCHEMA_NAMES


@pytest.mark.parametrize("number", [0, STORE_FORMAT])
def test_open_of_a_current_store_runs_no_schema_statement(serving_app, number):
    path = serving_app.path
    _set_number(path, number)
    statements: list[str] = []
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.set_trace_callback(statements.append)
        state._upgrade(db, path)
    assert statements
    assert [sql for sql in statements if sql.startswith(("CREATE", "ALTER"))] == []
