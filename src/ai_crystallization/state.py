from __future__ import annotations

import json
import logging
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from math import ceil
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from .announcements import StageCallback, StageCause, StageChange, announce

_log = logging.getLogger(__name__)

STORE_FILE = "state.db"  # the store in the `root` folder of `@crystallize`
_BUSY_TIMEOUT_S = 30.0  # how long to wait for another process's transaction

# The format number of a store, kept in SQLite's `user_version`; 0 there means none was recorded. A
# store with a higher number is refused, and that is all the number decides: `_upgrade` goes by the
# shape of the store. Raising it locks every older version out, so raise it for a change that an
# older version would misread or damage: to a table, a column or a trigger, or a new kind of stored
# candidate, stage word or cause word. The stored kinds count because an older version cannot load
# a promoted candidate of a kind it does not know, and demotes the serving route. Keep the number
# for an addition that every older version reads correctly.
STORE_FORMAT = 1
_LEDGERS = {"shadow": "shadow_ledger", "serving": "serving_ledger"}  # ledger name -> table
_LEDGER_FIELDS = (
    "outcome",
    "diff_fields",
    "failure_kind",
    "crystal",
    "candidate",
    "input_json",
    "live_output_json",
    "candidate_output_json",
)
# The identity in a stored candidate's JSON text; NULL when that is unreadable.
_IDENTITY = "CASE WHEN json_valid(candidate) THEN json_extract(candidate, '$.identity') END"
# 1 for a stored model-written function; 0 for a table, and for unreadable text.
_IS_WRITTEN = (
    "CASE WHEN json_valid(candidate) "
    "THEN json_extract(candidate, '$.source') IS NOT NULL ELSE 0 END"
)

# How many recorded inputs a call reads to build, extend or check a candidate: those recorded last.
RECENT_INPUTS = 200
# How many of the newest stored tables a call reads, next to the newest model-written function and
# the promoted candidate.
RECENT_CANDIDATES = 5
# The most rows read by a call that builds and checks nothing, however long the history is.
ROWS_PER_CALL = 20
# The most rows read by any call with `min_rows` up to RECENT_INPUTS: it reads the recent inputs a
# few times, to score, build and check.
MAX_ROWS_PER_CALL = ROWS_PER_CALL + 10 * RECENT_INPUTS

# The error limits a caller may set above 0. The chance that a rule which is wrong more often than
# its limit comes on is proven to stay below 5% for these only (see tests/test_error_limit.py).
SMALLEST_LIMIT, LARGEST_LIMIT = 0.005, 0.3
DEFAULT_ERROR_LIMIT = 0.05  # wherever a caller passes none
LAST_CHECKS = 20  # the newest comparisons of a rule that is on, which may switch it off
# The most writing calls a route may make until one of its model-written functions comes on.
MAX_TRIES = 5
# How many times as long the looks are, by the cap on writing tries. All tries together are then no
# more likely to switch on a rule that is wrong as often as its limit than one try at the
# unstretched looks (see tests/test_error_limit.py).
_STRETCH = {
    1: Fraction(1),
    2: Fraction("1.2"),
    3: Fraction("1.3"),
    4: Fraction("1.35"),
    5: Fraction("1.4"),
}


def error_limit_looks(error_limit: float, max_tries: int = 1) -> Tuple[Tuple[int, int], ...]:
    """The four looks at an attempt of a model-written function: after so many comparisons, it comes
    on with at most so many differences. Exact: `str` gives the decimal the developer wrote.
    `max_tries`, 1 to 5, is the cap on the route's writing tries: a higher one makes every look
    longer, rounded up, and leaves the allowed differences as they are."""
    if max_tries not in _STRETCH:
        raise ValueError(f"max_tries must be from 1 to {max(_STRETCH)}, not {max_tries!r}")
    share = Fraction(str(error_limit))
    return tuple(
        (ceil(ceil(Fraction(comparisons) / share) * _STRETCH[max_tries]), allowed)
        for comparisons, allowed in (("3.6", 0), ("5.7", 1), ("10.2", 3), ("15.3", 6))
    )


# Adds one ledger row to the attempt of its candidate, if that has one. `marks` holds the first
# comparisons of the attempt while the rule is off, and its last LAST_CHECKS while it is on: "x" for
# a difference, "." for a match. A canary comparison counts only while the rule is on.
_IS_ON = (
    "EXISTS (SELECT 1 FROM routes WHERE route = :route "
    "AND :candidate IN (promoted_candidate, accepted_function))"
)
_ADD_TO_ATTEMPT = f"""UPDATE rule_attempts SET compared = compared + 1,
    differed = differed + (:outcome IN ('diff', 'canary_diff')),
    marks = CASE WHEN {_IS_ON}
        THEN substr(marks || iif(:outcome IN ('diff', 'canary_diff'), 'x', '.'), -{LAST_CHECKS})
        ELSE substr(marks || iif(:outcome = 'diff', 'x', '.'), 1,
            {error_limit_looks(SMALLEST_LIMIT, MAX_TRIES)[-1][0]}) END
    WHERE route = :route AND candidate = :candidate AND (:outcome IN ('match', 'diff')
        OR (:outcome IN ('canary_match', 'canary_diff') AND {_IS_ON}))"""

# The summaries of the record, one row at a time; NEW is the added row. Triggers run these
# statements on each insert, by whatever version of this package, and `_summarize` runs the same
# ones over an older store. The totals come first: they read the input's row in `answers` as it was
# before the added one.
_ADD_TO_CORPUS = (
    "INSERT INTO corpus_totals (route) VALUES (NEW.route) ON CONFLICT DO NOTHING",
    """UPDATE corpus_totals SET total = total + 1,
        (repeated, conflicting, conflicting_rows) = (
            SELECT repeated + coalesce(sum(seen = 1), 0),
                conflicting
                    + coalesce(sum(other_json IS NULL AND output_json <> NEW.output_json), 0),
                conflicting_rows + coalesce(sum(CASE
                    WHEN other_json IS NOT NULL THEN 1
                    WHEN output_json <> NEW.output_json THEN seen + 1
                    ELSE 0 END), 0)
            FROM answers WHERE route = NEW.route AND input_json = NEW.input_json
        ) WHERE route = NEW.route""",
    """INSERT INTO answers (route, input_json, output_json, validated, seen, times, last_id)
        VALUES (NEW.route, NEW.input_json, NEW.output_json, NEW.validated, 1, 1, NEW.id)
        ON CONFLICT (route, input_json) DO UPDATE SET
            seen = seen + 1,
            times = CASE WHEN output_json = excluded.output_json THEN times + 1 ELSE 1 END,
            other_json = CASE WHEN output_json = excluded.output_json
                THEN other_json ELSE output_json END,
            changed_id = CASE WHEN output_json = excluded.output_json
                THEN changed_id ELSE excluded.last_id END,
            output_json = excluded.output_json,
            validated = excluded.validated,
            last_id = excluded.last_id""",
)
_ADD_TO_SHADOW_LEDGER = (
    """UPDATE outcomes SET streak = 0 WHERE route = NEW.route
        AND candidate = coalesce(NEW.candidate, '') AND outcome <> NEW.outcome""",
    """INSERT INTO outcomes (route, candidate, outcome, total, streak)
        VALUES (NEW.route, coalesce(NEW.candidate, ''), NEW.outcome, 1, 1)
        ON CONFLICT (route, candidate, outcome) DO UPDATE SET
            total = total + 1, streak = streak + 1""",
)
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS routes (
        route TEXT PRIMARY KEY,
        stage TEXT NOT NULL DEFAULT '',
        promoted_candidate TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY,
        route TEXT NOT NULL,
        ts TEXT NOT NULL,
        from_stage TEXT NOT NULL,
        to_stage TEXT NOT NULL,
        evidence TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS spent_evidence (
        route TEXT NOT NULL,
        candidate TEXT NOT NULL,
        counts TEXT,
        PRIMARY KEY (route, candidate)
    )""",
    """CREATE TABLE IF NOT EXISTS candidates (
        route TEXT NOT NULL,
        version INTEGER NOT NULL,
        candidate TEXT NOT NULL,
        PRIMARY KEY (route, version)
    )""",
    """CREATE TABLE IF NOT EXISTS corpus (
        id INTEGER PRIMARY KEY,
        route TEXT NOT NULL,
        ts TEXT NOT NULL,
        input_json TEXT NOT NULL,
        output_json TEXT NOT NULL,
        validated INTEGER NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS corpus_route ON corpus (route)",
    "CREATE INDEX IF NOT EXISTS corpus_input ON corpus (route, input_json)",
    "CREATE INDEX IF NOT EXISTS corpus_unvalidated ON corpus (route) WHERE validated = 0",
    """CREATE TABLE IF NOT EXISTS calls (
        id INTEGER PRIMARY KEY,
        route TEXT NOT NULL,
        ts TEXT NOT NULL,
        source TEXT NOT NULL,
        latency_s REAL NOT NULL,
        usage TEXT
    )""",
    *(
        statement
        for table in _LEDGERS.values()
        for statement in (
            f"CREATE TABLE IF NOT EXISTS {table} (id INTEGER PRIMARY KEY, route TEXT NOT NULL, "
            f"ts TEXT NOT NULL, {', '.join(f'{name} TEXT' for name in _LEDGER_FIELDS)})",
            f"CREATE INDEX IF NOT EXISTS {table}_route ON {table} (route)",
        )
    ),
    "CREATE INDEX IF NOT EXISTS history_move ON history (route, from_stage, to_stage)",
    f"CREATE INDEX IF NOT EXISTS candidates_identity ON candidates (route, {_IDENTITY})",
    f"CREATE INDEX IF NOT EXISTS candidates_kind ON candidates (route, {_IS_WRITTEN}, version)",
    # One row per validated input: its newest output, how often it was recorded (`seen`), how often
    # in a row with that output (`times`), the last different output before it, and the corpus ids
    # of its newest row and of its newest change of output.
    """CREATE TABLE IF NOT EXISTS answers (
        route TEXT NOT NULL,
        input_json TEXT NOT NULL,
        output_json TEXT NOT NULL,
        other_json TEXT,
        validated INTEGER NOT NULL,
        seen INTEGER NOT NULL,
        times INTEGER NOT NULL,
        last_id INTEGER NOT NULL,
        changed_id INTEGER,
        PRIMARY KEY (route, input_json)
    )""",
    "CREATE INDEX IF NOT EXISTS answers_recent ON answers (route, last_id)",
    "CREATE INDEX IF NOT EXISTS answers_changed ON answers (route, changed_id)",
    # Validated rows, inputs recorded more than once, inputs with more than one output, and the
    # rows of those.
    """CREATE TABLE IF NOT EXISTS corpus_totals (
        route TEXT PRIMARY KEY,
        total INTEGER NOT NULL DEFAULT 0,
        repeated INTEGER NOT NULL DEFAULT 0,
        conflicting INTEGER NOT NULL DEFAULT 0,
        conflicting_rows INTEGER NOT NULL DEFAULT 0
    )""",
    # Shadow rows per candidate ('' for none) and outcome; `streak` counts those since the
    # candidate's last other outcome.
    """CREATE TABLE IF NOT EXISTS outcomes (
        route TEXT NOT NULL,
        candidate TEXT NOT NULL,
        outcome TEXT NOT NULL,
        total INTEGER NOT NULL,
        streak INTEGER NOT NULL,
        PRIMARY KEY (route, candidate, outcome)
    )""",
    # The current attempt of each model-written function served with an error limit above 0.
    """CREATE TABLE IF NOT EXISTS rule_attempts (
        route TEXT NOT NULL,
        candidate TEXT NOT NULL,
        compared INTEGER NOT NULL DEFAULT 0,
        differed INTEGER NOT NULL DEFAULT 0,
        marks TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (route, candidate)
    )""",
    # The writing calls of each route since one of its model-written functions last came on. A route
    # without a row made none; calls made before this table existed are not counted.
    """CREATE TABLE IF NOT EXISTS writing_tries (
        route TEXT PRIMARY KEY,
        tries INTEGER NOT NULL
    )""",
    # Every writing call of each route; never reset. `earlier_unknown` is 1 for a route recorded
    # before this table existed: it may have made more. A route without a row made none.
    """CREATE TABLE IF NOT EXISTS writing_calls (
        route TEXT PRIMARY KEY,
        total INTEGER NOT NULL,
        earlier_unknown INTEGER NOT NULL DEFAULT 0
    )""",
    # Holds a row while `answers`, `corpus_totals` and `outcomes` agree with the record.
    "CREATE TABLE IF NOT EXISTS summarized (id INTEGER PRIMARY KEY)",
    "CREATE TRIGGER IF NOT EXISTS corpus_added AFTER INSERT ON corpus WHEN NEW.validated <> 0 "
    f"BEGIN {'; '.join(_ADD_TO_CORPUS)}; END",
    "CREATE TRIGGER IF NOT EXISTS shadow_ledger_added AFTER INSERT ON shadow_ledger "
    f"BEGIN {'; '.join(_ADD_TO_SHADOW_LEDGER)}; END",
    *(
        f"CREATE TRIGGER IF NOT EXISTS {table}_{change.lower()} AFTER {change} ON {table} "
        "BEGIN DELETE FROM summarized; END"
        for table in ("corpus", "shadow_ledger")
        for change in ("UPDATE", "DELETE")
    ),
)
# Each statement above starts with CREATE <kind> IF NOT EXISTS <name>.
_SCHEMA_NAMES = frozenset(statement.split()[5] for statement in _SCHEMA)


def parse_rows[Row](
    path: Path,
    table: str,
    rows: Iterable[Tuple[Any, ...]],
    parse: Callable[..., Row],
    unreadable: Optional[Counter[str]] = None,
) -> Iterator[Row]:
    """`parse(id, route, *cells)` of each stored row, whose text comes as bytes. A row that cannot
    be read is skipped, stays in the store and is counted in `unreadable` under its route. The log
    names the skipped rows, never their data."""
    skipped = []
    for row in rows:
        try:
            parsed = parse(*(cell.decode() if isinstance(cell, bytes) else cell for cell in row))
        except (OverflowError, TypeError, ValueError):
            skipped.append(row[0])
            if unreadable is not None:
                unreadable[row[1].decode(errors="replace")] += 1
        else:
            yield parsed
    if skipped:
        _log.warning(
            "%d unreadable rows skipped: %s table %s, first ids %s",
            len(skipped),
            path,
            table,
            skipped[:5],
        )


def _summarize(db: sqlite3.Connection, path: Path) -> None:
    """Make the summaries from all readable rows: once for a store of an earlier version, and again
    after recorded rows were changed or deleted by hand."""

    def example(row_id: int, route: str, given: str, said: str, validated: int) -> Tuple[Any, ...]:
        json.loads(given), json.loads(said)
        if validated != 1:
            raise ValueError("not a flag")
        return row_id, route, given, said, validated

    def comparison(
        row_id: int, route: str, candidate: Optional[str], outcome: Optional[str]
    ) -> Tuple[Any, ...]:
        if outcome is None:
            raise ValueError("no outcome")
        return row_id, route, candidate, outcome

    if db.execute("SELECT 1 FROM summarized").fetchone() is None:  # no other process was first
        for table in ("answers", "corpus_totals", "outcomes"):
            db.execute(f"DELETE FROM {table}")
        db.text_factory = bytes
        for names, table, condition, parse, statements in (
            (
                ("id", "route", "input_json", "output_json", "validated"),
                "corpus",
                "WHERE validated <> 0",
                example,
                _ADD_TO_CORPUS,
            ),
            (
                ("id", "route", "candidate", "outcome"),
                "shadow_ledger",
                "",
                comparison,
                _ADD_TO_SHADOW_LEDGER,
            ),
        ):
            bound = [statement.replace("NEW.", ":") for statement in statements]
            rows = db.execute(f"SELECT {', '.join(names)} FROM {table} {condition} ORDER BY id")
            for row in parse_rows(path, table, rows, parse):
                values = dict(zip(names, row))
                for statement in bound:
                    db.execute(statement, values)
        db.text_factory = str
        db.execute("INSERT INTO summarized VALUES (1)")


# The default marks the rows of earlier versions, also those that one still running adds later.
_HAS_CAUSE = "SELECT 1 FROM pragma_table_info('history') WHERE name = 'cause'"
_ADD_CAUSE = f"ALTER TABLE history ADD COLUMN cause TEXT NOT NULL DEFAULT '{StageCause.UNRECORDED}'"
# NULL in the rows of earlier versions, which did not record it.
_HAS_KIND = "SELECT 1 FROM pragma_table_info('calls') WHERE name = 'crystal_kind'"
_ADD_KIND = "ALTER TABLE calls ADD COLUMN crystal_kind TEXT"
# 1 from a demotion by hand until a promotion by hand. Routes of earlier versions are not held.
_HAS_HELD = "SELECT 1 FROM pragma_table_info('routes') WHERE name = 'held'"
_ADD_HELD = "ALTER TABLE routes ADD COLUMN held INTEGER NOT NULL DEFAULT 0"
# NULL in routes of earlier versions, where a promoted function took the table's place.
_HAS_ACCEPTED = "SELECT 1 FROM pragma_table_info('routes') WHERE name = 'accepted_function'"
_ADD_ACCEPTED = "ALTER TABLE routes ADD COLUMN accepted_function TEXT"
# The limit above 0 a model-written function was last served with; NULL until the next call for
# attempts of earlier versions.
_HAS_LIMIT = "SELECT 1 FROM pragma_table_info('rule_attempts') WHERE name = 'error_limit'"
_ADD_LIMIT = "ALTER TABLE rule_attempts ADD COLUMN error_limit REAL"
_HAS_WRITING_CALLS = "SELECT 1 FROM sqlite_master WHERE name = 'writing_calls'"
_ADD_EARLIER_ROUTES = (
    "INSERT INTO writing_calls (route, total, earlier_unknown) "
    "SELECT found.route, coalesce(tries, 0), 1 FROM (SELECT DISTINCT route FROM corpus) AS found "
    "LEFT JOIN writing_tries ON writing_tries.route = found.route"
)


class StoreTooNew(sqlite3.DatabaseError):
    """The store has a higher format number than this version knows. It is left as it is."""


def _format_number(db: sqlite3.Connection, path: Path) -> int:
    number: int = db.execute("PRAGMA user_version").fetchone()[0]
    if number > STORE_FORMAT:
        raise StoreTooNew(
            f"{path} was written by a newer version of ai-crystallization: it has store format "
            f"{number}, and this version knows formats up to {STORE_FORMAT}"
        )
    return number


def _has_current_shape(db: sqlite3.Connection) -> bool:
    """Would `_upgrade` find nothing to change? It only reads: SQLite 3.55 refuses CREATE TRIGGER IF
    NOT EXISTS on a file it cannot write, even when the trigger is there."""
    names = {name for (name,) in db.execute("SELECT name FROM sqlite_master")}
    return _SCHEMA_NAMES <= names and all(
        db.execute(sql).fetchone()
        for sql in (
            _HAS_CAUSE,
            _HAS_KIND,
            _HAS_HELD,
            _HAS_ACCEPTED,
            _HAS_LIMIT,
            "SELECT 1 FROM summarized",
        )
    )


def _record_format(db: sqlite3.Connection, path: Path) -> None:
    """Number a store that lacks only that. If it cannot be written now, a later open does it."""
    db.execute("PRAGMA busy_timeout = 0")  # not worth a wait
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            _format_number(db, path)  # a newer version may have been first
            db.execute(f"PRAGMA user_version = {STORE_FORMAT}")
    except StoreTooNew:
        raise
    except sqlite3.Error:
        pass
    finally:
        db.execute(f"PRAGMA busy_timeout = {int(_BUSY_TIMEOUT_S * 1000)}")


def _upgrade(db: sqlite3.Connection, path: Path) -> None:
    """Bring a store to this version, or raise StoreTooNew before anything is written. Nothing is
    written when it is there already."""
    number = _format_number(db, path)
    if _has_current_shape(db):
        if number < STORE_FORMAT:
            _record_format(db, path)
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        _format_number(db, path)  # a newer version may have been first
        counts_writing = db.execute(_HAS_WRITING_CALLS).fetchone() is not None
        for statement in _SCHEMA:
            db.execute(statement)
        if not counts_writing:
            db.execute(_ADD_EARLIER_ROUTES)
        if db.execute(_HAS_CAUSE).fetchone() is None:
            db.execute(_ADD_CAUSE)
        if db.execute(_HAS_KIND).fetchone() is None:
            db.execute(_ADD_KIND)
        if db.execute(_HAS_HELD).fetchone() is None:
            db.execute(_ADD_HELD)
        if db.execute(_HAS_ACCEPTED).fetchone() is None:
            db.execute(_ADD_ACCEPTED)
        if db.execute(_HAS_LIMIT).fetchone() is None:
            db.execute(_ADD_LIMIT)
        _summarize(db, path)
        db.execute(f"PRAGMA user_version = {STORE_FORMAT}")


def utc_text(seconds: float) -> str:
    """`seconds` since the epoch as the one time format of the store, always UTC and always the
    same width: 2026-12-23T09:30:00.000000+00:00. Older stores also hold other formats, so read
    a stored time as text and order rows by `id`."""
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="microseconds")


# Keep 'from' as a JSON key; 'from_stage' is the Python-safe field name.
@dataclass
class HistoryRow:
    ts: str
    from_stage: str
    to: str
    evidence: str
    cause: StageCause

    def to_dict(self) -> Dict[str, str]:
        return {
            "ts": self.ts,
            "from": self.from_stage,
            "to": self.to,
            "evidence": self.evidence,
            "cause": self.cause.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HistoryRow":
        return cls(
            ts=data["ts"],
            from_stage=data["from"],
            to=data["to"],
            evidence=data["evidence"],
            cause=StageCause(data["cause"]),
        )


@dataclass
class RouteState:
    route: str
    stage: str
    history: List[HistoryRow] = field(default_factory=list)
    # Crystal.identity that earned SERVING; None when none is promoted.
    promoted_candidate: Optional[str] = None
    # Per candidate identity ("" for none), the ledger row counts its last promotion used up.
    # None: it was promoted before counts were recorded, then demoted.
    spent_evidence: Dict[str, Optional[Dict[str, int]]] = field(default_factory=dict)
    held: bool = False  # demoted by hand, so only a promotion by hand makes it SERVING again
    # Crystal.identity of the model-written function that answers what a promoted table declines,
    # while its own shadow window is clean.
    accepted_function: Optional[str] = None


class StoredCandidate(BaseModel):
    """One built candidate as plain data: its recorded (input, output) JSON pairs, or the
    Python source of a model-written candidate, whose `table` is empty."""

    route_key: str
    version: int = Field(ge=1)
    identity: str  # Crystal.identity when it was built
    table: Tuple[Tuple[str, str], ...]
    source: Optional[str] = None
    # The recorded inputs the model saw; None for a table, or when they were not recorded.
    shown: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class RuleAttempt:
    """The comparisons of a model-written function since it was last switched off."""

    compared: int
    differed: int
    marks: str  # see `_ADD_TO_ATTEMPT`
    error_limit: Optional[float]  # last served with; None when an earlier version counted them


@dataclass(frozen=True)
class RecordedAnswer:
    """What the validated corpus rows of one input say."""

    input_json: str
    output_json: str  # the newest
    other_json: Optional[str]  # the last different output before it; None when there was none
    validated: Any  # as stored, not checked
    times: int  # how often `output_json` was recorded since `other_json`


_ANSWER_SQL = "SELECT input_json, output_json, other_json, validated, times FROM answers"


class StateStore:
    """Route state, built candidates, the corpus, the two ledgers (shadow and serving) and the call
    records in one local SQLite file, which the threads and processes of one machine may share.

    `load` reads a snapshot; it is explicit, never done at import time. The setters change the
    snapshot, and `persist` writes only what they changed, so a stale snapshot cannot undo what
    another process wrote to another route or field. To decide on the stored state and change it
    in one step, do both inside `transaction`.

    A connection lives for one call or one transaction. A store itself is not shared by threads.

    Each history row this store commits is logged once and passed once to `on_stage_change`,
    after the commit (see `announcements.py`). Rows that are loaded or rolled back are not.

    With `only`, a route key, the store is for that route alone and reads a fixed number of rows
    however long the history is: `load` gives that route without its history and its spent evidence
    (see `load_spent` and `has_moved`), and `read_candidates` gives the newest and the promoted one.

    With `read_only`, for reads only, the file is never written: a store of an earlier version is
    upgraded in a copy in memory.

    A store with a higher format number than STORE_FORMAT raises StoreTooNew, unchanged.
    """

    def __init__(
        self,
        path: Path,
        on_stage_change: Optional[StageCallback] = None,
        *,
        only: Optional[str] = None,
        read_only: bool = False,
    ):
        self.path = path
        self._read_only = read_only
        self._only = only
        self._on_stage_change = on_stage_change
        self._unannounced: List[StageChange] = []  # history rows not yet committed
        self._routes: Dict[str, RouteState] = {}
        self._pending: List[Tuple[str, Tuple[Any, ...]]] = []  # changes not yet written
        self._db: Optional[sqlite3.Connection] = None  # set only inside `transaction`

    def _connect(self) -> sqlite3.Connection:
        target = f"{self.path.absolute().as_uri()}?mode=ro" if self._read_only else self.path
        db = sqlite3.connect(
            target, timeout=_BUSY_TIMEOUT_S, isolation_level=None, uri=self._read_only
        )
        try:
            try:
                _upgrade(db, self.path)
            except sqlite3.OperationalError as exc:
                if not self._read_only or exc.sqlite_errorcode != sqlite3.SQLITE_READONLY:
                    raise
                with closing(db) as file:  # of an earlier version
                    db = sqlite3.connect(":memory:", isolation_level=None)
                    file.backup(db)
                _upgrade(db, self.path)
        except BaseException:
            db.close()
            raise
        return db

    @contextmanager
    def _reading(self) -> Iterator[sqlite3.Connection]:
        """The open transaction, or a new connection that sees one snapshot."""
        if self._db is not None:
            yield self._db
            return
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            yield db

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Hold the write lock, load the stored state, and commit all changes made in the block.

        If the block raises, neither the file nor this store is changed. Inside another
        transaction of this store it joins that one. Keep model calls, replays and builds out of
        it: every other writer waits.
        """
        if self._db is not None:
            yield
            return
        routes, pending = self._routes, list(self._pending)
        unannounced = list(self._unannounced)
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            self._db = db
            try:
                if self._pending:
                    self.persist()
                self.load()
                yield
                self.persist()
                db.execute("COMMIT")
            except BaseException:  # closing the connection rolls back
                self._routes, self._pending = routes, pending
                self._unannounced = unannounced
                raise
            finally:
                self._db = None
        committed, self._unannounced = self._unannounced, []
        for change in committed:
            announce(change, self._on_stage_change)

    def load(self) -> None:
        loaded: Dict[str, RouteState] = {}
        if self._only is not None:
            for stage, promoted, held, accepted in self._rows(
                "SELECT stage, promoted_candidate, held, accepted_function "
                "FROM routes WHERE route = ?",
                self._only,
            ):
                loaded[self._only] = RouteState(
                    route=self._only,
                    stage=stage,
                    promoted_candidate=promoted,
                    held=bool(held),
                    accepted_function=accepted,
                )
            self._routes = loaded
            return
        if self.path.exists():
            with self._reading() as db:
                for route, stage, promoted, held, accepted in db.execute(
                    "SELECT route, stage, promoted_candidate, held, accepted_function FROM routes"
                ):
                    loaded[route] = RouteState(
                        route=route,
                        stage=stage,
                        promoted_candidate=promoted,
                        held=bool(held),
                        accepted_function=accepted,
                    )
                for route, ts, left, to, evidence, cause in db.execute(
                    "SELECT route, ts, from_stage, to_stage, evidence, cause "
                    "FROM history ORDER BY id"
                ):
                    loaded[route].history.append(
                        HistoryRow(ts, left, to, evidence, StageCause(cause))
                    )
                for route, candidate, counts in db.execute(
                    "SELECT route, candidate, counts FROM spent_evidence"
                ):
                    loaded[route].spent_evidence[candidate] = (
                        None if counts is None else json.loads(counts)
                    )
        self._routes = loaded

    def load_spent(self, route: str, candidate: str) -> None:
        """Add the spent evidence of one candidate to the snapshot of a store with `only`. Any other
        store has loaded it already."""
        state = self.get_route(route)
        if self._only is None or state is None or candidate in state.spent_evidence:
            return
        for (counts,) in self._rows(
            "SELECT counts FROM spent_evidence WHERE route = ? AND candidate = ?", route, candidate
        ):
            state.spent_evidence[candidate] = None if counts is None else json.loads(counts)

    def spent_candidates(self, route: str) -> List[str]:
        """The candidates with stored spent evidence, at most RECENT_INPUTS of them."""
        rows = self._rows(
            "SELECT candidate FROM spent_evidence WHERE route = ? LIMIT ?", route, RECENT_INPUTS
        )
        return [candidate for (candidate,) in rows]

    def has_moved(self, route: str, from_stage: str, to_stage: str) -> bool:
        """Does the stored history hold this move?"""
        return bool(
            self._rows(
                "SELECT 1 FROM history WHERE route = ? AND from_stage = ? AND to_stage = ? LIMIT 1",
                route,
                from_stage,
                to_stage,
            )
        )

    def _append(self, sql: str, *values: Any) -> None:
        """Commit one inserted row in a short write transaction of its own, or as part of the open
        one. It waits for other writers and loads no route state."""
        if self._db is not None:
            self._db.execute(sql, values)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute(sql, values)

    def _rows(self, sql: str, *values: Any, text: type = str) -> List[Tuple[Any, ...]]:
        """The selected rows; none, and no new file, when there is no store yet. With `text=bytes`,
        text that is not UTF-8 does not fail the whole query."""
        if not self.path.exists():
            return []
        with self._reading() as db:
            db.text_factory = text
            try:
                return db.execute(sql, values).fetchall()
            finally:
                db.text_factory = str

    def append_corpus(
        self, route: str, ts: str, input_json: str, output_json: str, validated: bool
    ) -> None:
        """Durable when this returns, or when the surrounding transaction ends."""
        self._append(
            "INSERT INTO corpus (route, ts, input_json, output_json, validated) "
            "VALUES (?, ?, ?, ?, ?)",
            route,
            ts,
            input_json,
            output_json,
            validated,
        )

    def read_corpus(self, route: str) -> List[Tuple[Any, ...]]:
        """(id, route, ts, input_json, output_json, validated) of the route's rows, in recorded
        order, for `parse_rows`."""
        return self._rows(
            "SELECT id, route, ts, input_json, output_json, validated FROM corpus "
            "WHERE route = ? ORDER BY id",
            route,
            text=bytes,
        )

    def has_unvalidated(self, route: str) -> bool:
        """Does the route have a corpus row that is not validated? On a route that redacts, `serve`
        writes one when redaction changed an answer."""
        return bool(
            self._rows("SELECT 1 FROM corpus WHERE route = ? AND validated = 0 LIMIT 1", route)
        )

    def recorded_answer(self, route: str, input_json: str) -> Optional[RecordedAnswer]:
        """What is recorded for one input, or None when it has no validated row."""
        rows = self._rows(f"{_ANSWER_SQL} WHERE route = ? AND input_json = ?", route, input_json)
        return RecordedAnswer(*rows[0]) if rows else None

    def recent_answers(self, route: str, limit: int = RECENT_INPUTS) -> List[RecordedAnswer]:
        """The `limit` inputs recorded last, newest first."""
        rows = self._rows(
            f"{_ANSWER_SQL} WHERE route = ? ORDER BY last_id DESC LIMIT ?", route, limit
        )
        return [RecordedAnswer(*row) for row in rows]

    def recent_conflicts(self, route: str) -> List[RecordedAnswer]:
        """The RECENT_INPUTS inputs whose output changed last, newest change first."""
        rows = self._rows(
            f"{_ANSWER_SQL} WHERE route = ? AND changed_id IS NOT NULL "
            "ORDER BY changed_id DESC LIMIT ?",
            route,
            RECENT_INPUTS,
        )
        return [RecordedAnswer(*row) for row in rows]

    def corpus_totals(self, route: str) -> Tuple[int, int, int, int]:
        """Over all validated rows: the rows, the inputs recorded more than once, the inputs with
        more than one output, and the rows of those."""
        rows = self._rows(
            "SELECT total, repeated, conflicting, conflicting_rows FROM corpus_totals "
            "WHERE route = ?",
            route,
        )
        if not rows:
            return 0, 0, 0, 0
        total, repeated, conflicting, conflicting_rows = rows[0]
        return total, repeated, conflicting, conflicting_rows

    def outcomes(self, route: str, candidate: Optional[str]) -> Dict[str, Tuple[int, int]]:
        """Per outcome, the shadow rows of `candidate` and how many of them came after its last
        other outcome."""
        rows = self._rows(
            "SELECT outcome, total, streak FROM outcomes WHERE route = ? AND candidate = ?",
            route,
            candidate or "",
        )
        return {outcome: (total, streak) for outcome, total, streak in rows}

    def rule_attempt(self, route: str, candidate: str) -> Optional[RuleAttempt]:
        """None when the comparisons of `candidate` are not counted: it was never served with an
        error limit above 0."""
        rows = self._rows(
            "SELECT compared, differed, marks, error_limit FROM rule_attempts "
            "WHERE route = ? AND candidate = ?",
            route,
            candidate,
        )
        return RuleAttempt(*rows[0]) if rows else None

    def open_attempt(self, route: str, candidate: str, error_limit: float) -> None:
        """Open the attempt, or store the new limit of the one that is open."""
        self._append(
            "INSERT INTO rule_attempts (route, candidate, error_limit) VALUES (?, ?, ?) "
            "ON CONFLICT (route, candidate) DO UPDATE SET error_limit = excluded.error_limit",
            route,
            candidate,
            error_limit,
        )

    def restart_attempt(self, route: str, candidate: str) -> None:
        self._append(
            "UPDATE rule_attempts SET compared = 0, differed = 0, marks = '' "
            "WHERE route = ? AND candidate = ?",
            route,
            candidate,
        )

    def start_checks(self, route: str, candidate: str) -> None:
        """The rule comes on: from now on `marks` holds its last comparisons."""
        self._append(
            "UPDATE rule_attempts SET marks = '' WHERE route = ? AND candidate = ?",
            route,
            candidate,
        )

    def take_try(self, route: str) -> bool:
        """Count one writing call, durably, before it is made. False, and nothing is counted, when
        the route has made MAX_TRIES since a model-written function last came on."""
        with self.transaction():
            if not self.tries_left(route):
                return False
            for table, count in (("writing_tries", "tries"), ("writing_calls", "total")):
                self._append(
                    f"INSERT INTO {table} (route, {count}) VALUES (?, 1) "
                    f"ON CONFLICT (route) DO UPDATE SET {count} = {count} + 1",
                    route,
                )
            return True

    def tries_left(self, route: str) -> int:
        """The writing calls `take_try` still allows the route."""
        rows = self._rows("SELECT tries FROM writing_tries WHERE route = ?", route)
        return MAX_TRIES - (rows[0][0] if rows else 0)

    def writing_calls(self, route: str) -> Tuple[int, bool]:
        """Every writing call counted for the route, and whether earlier ones are unknown."""
        rows = self._rows("SELECT total, earlier_unknown FROM writing_calls WHERE route = ?", route)
        return (rows[0][0], bool(rows[0][1])) if rows else (0, False)

    def model_calls(self, route: str) -> Optional[int]:
        """The route's recorded calls that the model answered; None without any recorded call."""
        rows = self._rows("SELECT sum(source = 'model') FROM calls WHERE route = ?", route)
        return rows[0][0] if rows else None

    def restart_tries(self, route: str) -> None:
        """A model-written function comes on: the route may make MAX_TRIES writing calls again."""
        self._append("DELETE FROM writing_tries WHERE route = ?", route)

    def canary_matches(self, route: str, candidate: str) -> int:
        rows = self._rows(
            "SELECT count(*) FROM serving_ledger "
            "WHERE route = ? AND candidate = ? AND outcome = 'canary_match'",
            route,
            candidate,
        )
        return int(rows[0][0]) if rows else 0

    def compared_candidates(self, route: str) -> List[str]:
        """Every candidate named by the route's shadow rows, sorted."""
        rows = self._rows("SELECT DISTINCT candidate FROM outcomes WHERE route = ?", route)
        return sorted(candidate for (candidate,) in rows if candidate)

    def newest_compared(self, route: str) -> Optional[str]:
        """The candidate on the route's newest shadow row."""
        rows = self._rows(
            "SELECT candidate FROM shadow_ledger WHERE route = ? ORDER BY id DESC LIMIT 1", route
        )
        return rows[0][0] if rows else None

    def append_ledger(self, ledger: str, route: str, ts: str, *fields: Optional[str]) -> None:
        """Add one row to the "shadow" or "serving" ledger; `fields` are the _LEDGER_FIELDS in
        order. The row and its count in `rule_attempts` are stored together. Durable when this
        returns, or when the surrounding transaction ends."""
        columns = ("route", "ts", *_LEDGER_FIELDS)
        insert = (
            f"INSERT INTO {_LEDGERS[ledger]} ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' * len(columns))})"
        )
        row = dict(zip(_LEDGER_FIELDS, fields))
        counted = {"route": route, "candidate": row["candidate"], "outcome": row["outcome"]}
        if self._db is not None:
            self._db.execute(insert, (route, ts, *fields))
            self._db.execute(_ADD_TO_ATTEMPT, counted)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(insert, (route, ts, *fields))
            db.execute(_ADD_TO_ATTEMPT, counted)

    def read_ledger(self, ledger: str, route: Optional[str] = None) -> List[Tuple[Any, ...]]:
        """(id, route, ts, *_LEDGER_FIELDS) of the ledger's rows, of one route or of all, in the
        order they were appended, for `parse_rows`."""
        sql = f"SELECT id, route, ts, {', '.join(_LEDGER_FIELDS)} FROM {_LEDGERS[ledger]}"
        if route is None:
            return self._rows(f"{sql} ORDER BY id", text=bytes)
        return self._rows(f"{sql} WHERE route = ? ORDER BY id", route, text=bytes)

    def append_call(
        self,
        route: str,
        ts: str,
        source: str,
        latency_s: float,
        usage: Optional[str],
        crystal_kind: Optional[str],
    ) -> None:
        """Durable when this returns, or when the surrounding transaction ends."""
        self._append(
            "INSERT INTO calls (route, ts, source, latency_s, usage, crystal_kind) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            route,
            ts,
            source,
            latency_s,
            usage,
            crystal_kind,
        )

    def read_calls(self) -> List[Tuple[Any, ...]]:
        """(id, route, ts, source, latency_s, usage, crystal_kind) of every route's calls, in
        recorded order, for `parse_rows`."""
        return self._rows(
            "SELECT id, route, ts, source, latency_s, usage, crystal_kind FROM calls ORDER BY id",
            text=bytes,
        )

    def append_candidate(self, candidate: StoredCandidate) -> None:
        """Durable when this returns, or when the surrounding transaction ends."""
        with self.transaction(), self._reading() as db:
            db.execute(
                "INSERT INTO candidates (route, version, candidate) VALUES (?, ?, ?)",
                (candidate.route_key, candidate.version, candidate.model_dump_json()),
            )

    def newest_version(self, route: str) -> int:
        """The highest stored candidate version of the route, readable or not; 0 for none."""
        if not self.path.exists():
            return 0
        with self._reading() as db:
            [version] = db.execute(
                "SELECT coalesce(max(version), 0) FROM candidates WHERE route = ?", (route,)
            ).fetchone()
        return version

    def written_between(self, route: str, after: int, before: int) -> int:
        """How many model-written functions are stored with a version between the two."""
        rows = self._rows(
            f"SELECT count(*) FROM candidates WHERE route = ? AND {_IS_WRITTEN} = 1 "
            "AND version > ? AND version < ?",
            route,
            after,
            before,
        )
        return rows[0][0] if rows else 0

    def read_candidates(self, route: str) -> List[StoredCandidate]:
        """The route's stored candidates, oldest first. An unreadable row is logged and
        skipped. A store with `only` reads the RECENT_CANDIDATES newest tables, the newest
        model-written function, the promoted candidate and the accepted function."""
        sql = "SELECT version, candidate FROM candidates WHERE route = ?"
        if self._only is None:
            rows = self._rows(f"{sql} ORDER BY version", route)
        else:
            newest = f"{sql} AND {_IS_WRITTEN} = ? ORDER BY version DESC LIMIT ?"
            rows = self._rows(newest, route, 0, RECENT_CANDIDATES)
            rows += self._rows(newest, route, 1, 1)
            state = self.get_route(route)
            named = () if state is None else (state.promoted_candidate, state.accepted_function)
            for identity in filter(None, named):
                # `+` makes SQLite use the identity index, not walk all versions in order.
                rows += self._rows(
                    f"{sql} AND {_IDENTITY} = ? ORDER BY +version DESC LIMIT 1", route, identity
                )
            rows = sorted(set(rows))
        found = []
        for version, text in rows:
            try:
                found.append(StoredCandidate.model_validate_json(text))
            except ValidationError:
                _log.warning(
                    "unreadable candidate skipped: %s route %r version %d",
                    self.path,
                    route,
                    version,
                )
        return found

    def route_keys(self) -> List[str]:
        """Every route with a stage or a recorded row, sorted."""
        tables = ("routes", "corpus", "calls", *_LEDGERS.values())
        rows = self._rows(" UNION ".join(f"SELECT route FROM {table}" for table in tables))
        return sorted(route for (route,) in rows)

    def get_route(self, route: str) -> Optional[RouteState]:
        return self._routes.get(route)

    def still_in(self, route: str, stage: str) -> bool:
        """Is the route in `stage`? One that is not stored yet is in whatever stage the caller says;
        one stored with an empty stage is in none."""
        state = self.get_route(route)
        return state is None or state.stage == stage

    def _change(self, route: str, sql: str, *values: Any) -> RouteState:
        """Queue one statement for `persist` and return the route's state in memory."""
        self._pending += [
            ("INSERT OR IGNORE INTO routes (route) VALUES (?)", (route,)),
            (sql, values),
        ]
        return self._routes.setdefault(route, RouteState(route=route, stage=""))

    def append_history(self, route: str, row: HistoryRow) -> None:
        self._change(
            route,
            "INSERT INTO history (route, ts, from_stage, to_stage, evidence, cause) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            route,
            row.ts,
            row.from_stage,
            row.to,
            row.evidence,
            row.cause.value,
        ).history.append(row)
        self._unannounced.append(
            StageChange(route, row.from_stage, row.to, row.evidence, row.ts, row.cause)
        )

    def set_stage(self, route: str, stage: str) -> None:
        self._change(
            route, "UPDATE routes SET stage = ? WHERE route = ?", stage, route
        ).stage = stage

    def set_promoted_candidate(self, route: str, identity: Optional[str]) -> None:
        self._change(
            route, "UPDATE routes SET promoted_candidate = ? WHERE route = ?", identity, route
        ).promoted_candidate = identity

    def set_held(self, route: str, held: bool) -> None:
        self._change(route, "UPDATE routes SET held = ? WHERE route = ?", held, route).held = held

    def set_accepted_function(self, route: str, identity: Optional[str]) -> None:
        self._change(
            route, "UPDATE routes SET accepted_function = ? WHERE route = ?", identity, route
        ).accepted_function = identity

    def set_spent_evidence(
        self, route: str, candidate: str, counts: Optional[Dict[str, int]]
    ) -> None:
        self._change(
            route,
            "INSERT OR REPLACE INTO spent_evidence (route, candidate, counts) VALUES (?, ?, ?)",
            route,
            candidate,
            None if counts is None else json.dumps(counts),
        ).spent_evidence[candidate] = counts

    def persist(self) -> None:
        """Write the changes made since the last `persist`, all or none."""
        if self._db is None:
            if self._pending:
                with self.transaction():  # writes them first
                    pass
            return
        for sql, values in self._pending:
            self._db.execute(sql, values)
        self._pending = []
