"""The shadow agent — compare-only crystallization evidence.

The live model result is ALWAYS what the caller receives; the crystal runs
alongside and a typed diff row lands in the shadow ledger, a table of the
SQLite store. Four outcomes per call: match, diff (field-level), miss
(CrystalMiss — the crystal honestly declined), or candidate_failure
(the crystal raised or answered with the wrong type — never the caller's
problem). Ledger rows are the promotion evidence; nothing else is.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel

from .agent import ModelCallable, serve_route
from .crystal import CrystalMiss, CrystalRegistry
from .routes import Route
from .state import StateStore, parse_rows, utc_text

_log = logging.getLogger(__name__)

Ledger = Literal["shadow", "serving"]


@dataclass(frozen=True)
class ShadowRow:
    ts: float
    route_key: str
    outcome: Literal["match", "diff", "miss", "canary_match", "canary_diff", "candidate_failure"]
    diff_fields: list[str]  # field names whose values differed (outcome == "diff")
    # set only when outcome == "candidate_failure"
    failure_kind: Literal["raised", "malformed"] | None = None
    crystal: str | None = None  # crystal_id of the failed crystal; serving ledger only
    candidate: str | None = None  # Crystal.identity of the compared crystal; shadow, canary rows
    # What went in and what each side answered, as JSON text. None means not recorded: an older
    # row, no answer, or a value with no JSON form. Shadow and canary rows only.
    input_json: str | None = None
    live_output_json: str | None = None
    candidate_output_json: str | None = None

    def to_json(self) -> str:
        d = {
            "ts": self.ts,
            "route_key": self.route_key,
            "outcome": self.outcome,
            "diff_fields": self.diff_fields,
        }
        if self.failure_kind is not None:
            d["failure_kind"] = self.failure_kind
        if self.crystal is not None:
            d["crystal"] = self.crystal
        if self.candidate is not None:
            d["candidate"] = self.candidate
        if self.input_json is not None:
            d["input_json"] = self.input_json
        if self.live_output_json is not None:
            d["live_output_json"] = self.live_output_json
        if self.candidate_output_json is not None:
            d["candidate_output_json"] = self.candidate_output_json
        return json.dumps(d)


def _recorded_json(value: object) -> str | None:
    """`value` as JSON text, or None when it is None or has no JSON form. Never raises: a value
    that cannot be recorded must not cost the caller the answer."""
    if value is None:
        return None
    try:
        return value.model_dump_json() if isinstance(value, BaseModel) else json.dumps(value)
    except Exception:
        return None


def append_row(ledger_path: Path, row: ShadowRow, ledger: Ledger = "shadow") -> None:
    """Commit one row to a ledger of the store file `ledger_path`, the `state_path` of `serve()`."""
    StateStore(ledger_path).append_ledger(
        ledger,
        row.route_key,
        utc_text(row.ts),
        row.outcome,
        json.dumps(row.diff_fields),
        row.failure_kind,
        row.crystal,
        row.candidate,
        row.input_json,
        row.live_output_json,
        row.candidate_output_json,
    )


def append_row_or_log(ledger_path: Path, row: ShadowRow, ledger: Ledger = "shadow") -> None:
    """`append_row`, but a storage fault is logged: a lost row must not cost the caller the
    answer."""
    try:
        append_row(ledger_path, row, ledger)
    except (OSError, sqlite3.Error):
        _log.exception("%s row (%s) for %r was not written", ledger, row.outcome, row.route_key)


def _same_types(a: object, b: object) -> bool:
    """For two values that are already equal: are their types the same at every depth?"""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        keys = {k: k for k in b}
        return all(_same_types(k, keys[k]) and _same_types(v, b[k]) for k, v in a.items())
    if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        items = {x: x for x in b}
        return all(_same_types(x, items[x]) for x in a)
    if isinstance(a, (list, tuple, deque)) and isinstance(b, (list, tuple, deque)):
        return all(map(_same_types, a, b))
    return True


def _compare(live: BaseModel, candidate: BaseModel) -> list[str]:
    """Names of the fields that differ in value, or in type at any depth (1 is not 1.0)."""
    a, b = live.model_dump(), candidate.model_dump()
    return sorted(
        k
        for k in a.keys() | b.keys()
        if a.get(k) != b.get(k) or not _same_types(a.get(k), b.get(k))
    )


def serve_with_shadow(
    route: Route,
    payload: BaseModel,
    crystals: CrystalRegistry,
    ledger_path: Path,
    *,
    model: ModelCallable | None = None,
    live_fn: Callable[[BaseModel], BaseModel] | None = None,
    now: Callable[[], float] = time.time,
) -> BaseModel:
    """Serve via `live_fn` when given, else the model (returned unchanged), and
    shadow-compare the crystal, appending exactly one typed row to the ledger. A crystal
    that raises or returns a wrong-typed answer becomes a candidate_failure row.
    `ledger_path` is the store file, the `state_path` of `serve()`.
    A row that cannot be written is logged.
    A route that redacts raises ValueError, because only `serve()` redacts."""
    if route.redact is not None:
        raise ValueError(f"route {route.key!r} redacts: call serve(), which stores redacted rows")
    live = live_fn(payload) if live_fn is not None else serve_route(route, payload, model=model)
    crystal = crystals.get(route.key)  # read once, so the row names the candidate that ran
    # Taken before the candidate runs, so nothing it does can change them.
    evidence = {
        "candidate": None if crystal is None else crystal.identity,
        "input_json": _recorded_json(payload),
        "live_output_json": _recorded_json(live),
    }
    try:
        if crystal is None:
            raise CrystalMiss(f"no crystal for route {route.key!r}")
        candidate = crystal.impl(payload)
    except CrystalMiss:
        row = ShadowRow(now(), route.key, "miss", [], None, **evidence)
    except Exception:
        row = ShadowRow(now(), route.key, "candidate_failure", [], "raised", **evidence)
    else:
        try:
            well_typed = isinstance(candidate, route.output_schema)
            diff = _compare(live, candidate) if well_typed else []
        except Exception:
            well_typed, diff = False, []
        evidence["candidate_output_json"] = _recorded_json(candidate)
        if not well_typed:
            row = ShadowRow(now(), route.key, "candidate_failure", [], "malformed", **evidence)
        else:
            outcome: Literal["match", "diff"] = "diff" if diff else "match"
            row = ShadowRow(now(), route.key, outcome, diff, None, **evidence)
    append_row_or_log(ledger_path, row)
    return live


def read_ledger(
    ledger_path: Path,
    ledger: Ledger = "shadow",
    *,
    route_key: str | None = None,
    unreadable: Counter[str] | None = None,
) -> list[ShadowRow]:
    """The rows of one ledger in the store file `ledger_path`, in the order they were appended:
    those of `route_key`, or of every route. A row that cannot be read is logged and skipped; pass a
    `Counter` as `unreadable` to get the number of those by route. Ledger files of earlier versions
    are not read."""

    def stored_row(_id: int, key: str, ts: str, outcome: Any, diff: str, *rest: Any) -> ShadowRow:
        diff_fields = json.loads(diff)
        if outcome is None or not isinstance(diff_fields, list):
            raise ValueError("not a ledger row")
        return ShadowRow(datetime.fromisoformat(ts).timestamp(), key, outcome, diff_fields, *rest)

    rows = StateStore(ledger_path, read_only=True).read_ledger(ledger, route_key)
    return list(parse_rows(ledger_path, f"{ledger}_ledger", rows, stored_row, unreadable))
