"""The call ledger: one row per answered serve() call, saying who answered and how fast.

Rows live in their own table of the store file, the `state_path` of `serve()`. They are
measurements, not corpus examples or promotion evidence, so scout and shadow_window never read
them.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from .state import StateStore, parse_rows, utc_text

_log = logging.getLogger(__name__)


class TokenUsage(BaseModel):
    """Token counts exactly as the provider reported them."""

    input_tokens: int
    output_tokens: int


class CallRow(BaseModel):
    ts: float
    route_key: str
    source: Literal["model", "crystal"]  # whichever produced the answer the caller got
    latency_s: float
    # Summed over the model calls behind the answer; None when none of them reported usage.
    usage: TokenUsage | None = None
    # Which built candidate answered: the table of recorded inputs or a model-written function. None
    # for the model, for a candidate registered by hand and in rows of earlier versions.
    crystal_kind: Literal["table", "model_written"] | None = None


# The usage list of the live function running in this context; None outside one.
_reported: ContextVar[list[TokenUsage] | None] = ContextVar("reported_usage", default=None)


@contextmanager
def collect_usage(reported: list[TokenUsage]) -> Iterator[None]:
    """Send what `report_usage` is given inside the block to `reported`, and nowhere else."""
    token = _reported.set(reported)
    try:
        yield
    finally:
        _reported.reset(token)


def report_usage(*, input_tokens: int, output_tokens: int) -> None:
    """Record the token counts of your own model call on the row of the call in progress.

    Call it inside a function decorated with `@crystallize`, once per model call: the counts are
    summed. Outside such a call it does nothing. It never raises: counts that are not whole
    numbers are logged and left out. A thread you start yourself reports only if it runs in a
    copy of the function's context, as `asyncio.to_thread` does.
    """
    reported = _reported.get()
    if reported is None:
        return
    try:
        usage = TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
    except ValidationError:  # a lost measurement must not cost the caller the answer
        _log.warning("reported token usage was not recorded", exc_info=True)
        return
    reported.append(usage)


def append_call(store_path: Path, row: CallRow) -> None:
    """Commit one row to the store file `store_path`, the `state_path` of `serve()`."""
    StateStore(store_path).append_call(
        row.route_key,
        utc_text(row.ts),
        row.source,
        row.latency_s,
        None if row.usage is None else row.usage.model_dump_json(),
        row.crystal_kind,
    )


def read_calls(store_path: Path, *, unreadable: Counter[str] | None = None) -> list[CallRow]:
    """Every route's rows in the store file `store_path`, in the order they were appended. A row
    that cannot be read is logged and skipped; pass a `Counter` as `unreadable` to get the number of
    those by route. Call files of earlier versions are not read."""

    def stored_row(
        _id: int,
        route: str,
        ts: str,
        source: Literal["model", "crystal"],
        latency_s: float,
        usage: str | None,
        crystal_kind: Literal["table", "model_written"] | None,
    ) -> CallRow:
        return CallRow(
            ts=datetime.fromisoformat(ts).timestamp(),
            route_key=route,
            source=source,
            latency_s=latency_s,
            usage=None if usage is None else TokenUsage.model_validate_json(usage),
            crystal_kind=crystal_kind,
        )

    rows = StateStore(store_path, read_only=True).read_calls()
    return list(parse_rows(store_path, "calls", rows, stored_row, unreadable))
