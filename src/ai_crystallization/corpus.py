import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable, List, Optional

from pydantic import BaseModel

from .state import StateStore, parse_rows, utc_text


class CorpusRow(BaseModel):
    ts: str
    route_key: str
    input_json: str
    output_json: str
    validated: bool


class CorpusRecorder:
    """Appends corpus rows to the store file `base_path`, the `state_path` of `serve()`."""

    def __init__(self, base_path: Path, clock: Optional[Callable[[], str]] = None):
        self.base_path = base_path
        self.clock = clock or (lambda: utc_text(time.time()))

    def append(
        self,
        route_key: str,
        input_json: str,
        output_json: str,
        validated: bool,
    ) -> None:
        StateStore(self.base_path).append_corpus(
            route_key, self.clock(), input_json, output_json, validated
        )


def read_corpus(
    route_key: str, store_path: Path, *, unreadable: Optional[Counter[str]] = None
) -> List[CorpusRow]:
    """The route's rows in the store, in recorded order. A row that cannot be read is logged and
    skipped; pass a `Counter` as `unreadable` to get the number of those by route. Corpus files of
    earlier versions are not read."""

    def stored_row(
        _id: int, route: str, ts: str, input_json: str, output_json: str, validated: bool
    ) -> CorpusRow:
        json.loads(input_json), json.loads(output_json)  # raises for text that was cut short
        return CorpusRow(
            ts=ts,
            route_key=route,
            input_json=input_json,
            output_json=output_json,
            validated=validated,
        )

    rows = StateStore(store_path, read_only=True).read_corpus(route_key)
    return list(parse_rows(store_path, "corpus", rows, stored_row, unreadable))
