"""Any route name is stored inside the store folders and reported unchanged (hermetic)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CorpusRecorder,
    CrystalRegistry,
    Route,
    Stage,
    build_candidate,
    crystallization_report,
    generate_candidate,
    read_corpus,
    render_report,
    serve,
)
from ai_crystallization.state import StateStore, utc_text
from ai_crystallization.storage_names import path_component

pytestmark = pytest.mark.unit

HOSTILE = "../../outside/a/b"
SOURCE = 'def answer(data):\n    return {"value": data["n"] * 2}\n'
ODD_NAMES = ["/etc/x", ".", "..", "", "a\\b", "a\0b", "x" * 5000, "é" * 200, "a/b", HOSTILE]


class In(BaseModel):
    n: int


class Out(BaseModel):
    value: int


class App:
    def __init__(self, tmp_path: Path, key: str) -> None:
        self.tmp_path = tmp_path
        self.root = tmp_path / "outer" / "store"  # deep enough to catch an escape in tmp_path
        self.root.mkdir(parents=True)
        self.route = Route(key, In, Out, "Double n.")
        self.crystals = CrystalRegistry()

    def serve(self, n: int, **settings) -> int:
        def model(*, system: str, prompt: str) -> str:
            return Out(value=n * 2).model_dump_json()

        return serve(
            self.route,
            In(n=n),
            state_path=self.root / "state.db",
            crystals=self.crystals,
            model=model,
            now=lambda: 1.0,
            **settings,
        ).value

    def set_stage(self, stage: Stage) -> None:
        store = StateStore(self.root / "state.db")
        store.load()
        store.set_stage(self.route.key, stage.value)
        store.persist()

    def report(self):
        return crystallization_report(
            state_path=self.root / "state.db",
        )

    def files(self) -> set[str]:
        """Every file under tmp_path, relative to the store; fails for one outside it."""
        found = [path for path in self.tmp_path.rglob("*") if path.is_file()]
        return {path.relative_to(self.root).as_posix() for path in found}


def test_hostile_name_is_served_built_and_generated_inside_the_store(tmp_path):
    app = App(tmp_path, HOSTILE)
    name = path_component(HOSTILE)
    recorded = {"state.db"}

    numbers = [*range(1, 6)] * 3
    assert [app.serve(n, auto_advance=False) for n in numbers] == [2, 4, 6, 8, 10] * 3
    app.set_stage(Stage.SCOUTED)
    assert app.files() == recorded

    built = build_candidate(app.route, state_path=app.root / "state.db", crystals=app.crystals)
    assert (built.route_key, built.outcome, built.answered_inputs) == (HOSTILE, "built", 5)
    assert app.files() == recorded

    generated = generate_candidate(
        app.route,
        state_path=app.root / "state.db",
        crystals=app.crystals,
        model=lambda *, system, prompt: SOURCE,
    )
    assert (generated.route_key, generated.outcome) == (HOSTILE, "registered")
    assert app.files() == recorded | {f"state-generated/{name}/0001-registered.py"}

    rows = read_corpus(HOSTILE, app.root / "state.db")
    assert [row.route_key for row in rows] == [HOSTILE] * 15
    [row] = app.report()
    assert (row.route_key, row.model_calls) == (HOSTILE, 15)
    text = render_report([row])
    assert HOSTILE in text and name not in text


@pytest.mark.parametrize("key", ODD_NAMES, ids=range(len(ODD_NAMES)))
def test_odd_name_is_one_valid_component_and_round_trips(tmp_path, key):
    name = path_component(key)
    assert name not in ("", ".", "..")
    assert not set(name) & set("/\\\0")
    assert len(f"{name}.jsonl".encode()) <= 255
    store = tmp_path / "outer" / "state.db"
    CorpusRecorder(store).append(key, "{}", "{}", True)
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == [store]
    assert [row.route_key for row in read_corpus(key, store)] == [key]


def test_distinct_names_never_share_an_on_disk_name():
    names = {"a/b", "a_b", "A_b", "A_B", "a_b.", ".a_b", "é", "é"}
    names |= {"x" * 300, "x" * 301, *ODD_NAMES}
    names |= {path_component(name) for name in names}  # a name equal to another's on-disk name
    # casefold: some file systems ignore letter case
    assert len({path_component(name).casefold() for name in names}) == len(names)


@pytest.mark.parametrize("key", ["summarize_ticket", "app.labels.label", "a-1"])
def test_plain_name_is_its_own_on_disk_name(key):
    assert path_component(key) == key


def test_names_that_differ_only_in_letter_case_keep_their_own_rows(tmp_path):
    store = tmp_path / "state.db"
    for key in ("label", "Label"):
        CorpusRecorder(store).append(key, "{}", f'"{key}"', True)
    for key in ("label", "Label"):
        assert [row.output_json for row in read_corpus(key, store)] == [f'"{key}"']


def test_corpus_file_of_an_earlier_version_is_neither_read_nor_changed(tmp_path):
    app = App(tmp_path, "label")
    older = app.root / "corpus" / "label.jsonl"
    older.parent.mkdir()
    text = (
        '{"ts":"old","route_key":"label","input_json":"{\\"n\\":1}",'
        '"output_json":"{\\"value\\":2}","validated":true}\n'
    )
    older.write_text(text)

    assert app.serve(1) == 2

    assert older.read_text() == text
    assert [row.ts for row in read_corpus("label", app.root / "state.db")] == [utc_text(1.0)]
