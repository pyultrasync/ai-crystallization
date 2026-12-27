"""Model-written candidates: one call, checked against the corpus, then registered (hermetic)."""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest
from pydantic import BaseModel

import ai_crystallization
from ai_crystallization import (
    CorpusRecorder,
    CrystalRegistry,
    ModelReply,
    Route,
    ShadowEntryRefused,
    Stage,
    TransitionRefused,
    enter_shadow,
    generate_candidate,
    read_corpus,
    serve,
    shadow_window,
)
from ai_crystallization.__main__ import main
from ai_crystallization.crystal import candidate_identity
from ai_crystallization.lifecycle import advance_persisted
from ai_crystallization.pure_source import route_contract, source_output
from ai_crystallization.scout import score_route
from ai_crystallization.state import StateStore, StoredCandidate

pytestmark = pytest.mark.unit


class In(BaseModel):
    n: int


class Out(BaseModel):
    value: int


class ChangedOut(Out):
    note: str = ""


ROUTE = Route(key="double", input_schema=In, output_schema=Out, instructions="Double n.")
GOOD = 'def answer(data):\n    return {"value": data["n"] * 2}\n'
WRONG_ON = 'def answer(data):\n    return {{"value": 0 if data["n"] == {} else data["n"] * 2}}\n'
TABLE = (
    "def answer(data):\n    known = {1: 2, 2: 4, 3: 6, 5: 10}\n"
    '    return {"value": known[data["n"]]} if data["n"] in known else None\n'
)


class Lab:
    def __init__(self, root: Path) -> None:
        self.state = root / "state.json"
        self.shadow = root / "state.json"
        self.corpus = CorpusRecorder(self.state)
        self.crystals = CrystalRegistry()
        self.prompts: list[str] = []

    def record(self, n: int, value: int, validated: bool = True) -> None:
        self.corpus.append(
            "double", In(n=n).model_dump_json(), Out(value=value).model_dump_json(), validated
        )

    def model(self, reply: str | ModelReply):
        def call(*, system: str, prompt: str) -> str | ModelReply:
            self.prompts.append(prompt)
            return reply

        return call

    def generate(self, reply: str | ModelReply = GOOD):
        return generate_candidate(
            ROUTE,
            state_path=self.state,
            crystals=self.crystals,
            model=self.model(reply),
        )

    def call(self, n: int, live: int, route: Route = ROUTE) -> int:
        """Serve one call whose live answer is `live`."""
        return serve(
            route,
            In(n=n),
            state_path=self.state,
            crystals=self.crystals,
            live=lambda _: route.output_schema(value=live),
            canary_rng=lambda: 0.99,
        ).value

    def store(self) -> StateStore:
        store = StateStore(self.state)
        store.load()
        return store

    def set_stage(self, stage: Stage) -> None:
        store = self.store()
        store.set_stage("double", stage.value)
        store.persist()

    def enter(self) -> Stage:
        self.set_stage(Stage.BUILT)
        return enter_shadow(ROUTE, state_path=self.state, crystals=self.crystals)

    def attempts(self) -> dict[str, str]:
        folder = self.state.parent / "state-generated" / "double"
        return {path.name: path.read_text() for path in sorted(folder.glob("*"))}

    def nothing_registered(self) -> bool:
        return self.crystals.get("double") is None and self.store().read_candidates("double") == []


@pytest.fixture
def empty(tmp_path) -> Lab:
    return Lab(tmp_path)


@pytest.fixture
def lab(empty) -> Lab:
    for n in range(1, 6):
        empty.record(n, n * 2)
    return empty


def test_correct_source_is_registered_and_nothing_else_changes(lab):
    before = read_corpus("double", lab.state)
    assert len(before) == 5
    assert not score_route(before, "double").accepted

    first, second = lab.generate(), lab.generate(ModelReply(GOOD))

    assert (first.outcome, second.outcome) == ("registered", "registered")
    assert (first.crystal.version, second.crystal.version) == (1, 2)
    assert lab.crystals.get("double") is second.crystal
    assert "1 of the answered inputs not shown" in first.reason
    assert lab.attempts() == {"0001-registered.py": GOOD, "0002-registered.py": GOOD}
    assert first.source_path.read_text() == GOOD
    assert lab.store().get_route("double") is None
    assert read_corpus("double", lab.state) == before
    assert lab.call(1, live=77) == 77


@pytest.mark.parametrize(
    ("source", "outcome", "reason"),
    [
        (WRONG_ON.format(2), "failed_corpus_check", '{"n":2}'),
        (WRONG_ON.format(4), "failed_corpus_check", '{"n":4}'),  # an input that is not shown
        ("def answer(data):\n    while True:\n        pass\n", "failed_corpus_check", "steps"),
        ("import os\n" + GOOD, "refused_source", "Import"),
        ("def answer(data):\n    print(data)\n", "refused_source", "print"),
        (TABLE, "not_general", "declines all 1"),
    ],
    ids=["wrong", "wrong-on-unseen", "endless", "import", "print", "table"],
)
def test_bad_source_is_stored_for_review_but_not_registered(lab, source, outcome, reason):
    result = lab.generate(source)
    assert (result.outcome, result.crystal) == (outcome, None)
    assert reason in result.reason
    assert lab.attempts() == {f"0001-{outcome}.py": source}
    assert result.source_path.read_text() == source
    assert len(lab.prompts) == 1
    assert lab.nothing_registered()


def test_fenced_reply_is_unwrapped(lab):
    assert lab.generate(f"```python\n{GOOD}```\n").outcome == "registered"
    assert lab.attempts() == {"0001-registered.py": GOOD}


@pytest.mark.parametrize(
    ("rows", "outcome"),
    [
        ([], "no_corpus"),
        ([(1, 2, False)], "no_corpus"),
        ([(1, 2, True), (2, 4, True), (1, 3, True)], "conflicting_corpus"),
    ],
    ids=["empty", "not-validated", "conflicting"],
)
def test_unusable_corpus_does_not_call_the_model(empty, rows, outcome):
    for row in rows:
        empty.record(*row)
    result = empty.generate()
    assert (result.outcome, result.source_path) == (outcome, None)
    assert (empty.prompts, empty.attempts()) == ([], {})
    assert empty.nothing_registered()


def test_examples_that_do_not_fit_do_not_call_the_model(lab, monkeypatch):
    monkeypatch.setattr("ai_crystallization.generate._MAX_EXAMPLE_CHARS", 5)
    assert lab.generate().outcome == "examples_too_large"
    assert (lab.prompts, lab.attempts()) == ([], {})


def test_prompt_is_bounded_and_withholds_every_fourth_input(empty):
    for n in range(1, 61):
        empty.record(n, n * 2)
    assert empty.generate(WRONG_ON.format(60)).outcome == "failed_corpus_check"
    [prompt] = empty.prompts
    assert prompt.count("\nInput: {") == 30
    assert 'Input: {"n":3}\nOutput: {"value":6}\nInput: {"n":5}\n' in prompt


def test_retired_route_is_refused_without_a_model_call(lab):
    lab.set_stage(Stage.RETIRED)
    with pytest.raises(TransitionRefused, match="retired"):
        lab.generate()
    assert lab.prompts == []


def test_generated_candidate_is_shadowed_promoted_and_survives_a_restart(lab):
    identity = lab.generate().crystal.identity
    assert lab.enter() is Stage.SHADOWING
    assert lab.call(50, live=100) == 100
    window = shadow_window(lab.shadow, "double")
    assert (window.matches, window.candidate) == (1, identity)
    advance_persisted(lab.store(), "double", Stage.SHADOWING, window=window, min_window=1)

    lab.crystals = CrystalRegistry()  # as after a restart
    assert lab.call(21, live=-1) == 42


def test_changed_schema_is_not_loaded_after_a_restart(lab, caplog):
    lab.generate()
    lab.crystals = CrystalRegistry()
    changed = Route("double", In, ChangedOut, ROUTE.instructions)
    assert lab.call(1, live=77, route=changed) == 77
    assert lab.crystals.get("double") is None
    assert "stored candidate 1 of route 'double' is not used" in caplog.text


def test_stored_source_is_checked_again_when_it_is_loaded(lab, caplog):
    source = "import os\n" + GOOD
    identity = candidate_identity(functools.partial(source_output, source, route_contract(ROUTE)))
    lab.store().append_candidate(
        StoredCandidate(route_key="double", version=1, identity=identity, table=(), source=source)
    )
    store = lab.store()
    store.set_stage("double", Stage.SERVING.value)
    store.set_promoted_candidate("double", identity)
    store.persist()
    assert lab.call(1, live=77) == 77
    assert lab.crystals.get("double") is None
    assert "is not used" in caplog.text


def test_later_contradicting_recording_blocks_shadow_entry(lab):
    lab.generate()
    lab.record(6, 13)
    with pytest.raises(ShadowEntryRefused, match="mismatch"):
        lab.enter()
    assert lab.store().get_route("double").stage == "built"


def test_command_line(lab, capsys):
    argv = [f"{__name__}:ROUTE", "--state", str(lab.state)]
    assert main(argv, model=lab.model(GOOD)) == 0
    out = capsys.readouterr().out
    assert "double: registered: version 1" in out
    assert "0001-registered.py" in out
    assert main(argv, model=lab.model("import os\n")) == 1
    assert "double: refused_source: line 1: Import" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([f"{__name__}:GOOD", *argv[1:]], model=lab.model(GOOD))
    assert "is not a Route" in capsys.readouterr().err


def test_only_the_package_and_the_command_import_the_generator():
    importers = set()
    for path in Path(ai_crystallization.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [getattr(node, "module", "") or "", *(a.name for a in node.names)]
                if {n.split(".")[-1] for n in names} & {"generate", "generate_candidate"}:
                    importers.add(path.name)
    assert importers == {"__init__.py", "__main__.py", "loop.py"}
