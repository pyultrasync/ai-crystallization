"""Model-written candidates: each reply checked against the corpus, then registered (hermetic)."""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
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
    read_calls,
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

    def model(self, *replies: str | ModelReply):
        """Gives the replies in turn, then the last one from then on."""
        left = list(replies)

        def call(*, system: str, prompt: str) -> str | ModelReply:
            self.prompts.append(prompt)
            return left.pop(0) if len(left) > 1 else left[0]

        return call

    def generate(self, *replies: str | ModelReply, **settings):
        return generate_candidate(
            ROUTE,
            state_path=self.state,
            crystals=self.crystals,
            model=self.model(*replies or (GOOD,)),
            **settings,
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

    result = lab.generate(ModelReply(GOOD))

    assert (result.outcome, result.crystal.version) == ("registered", 1)
    assert lab.crystals.waiting("double") is result.crystal
    assert "1 of the answered inputs not shown" in result.reason
    assert lab.attempts() == {"0001-registered.py": GOOD}
    assert result.source_path.read_text() == GOOD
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
    result = lab.generate(source, max_tries=1)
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
    result = empty.generate(error_limit=0)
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
    result = empty.generate(WRONG_ON.format(60), error_limit=0, max_tries=1)
    assert result.outcome == "failed_corpus_check"
    [prompt] = empty.prompts
    assert prompt.count("\nInput: {") == 30
    assert 'Input: {"n":3}\nOutput: {"value":6}\nInput: {"n":5}\n' in prompt


def test_prompt_without_named_inputs_is_unchanged(empty):
    for n in range(1, 61):
        empty.record(n, n * 2)
    empty.generate()
    [prompt] = empty.prompts
    # Captured before `show_first` existed. A deliberate change of the prompt needs a new value.
    assert hashlib.sha256(prompt.encode()).hexdigest() == (
        "3410fc21e8290c441c9653a9543faf8cbdc135cde7da5c5c8a188768a95f8664"
    )


def test_named_inputs_are_shown_first_and_count_toward_the_bound(empty):
    for n in range(1, 61):
        empty.record(n, n * 2)
    named = ['{"n":60}', '{"n":4}', '{"n":60}']  # neither is shown when it is not named
    result = empty.generate(show_first=named)
    [prompt] = empty.prompts
    examples = prompt.partition("Recorded examples:\n")[2]
    assert examples.startswith(
        'Input: {"n":60}\nOutput: {"value":120}\nInput: {"n":4}\nOutput: {"value":8}\n'
        'Input: {"n":1}\n'
    )
    assert examples.count("Input: ") == 30
    assert examples.count('Input: {"n":60}\n') == 1
    assert result.crystal.shown[:3] == ('{"n":60}', '{"n":4}', '{"n":1}')


def test_every_fourth_of_the_other_inputs_is_still_withheld(lab):
    source = WRONG_ON.format(0).replace(
        "    return", "    if data['n'] == 5: return None\n    return"
    )
    result = lab.generate(source, show_first=['{"n":4}'])
    assert (result.outcome, len(lab.prompts)) == ("not_general", 1)
    assert "declines all 1" in result.reason


def test_a_wrong_answer_on_a_named_input_is_rejected(empty):
    for n in range(1, 61):
        empty.record(n, n * 2)
    source = WRONG_ON.format(60)
    result = empty.generate(source, show_first=['{"n":60}'], max_tries=1)
    assert (result.outcome, result.crystal) == ("failed_corpus_check", None)
    assert '{"n":60}' in result.reason
    assert empty.generate(source).outcome == "registered"  # not shown: within the limit


@pytest.mark.parametrize("error_limit", [0, 0.05])
@pytest.mark.parametrize(
    ("named", "outcome", "reason"),
    [
        (9, "not_recorded", 'input {"n":9} has no validated recording'),
        (6, "not_recorded", 'input {"n":6} has no validated recording'),
        (2, "conflicting_corpus", 'input {"n":2} was recorded with two outputs'),
    ],
    ids=["missing", "not-validated", "two-answers"],
)
def test_unusable_named_input_does_not_call_the_model(lab, named, outcome, reason, error_limit):
    lab.record(6, 12, validated=False)
    lab.record(1, 3)
    lab.record(2, 5)
    result = lab.generate(show_first=[f'{{"n":{named}}}'], error_limit=error_limit)
    assert (result.outcome, result.reason) == (outcome, reason)
    assert (lab.prompts, lab.attempts()) == ([], {})
    assert lab.nothing_registered()


@pytest.mark.parametrize(("bound", "value"), [("_MAX_EXAMPLES", 1), ("_MAX_EXAMPLE_CHARS", 30)])
def test_named_inputs_over_the_bound_do_not_call_the_model(lab, monkeypatch, bound, value):
    monkeypatch.setattr(f"ai_crystallization.generate.{bound}", value)
    result = lab.generate(show_first=['{"n":1}', '{"n":2}'])
    assert result.outcome == "examples_too_large"
    assert "the inputs in show_first do not fit" in result.reason
    assert (lab.prompts, lab.attempts()) == ([], {})


def _shown(prompt: str) -> list[int]:
    """The n of each example in the prompt, in order."""
    examples = prompt.partition("Recorded examples:\n")[2]
    return [
        json.loads(line.removeprefix("Input: "))["n"]
        for line in examples.splitlines()
        if line.startswith("Input: ")
    ]


def test_the_model_is_asked_again_with_the_wrong_inputs_first(empty):
    for n in range(1, 61):
        empty.record(n, n * 2)
    wrong = (
        "def answer(data):\n"
        '    return {"value": 0 if data["n"] in (48, 45, 2) else data["n"] * 2}\n'
    )
    result = empty.generate(wrong, GOOD, show_first=['{"n":50}'], error_limit=0)
    assert result.outcome == "registered"
    assert len(empty.prompts) == 2
    first, second = map(_shown, empty.prompts)
    assert first[:4] == [50, 1, 2, 3]
    assert second[:5] == [2, 45, 50, 1, 3]
    assert (len(first), len(second)) == (30, 30)
    withheld = [n for n in range(1, 61) if n != 50][3::4]
    assert 48 in withheld  # answered wrong, and still not shown
    assert not set(withheld) & {*first, *second}
    assert empty.attempts() == {"0001-failed_corpus_check.py": wrong, "0002-registered.py": GOOD}


def test_named_inputs_are_kept_when_the_wrong_ones_do_not_all_fit(lab, monkeypatch):
    monkeypatch.setattr("ai_crystallization.generate._MAX_EXAMPLES", 2)
    always_wrong = 'def answer(data):\n    return {"value": 0}\n'
    lab.generate(always_wrong, show_first=['{"n":5}', '{"n":3}'], max_tries=2)
    assert [_shown(prompt) for prompt in lab.prompts] == [[5, 3], [5, 3]]
    lab.generate(always_wrong, show_first=['{"n":5}'], max_tries=2)
    assert [_shown(prompt) for prompt in lab.prompts[2:]] == [[5, 1], [5, 1]]


@pytest.mark.parametrize(("settings", "cap"), [({}, 5), ({"max_tries": 2}, 2)])
def test_the_cap_ends_the_call_with_the_last_reply(lab, settings, cap):
    replies = [WRONG_ON.format(n) for n in (1, 2, 3, 4, 5, 1)]
    result = lab.generate(*replies, **settings)
    assert result.outcome == "failed_corpus_check"
    assert len(lab.prompts) == cap
    assert f'{{"n":{cap}}}' in result.reason
    assert result.source_path.read_text() == replies[cap - 1]
    assert lab.attempts() == {
        f"000{i}-failed_corpus_check.py": replies[i - 1] for i in range(1, cap + 1)
    }
    assert lab.nothing_registered()


def test_a_cap_of_one_makes_one_call(lab):
    assert lab.generate(WRONG_ON.format(2), max_tries=1).outcome == "failed_corpus_check"
    assert len(lab.prompts) == 1
    assert lab.generate(GOOD, max_tries=1).outcome == "registered"
    assert len(lab.prompts) == 2


def test_tries_add_up_over_calls_and_restarts_until_they_are_spent(lab):
    wrong = WRONG_ON.format(2)
    assert lab.generate(TABLE, max_tries=1).outcome == "not_general"
    assert lab.generate("import os\n" + GOOD, max_tries=1).outcome == "refused_source"
    assert lab.generate(wrong, max_tries=1).outcome == "failed_corpus_check"

    again = Lab(lab.state.parent)
    assert again.generate(wrong).outcome == "failed_corpus_check"
    assert len(again.prompts) == 2
    spent = again.generate()
    assert (spent.outcome, spent.crystal, spent.source_path) == ("tries_spent", None, None)
    assert "all 5 writing tries of the route are spent" in spent.reason
    assert len(again.prompts) == 2
    assert len(again.attempts()) == 5
    assert again.call(50, live=77) == 77


def test_a_failed_model_call_uses_up_a_try(lab):
    def failing(*, system: str, prompt: str) -> str:
        raise RuntimeError("no answer")

    with pytest.raises(RuntimeError, match="no answer"):
        generate_candidate(ROUTE, state_path=lab.state, crystals=lab.crystals, model=failing)
    lab.generate(WRONG_ON.format(2))
    assert len(lab.prompts) == 4


def test_concurrent_calls_do_not_exceed_the_cap(lab):
    with ThreadPoolExecutor(8) as pool:
        taken = list(pool.map(lambda _: StateStore(lab.state).take_try("double"), range(8)))
    assert taken.count(True) == 5
    assert StateStore(lab.state).take_try("other")


def test_a_store_of_an_earlier_version_starts_with_all_tries(lab):
    lab.generate(WRONG_ON.format(2))
    with closing(sqlite3.connect(lab.state)) as db, db:  # `db` commits
        db.execute("DROP TABLE writing_tries")
    lab.prompts.clear()
    lab.generate(WRONG_ON.format(2))
    assert len(lab.prompts) == 5


def test_a_reply_that_answers_nothing_is_asked_for_again_with_the_same_prompt(lab):
    result = lab.generate("def answer(data):\n    return None\n", GOOD)
    assert result.outcome == "registered"
    first, second = lab.prompts
    assert first == second


def test_only_a_failed_record_check_is_asked_again(lab):
    wrong, refused = WRONG_ON.format(2), "import os\n" + GOOD
    assert lab.generate(wrong, refused, GOOD).outcome == "refused_source"
    assert len(lab.prompts) == 2
    assert lab.attempts() == {
        "0001-failed_corpus_check.py": wrong,
        "0002-refused_source.py": refused,
    }


@pytest.mark.parametrize("value", [-1, 0, 6])
def test_a_cap_out_of_range_is_refused_without_a_model_call(lab, value):
    with pytest.raises(ValueError, match=f"max_tries must be from 1 to 5, not {value}"):
        lab.generate(max_tries=value)
    assert (lab.prompts, lab.attempts()) == ([], {})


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
    advance_persisted(
        lab.store(), "double", Stage.SHADOWING, window=window, min_window=1, error_limit=0
    )

    lab.crystals = CrystalRegistry()  # as after a restart
    assert lab.call(21, live=-1) == 42
    assert [(row.source, row.crystal_kind) for row in read_calls(lab.state)] == [
        ("model", None),
        ("crystal", "model_written"),
    ]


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
    assert main(argv, model=lab.model("import os\n")) == 1
    assert "double: refused_source: line 1: Import" in capsys.readouterr().out
    assert main(argv, model=lab.model(GOOD)) == 0
    out = capsys.readouterr().out
    assert "double: registered: version 1" in out
    assert "0002-registered.py" in out
    with pytest.raises(SystemExit):
        main([f"{__name__}:GOOD", *argv[1:]], model=lab.model(GOOD))
    assert "is not a Route" in capsys.readouterr().err


def test_command_line_cap(lab, capsys, monkeypatch):
    argv = [f"{__name__}:ROUTE", "--state", str(lab.state)]
    model = lab.model(WRONG_ON.format(2))
    assert main([*argv, "--max-tries", "2"], model=model) == 1
    assert len(lab.prompts) == 2
    assert main(argv, model=model) == 1
    assert len(lab.prompts) == 5
    capsys.readouterr()
    assert main(argv, model=model) == 1
    assert len(lab.prompts) == 5
    assert "double: tries_spent: all 5 writing tries" in capsys.readouterr().out
    for refused in ("0", "6"):
        capsys.readouterr()
        with pytest.raises(SystemExit) as stopped:
            main([*argv, "--max-tries", refused], model=model)
        assert stopped.value.code == 2
        assert "argument --max-tries: invalid choice" in capsys.readouterr().err
        assert len(lab.prompts) == 5
    monkeypatch.setenv("COLUMNS", "1000")  # else argparse may break `--max-tries` at its hyphen
    with pytest.raises(SystemExit):
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "up to 5 writing calls by default" in text
    assert "Set --max-tries 1 for a single call." in text


def test_only_the_package_and_the_command_import_the_generator():
    importers = set()
    for path in Path(ai_crystallization.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [getattr(node, "module", "") or "", *(a.name for a in node.names)]
                if {n.split(".")[-1] for n in names} & {"generate", "generate_candidate"}:
                    importers.add(path.name)
    assert importers == {"__init__.py", "__main__.py", "loop.py"}
