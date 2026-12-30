"""A model-written function that can no longer come on is written again, with the inputs it got
wrong. One that can still come on, or that was on, is kept (hermetic)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CrystalRegistry,
    GenerateResult,
    Route,
    Stage,
    cli,
    generate_candidate,
    read_corpus,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.lifecycle import has_failed_for_good
from ai_crystallization.loop import _Answer, _Example, _stages, _Stopped
from ai_crystallization.shadow import ShadowRow, append_row
from ai_crystallization.state import MAX_TRIES, RouteState, StateStore

pytestmark = pytest.mark.unit


class In(BaseModel):
    n: int


class Out(BaseModel):
    value: int


class ChangedOut(Out):
    note: str = ""


ROUTE = Route("double", In, Out, "Double n.")
OLD = 'def answer(data):\n    return {"value": data["n"] * 2}\n'
NEW = 'def answer(data):\n    return {"value": data["n"] * 2 if data["n"] < 1000 else 0}\n'
FIRST = [1, 2, 3, 4, 5]


def _json(n: int) -> str:
    return In(n=n).model_dump_json()


def _live(payload: In) -> Out:
    return Out(value=payload.n * 2 if payload.n < 1000 else 0)


class App:
    """One process. The live answer is n * 2 below 1000, and 0 from there."""

    def __init__(self, root: Path, error_limit: float = 0.05) -> None:
        self.path, self.error_limit = root / "state.db", error_limit
        self.crystals = CrystalRegistry()
        self.draw = 0.99
        self.prompts: list[str] = []
        self.rule = ""

    def call(self, *numbers: int) -> None:
        for n in numbers:
            serve(
                ROUTE,
                In(n=n),
                state_path=self.path,
                crystals=self.crystals,
                live=_live,
                canary_rng=lambda: self.draw,
                error_limit=self.error_limit,
            )
            wait_for_comparisons()

    def generate(self, source: str, route: Route = ROUTE, **settings) -> GenerateResult:
        def writer(*, system: str, prompt: str) -> str:
            self.prompts.append(prompt)
            return source

        result = generate_candidate(
            route,
            state_path=self.path,
            crystals=self.crystals,
            model=writer,
            error_limit=self.error_limit,
            **settings,
        )
        if result.crystal is not None:
            self.rule = result.crystal.identity
        return result

    def shown(self) -> list[int]:
        """The n of each example in the last prompt, in order."""
        examples = self.prompts[-1].partition("Recorded examples:\n")[2]
        return [
            json.loads(line.removeprefix("Input: "))["n"]
            for line in examples.splitlines()
            if line.startswith("Input: ")
        ]

    def record(self, marks: str) -> None:
        """Comparisons of the rule without a stored input, "x" for a difference."""
        store = self.store()
        with store.transaction():  # one commit for all rows
            for mark in marks:
                outcome = "diff" if mark == "x" else "match"
                store.append_ledger(
                    "shadow", "double", "", outcome, "[]", None, None, self.rule, None, None, None
                )

    def store(self) -> StateStore:
        store = StateStore(self.path)
        store.load()
        return store

    def state(self) -> RouteState | None:
        return self.store().get_route("double")

    def on(self) -> bool:
        state = self.state()
        return state is not None and self.rule in (
            state.accepted_function,
            state.promoted_candidate,
        )

    def sources(self) -> list[str | None]:
        return [row.source for row in self.store().read_candidates("double")]

    def attempt(self) -> tuple[int, int] | None:
        found = self.store().rule_attempt("double", self.rule)
        return found and (found.compared, found.differed)

    def failed(self) -> bool:
        return has_failed_for_good(self.store(), "double", self.rule, self.error_limit)

    def is_kept(self) -> bool:
        """Is the function kept, without a writing call?"""
        before = len(self.prompts)
        result = self.generate(NEW)
        return (result.outcome, result.crystal, len(self.prompts)) == (
            "function_kept",
            None,
            before,
        )


def _pending(root: Path, error_limit: float = 0.05) -> App:
    """The rule OLD waits, written from the record of 1 to 5. No table is built."""
    app = App(root, error_limit)
    app.call(*FIRST)
    assert app.generate(OLD).outcome == "registered"
    return app


def _failed(root: Path) -> App:
    app = _pending(root)
    app.call(*range(1000, 1007))
    return app


# Written again.


def test_a_failed_function_is_written_again_with_the_inputs_it_got_wrong_first(tmp_path):
    app = _failed(tmp_path)
    result = app.generate(NEW)
    assert result.outcome == "registered"
    assert len(app.prompts) == 2
    assert app.shown()[:8] == [*range(1000, 1007), 1]
    assert app.sources() == [OLD, NEW]
    assert app.crystals.waiting("double") is result.crystal


def test_the_new_function_starts_without_comparisons(tmp_path):
    app = _failed(tmp_path)
    app.record("." * 90)
    app.generate(NEW)
    assert app.attempt() is None
    app.call(1007)
    assert app.attempt() == (1, 0)
    app.record("." * 99)
    assert not app.on()
    app.call(1008)
    assert (app.on(), app.attempt()) == (True, (101, 0))


def test_differences_that_the_corpus_does_not_hold_are_shown_and_checked(tmp_path):
    app = _pending(tmp_path, error_limit=0)
    store = app.store()
    store.set_stage("double", Stage.SHADOWING.value)
    store.persist()
    app.crystals = CrystalRegistry()  # as after a restart: the function now shadows alone
    app.call(1000)
    assert len(read_corpus("double", app.path)) == 5

    result = app.generate(OLD, max_tries=1)
    assert result.outcome == "failed_corpus_check"
    assert _json(1000) in result.reason
    assert app.shown()[0] == 1000
    assert app.generate(NEW).outcome == "registered"


def test_the_newest_differing_inputs_that_fit_are_shown_before_the_named_ones(tmp_path):
    app = _pending(tmp_path)
    app.call(*range(1000, 1040))
    app.generate(NEW, show_first=[_json(4)])
    assert app.shown() == [*range(1011, 1040), 4]


def test_writing_again_stays_within_the_tries_of_the_route(tmp_path):
    app = _failed(tmp_path)
    assert app.generate(OLD.replace("* 2", "* 3")).outcome == "failed_corpus_check"
    assert len(app.prompts) == MAX_TRIES
    assert app.generate(NEW).outcome == "tries_spent"
    assert len(app.prompts) == MAX_TRIES
    assert app.sources() == [OLD]


def test_a_function_the_route_already_had_is_not_registered_again(tmp_path):
    app = _pending(tmp_path)
    app.call(6)  # the comparisons are counted from the first call on
    app.record("x" * 7)
    result = app.generate(OLD)
    assert (result.outcome, result.crystal) == ("same_function", None)
    assert result.source_path.name == "0002-same_function.py"
    assert len(app.prompts) == 2
    assert app.sources() == [OLD]


# Whether a function can still come on.


@pytest.mark.parametrize(
    ("limit", "marks", "failed"),
    [
        (0.05, "", False),
        (0.05, "x" * 6, False),
        (0.05, "x" * 7, True),
        (0.05, "." * 286 + "x" * 7, False),  # the first look passed
        (0.05, "x" * 4 + "." * 282, False),  # the last look can still pass
        (0.05, "x" * 4 + "." * 421 + "xxx", True),
        (0, "." * 5, False),
        (0, "x", True),
    ],
)
def test_a_function_has_failed_once_no_look_can_pass(tmp_path, limit, marks, failed):
    app = _pending(tmp_path, limit)
    app.call(6)
    app.record(marks)
    assert app.failed() is failed


def test_a_function_that_raised_has_failed(tmp_path):
    app = _pending(tmp_path)
    app.call(6)
    assert not app.failed()
    row = ShadowRow(0.0, "double", "candidate_failure", [], "raised", candidate=app.rule)
    append_row(app.path, row)
    assert app.failed()


# Kept.


def test_a_function_that_can_still_come_on_is_kept(tmp_path):
    app = _pending(tmp_path)
    waiting = app.crystals.waiting("double")
    app.call(*range(1000, 1006))
    assert app.attempt() == (6, 6)
    assert app.is_kept()
    assert app.crystals.waiting("double") is waiting
    assert app.sources() == [OLD]


def _beside_a_table(root: Path, error_limit: float) -> App:
    app = App(root, error_limit)
    app.call(*FIRST * 4, 1)
    assert app.state().stage == "serving"
    assert app.generate(OLD).outcome == "registered"
    return app


def _come_on(app: App, needed: int) -> None:
    app.call(6)
    app.record("." * (needed - 2))
    assert not app.on()
    app.call(7)
    assert app.on()
    app.draw = 0.0  # every answer of the function is compared from now on


@pytest.mark.parametrize("setup", [_beside_a_table, _pending])
def test_a_function_that_was_switched_off_is_kept(tmp_path, setup):
    app = setup(tmp_path, 0.05)
    _come_on(app, 101)
    app.call(1000, 1001)
    assert (app.on(), app.attempt()) == (False, (0, 0))
    assert app.is_kept()
    app.record("x" * 10)
    assert app.attempt() == (10, 10)
    assert app.is_kept()


def test_a_function_silenced_at_limit_0_is_kept_above_it(tmp_path):
    app = _beside_a_table(tmp_path, 0)
    _come_on(app, 20)
    app.call(1000)
    assert app.is_kept()
    app.error_limit = 0.05
    app.call(8)
    assert not app.on()
    app.record("x" * 10)
    assert app.is_kept()


def test_a_function_that_no_longer_loads_does_not_block_writing(tmp_path):
    app = _pending(tmp_path)
    result = app.generate(OLD, Route("double", In, ChangedOut, ROUTE.instructions))
    assert result.outcome != "function_kept"
    assert len(app.prompts) > 1


# The status.


FAILED = ", the newest written rule can no longer come on"
SUGGESTED = f"{FAILED}; generate_candidate() can write a new one"


def _status(app: App, capsys) -> str:
    assert cli.main(["status", "--state", str(app.path)]) == 0
    return capsys.readouterr().out.splitlines()[0]


def test_status_counts_writing_calls_beside_the_other_model_calls(tmp_path, capsys):
    app = App(tmp_path)
    app.call(*FIRST)
    assert "calls" not in _status(app, capsys)
    app.generate(OLD)
    app.call(*range(1000, 1007))
    assert "model calls: 12, writing calls: 1," in _status(app, capsys)
    app.generate(NEW)
    assert _status(app, capsys).endswith("model calls: 12, writing calls: 2")
    app.call(6)
    app.record("." * 100)
    app.call(7)
    assert app.on()  # the tries start again, the count does not
    assert "writing calls: 2" in _status(app, capsys)


def test_status_says_when_writing_calls_were_made_before_they_were_counted(tmp_path, capsys):
    app = _pending(tmp_path)
    with closing(sqlite3.connect(app.path)) as db, db:  # as an earlier version left it
        db.execute("DROP TABLE writing_calls")
        db.execute("DELETE FROM writing_tries")
        db.execute("DELETE FROM calls")
    counted = "model calls: unknown, writing calls: {} (earlier ones unknown)"
    assert counted.format(0) in _status(app, capsys)
    assert app.store().take_try("double")
    assert counted.format(1) in _status(app, capsys)


@pytest.mark.parametrize("limit", [0, 0.05, 0.3])
def test_status_says_that_a_rule_can_no_longer_come_on_at_its_own_limit(tmp_path, capsys, limit):
    app = _pending(tmp_path, limit)
    for n in range(1000, 1008):
        assert _status(app, capsys).endswith(SUGGESTED) is app.failed()
        app.call(n)
    assert app.failed()
    assert _status(app, capsys).endswith(SUGGESTED)


def test_status_follows_a_changed_limit(tmp_path, capsys):
    app = _pending(tmp_path)
    app.call(6)
    app.record("." * 80 + "x" * 7)
    assert _status(app, capsys).endswith(SUGGESTED)
    with closing(sqlite3.connect(app.path)) as db, db:  # as an earlier version left it
        db.execute("ALTER TABLE rule_attempts DROP COLUMN error_limit")
    assert FAILED not in _status(app, capsys)
    app.error_limit = 0.3
    app.call(900)
    assert not app.failed()
    assert FAILED not in _status(app, capsys)


@pytest.mark.parametrize("spent", [True, False])
def test_status_suggests_no_rewrite_that_would_be_refused(tmp_path, capsys, spent):
    app = _failed(tmp_path)
    if spent:
        while app.store().take_try("double"):
            pass
    else:
        store = app.store()
        store.set_stage("double", Stage.RETIRED.value)
        store.persist()
    assert _status(app, capsys).endswith(FAILED)


# The loop, on a store that already holds a function.


LOOP = Route("loop", _Example, _Answer, "Answer exactly short or long.")
SHORT = 'def answer(data):\n    return {"answer": "short"}\n'
BY_LENGTH = (
    'def answer(data):\n    return {"answer": "long" if len(data["text"]) > 9 else "short"}\n'
)
TEXTS = [_Example(text=text) for text in ("one", "two", "three", "four", "five")]
LONG = _Example(text="a much longer text")


class LoopModel:
    def __init__(self) -> None:
        self.source, self.prompts = SHORT, []

    def __call__(self, *, system: str, prompt: str) -> str:
        if "def answer(data)" in prompt:
            self.prompts.append(prompt)
            return self.source
        given, _ = json.JSONDecoder().raw_decode(prompt.rpartition("Input: ")[2])
        return json.dumps({"answer": "long" if len(given["text"]) > 9 else "short"})


class Loop:
    """A store in which the rule SHORT waits, written from short texts only."""

    def __init__(self, root: Path) -> None:
        self.path, self.crystals, self.model = root / "state.db", CrystalRegistry(), LoopModel()
        self.ask(*TEXTS)
        result = generate_candidate(
            LOOP, state_path=self.path, crystals=self.crystals, model=self.model, error_limit=0
        )
        assert result.outcome == "registered"
        self.model.source = BY_LENGTH
        self.model.prompts.clear()

    def ask(self, *examples: _Example) -> None:
        for example in examples:
            serve(
                LOOP,
                example,
                state_path=self.path,
                crystals=self.crystals,
                model=self.model,
                canary_rng=lambda: 0.0,
                error_limit=0,
            )
            wait_for_comparisons()

    def run(self, *examples: _Example) -> dict[str, str]:
        return dict(_stages(LOOP, list(examples), self.model, self.path))

    def store(self) -> StateStore:
        store = StateStore(self.path)
        store.load()
        return store


def test_the_loop_writes_a_failed_function_again_and_promotes_the_new_one(tmp_path):
    loop = Loop(tmp_path)
    loop.ask(LONG)
    done = loop.run(*TEXTS, LONG)
    [prompt] = loop.model.prompts
    examples = prompt.partition("Recorded examples:\n")[2]
    assert examples.startswith(f"Input: {LONG.model_dump_json()}\n")
    assert done["candidate"].startswith("Candidate: registered.")
    assert "promotion" in done


def test_the_loop_keeps_a_function_that_can_still_come_on(tmp_path):
    loop = Loop(tmp_path)
    with pytest.raises(_Stopped, match="function_kept"):
        loop.run(*TEXTS)
    assert loop.model.prompts == []


def test_the_loop_keeps_a_function_that_was_switched_off(tmp_path):
    loop = Loop(tmp_path)
    loop.ask(*(_Example(text=f"no {n}") for n in range(20)))
    assert loop.store().get_route("loop").stage == "serving"
    loop.ask(LONG)
    store = loop.store()
    assert store.get_route("loop").stage == "shadowing"
    store.set_stage("loop", Stage.RECORDED.value)  # so that the loop reaches the candidate step
    store.persist()
    with pytest.raises(_Stopped, match="function_kept"):
        loop.run(*TEXTS)
    assert loop.model.prompts == []
