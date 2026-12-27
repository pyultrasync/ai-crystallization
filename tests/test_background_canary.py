"""The canary's comparison runs in the background: the caller never waits for it (hermetic)."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Route,
    crystallize,
    dispatch,
    read_calls,
    read_ledger,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.canary import _MAX_RUNNING
from ai_crystallization.state import RouteState, StateStore

pytestmark = pytest.mark.unit

LIMIT = 10  # seconds; reached only when a test fails


class Words(BaseModel):
    words: list[str]


class Joined(BaseModel):
    result: list[str]


ROUTE = Route("join", Words, Joined, "Return the words.")


class App:
    """The SERVING route `join`. Every call is sampled, and the live function is held until
    `release` is set."""

    def __init__(self, root: Path, kind: str) -> None:
        self.path = root / "state.db"
        self.kind = kind
        self.reply: list[str] | BaseException | None = None  # None: the words it was given
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = 0
        self.threads: set[threading.Thread] = set()
        self.crystals = CrystalRegistry()
        settings = {"crystals": self.crystals, "root": root, "name": "join"}

        @crystallize(**settings, canary_rng=lambda: 0.0)
        def blocking(words: list[str]) -> list[str]:
            return self._live(words)

        @crystallize(**settings, canary_rng=lambda: 0.0)
        async def awaited(words: list[str]) -> list[str]:
            await asyncio.sleep(0)
            return self._live(words)

        self._blocking, self._awaited = blocking, awaited

        def impl(payload):
            words = list(payload.words)
            return Joined(result=words) if kind == "serve" else words

        crystal = self.crystals.register(Crystal(route_key="join", impl=impl))
        assert crystal.identity is not None
        self.identity = crystal.identity
        self.promote(self.identity)

    def _live(self, words: list[str]) -> list[str]:
        self.threads.add(threading.current_thread())
        self.started.set()
        assert self.release.wait(LIMIT)
        self.finished += 1
        if isinstance(self.reply, BaseException):
            raise self.reply
        return list(words) if self.reply is None else self.reply

    def call(self, words: list[str]) -> list[str]:
        if self.kind == "blocking":
            return self._blocking(words)
        if self.kind == "async":
            return asyncio.run(self._awaited(words))
        return serve(
            ROUTE,
            Words.model_construct(words=words),  # holds the caller's own list
            state_path=self.path,
            crystals=self.crystals,
            live=lambda payload: Joined(result=self._live(payload.words)),
            canary_rng=lambda: 0.0,
        ).result

    def finish(self) -> None:
        self.release.set()
        wait_for_comparisons()

    def promote(self, identity: str) -> None:
        store = StateStore(self.path)
        store.load()
        store.set_stage("join", "serving")
        store.set_promoted_candidate("join", identity)
        store.persist()

    def state(self) -> RouteState:
        store = StateStore(self.path)
        store.load()
        return store.get_route("join")

    def outcomes(self) -> list[str]:
        rows = read_ledger(self.path) + read_ledger(self.path, "serving")
        return [row.outcome for row in rows]


@pytest.fixture(params=["serve", "blocking", "async"])
def app(request, tmp_path):
    app = App(tmp_path, request.param)
    yield app
    app.finish()


def test_answer_returns_before_the_live_call_and_a_diff_demotes_later(app):
    app.reply = ["changed"]
    assert app.call(["a"]) == ["a"]
    assert app.started.wait(LIMIT)
    assert (app.finished, app.outcomes(), app.state().stage) == (0, [], "serving")

    app.finish()
    assert (app.finished, app.outcomes(), app.state().stage) == (1, ["canary_diff"], "shadowing")
    assert [row.source for row in read_calls(app.path)] == ["crystal"]


def test_input_and_answer_are_compared_as_they_were_at_the_call(app):
    words = ["a"]
    answer = app.call(words)
    words.append("changed later")
    answer.append("changed later")
    app.finish()
    [row] = read_ledger(app.path, "serving")
    assert (row.outcome, row.input_json) == ("canary_match", '{"words":["a"]}')
    assert row.live_output_json == row.candidate_output_json == '{"result":["a"]}'


def test_late_diff_does_not_demote_a_candidate_promoted_meanwhile(app):
    app.reply = ["changed"]
    app.call(["a"])
    assert app.started.wait(LIMIT)
    app.promote("another")
    app.finish()
    [row] = read_ledger(app.path)
    assert (row.outcome, row.candidate) == ("canary_diff", app.identity)
    assert (app.state().stage, app.state().promoted_candidate) == ("serving", "another")


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_failed_live_call_is_logged_and_the_wait_returns(app, caplog, error):
    app.reply = error()
    assert app.call(["a"]) == ["a"]
    app.finish()
    assert app.finished == 1
    assert f"failed ({error.__name__})" in caplog.text
    assert (app.outcomes(), app.state().stage) == ([], "serving")


def test_wait_leaves_no_comparison_and_no_thread(app):
    calls = _MAX_RUNNING + 3
    before = set(threading.enumerate())
    for _ in range(calls):
        assert app.call(["a"]) == ["a"]
    new = set(threading.enumerate()) - before
    assert len(new) == _MAX_RUNNING

    app.finish()
    assert app.threads <= new
    assert not any(thread.is_alive() for thread in new)
    assert app.outcomes() == ["canary_match"] * calls
    wait_for_comparisons()  # with nothing to wait for


def test_comparison_that_cannot_start_does_not_cost_the_answer(app, caplog, monkeypatch):
    def refuse(compare) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(dispatch, "run_in_background", refuse)
    assert app.call(["a"]) == ["a"]
    assert "canary comparison for 'join' failed (RuntimeError)" in caplog.text
    assert [row.source for row in read_calls(app.path)] == ["crystal"]


EXITS_WITHOUT_THE_WAIT = """
import sys, time
from pathlib import Path
from ai_crystallization import Crystal, CrystalRegistry, crystallize
from ai_crystallization.state import StateStore

root, crystals = Path(sys.argv[1]), CrystalRegistry()

@crystallize(crystals=crystals, root=root, name="join", canary_rng=lambda: 0.0)
def join(text: str) -> str:
    time.sleep(0.3)  # the main thread ends first
    return "changed"

crystal = crystals.register(Crystal(route_key="join", impl=lambda payload: "crystal"))
store = StateStore(root / "state.db")
store.set_stage("join", "serving")
store.set_promoted_candidate("join", crystal.identity)
store.persist()
assert join("a") == "crystal"
"""


def test_exit_without_the_wait_finishes_a_blocking_comparison(tmp_path):
    command = [sys.executable, "-c", EXITS_WITHOUT_THE_WAIT, str(tmp_path)]
    subprocess.run(command, check=True, timeout=60)
    assert [row.outcome for row in read_ledger(tmp_path / "state.db")] == ["canary_diff"]
