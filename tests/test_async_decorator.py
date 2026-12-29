"""An `async def` function under @crystallize behaves and records like its blocking twin."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
from pathlib import Path
from typing import Any

import pytest

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Stage,
    crystallize,
    read_calls,
    read_corpus,
    read_ledger,
    report_usage,
    wait_for_comparisons,
)
from ai_crystallization.decorator import adoption_of
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit


def _agrees(payload):
    return payload.text.upper()


def _disagrees(payload):
    return "wrong"


def _covers_only_a(payload):
    if payload.text != "a":
        raise CrystalMiss(payload.text)
    return "A"


class App:
    """`shout`, blocking or async, decorated on its own store."""

    def __init__(
        self,
        root: Path,
        is_async: bool,
        *,
        stage: Stage | None = None,
        crystal: Any = None,
        error: BaseException | None = None,
        draw: float = 0.99,
        min_rows: int = 20,
    ) -> None:
        self.path = root / "state.db"
        self.is_async = is_async
        self.calls: list[str] = []
        crystals = CrystalRegistry()

        def answer(text: str) -> str:
            self.calls.append(text)
            report_usage(input_tokens=len(text), output_tokens=2)
            if error is not None:
                raise error
            return text.upper()

        decorate = crystallize(
            crystals=crystals, root=root, name="shout", canary_rng=lambda: draw, min_rows=min_rows
        )
        self.shout: Any
        if is_async:

            @decorate
            async def shout(text: str) -> str:
                await asyncio.sleep(0)
                return answer(text)

            self.shout = shout
        else:

            @decorate
            def shout(text: str) -> str:
                return answer(text)

            self.shout = shout

        if crystal is not None:
            crystals.register(Crystal(route_key="shout", impl=crystal))
        if stage is not None:
            root.mkdir(parents=True, exist_ok=True)
            store = StateStore(self.path)
            store.load()
            store.set_stage("shout", stage.value)
            current = crystals.get("shout")
            store.set_promoted_candidate("shout", current and current.identity)
            store.persist()

    def call(self, text: str) -> str:
        answer = asyncio.run(self.shout(text)) if self.is_async else self.shout(text)
        wait_for_comparisons()
        return answer

    def stage(self) -> str | None:
        state = self._state()
        return state and state.stage

    def _state(self) -> Any:
        store = StateStore(self.path, read_only=True)
        store.load()
        return store.get_route("shout")

    def recorded(self) -> dict[str, Any]:
        """All that the store holds about the route, without times and latencies."""

        def ledger(name: Any) -> list[dict[str, Any]]:
            rows = [dataclasses.asdict(row) for row in read_ledger(self.path, name)]
            return [{k: v for k, v in row.items() if k != "ts"} for row in rows]

        state = self._state()
        return {
            "corpus": [
                (r.input_json, r.output_json, r.validated) for r in read_corpus("shout", self.path)
            ],
            "shadow": ledger("shadow"),
            "serving": ledger("serving"),
            "calls": [(r.route_key, r.source, r.usage) for r in read_calls(self.path)],
            "state": state
            and (state.stage, [(h.from_stage, h.to, h.evidence) for h in state.history]),
        }


def _twins(tmp_path: Path, **options: Any) -> tuple[App, App]:
    return App(tmp_path / "blocking", False, **options), App(tmp_path / "async", True, **options)


def test_the_decorated_function_keeps_its_form(tmp_path):
    blocking, awaited = _twins(tmp_path)
    assert inspect.iscoroutinefunction(awaited.shout)
    assert not inspect.iscoroutinefunction(blocking.shout)
    assert awaited.shout.__name__ == "shout"
    assert adoption_of(awaited.shout) is not None
    assert awaited.call("a") == blocking.call("a") == "A"


def test_recording_is_equal_up_to_the_automatic_move_to_serving(tmp_path):
    blocking, awaited = _twins(tmp_path, min_rows=4)
    for text in ("a", "b", "a"):
        assert awaited.call(text) == blocking.call(text) == text.upper()
        assert awaited.recorded() == blocking.recorded()
        assert awaited.stage() != Stage.SHADOWING.value
    # The fourth row is enough, and the next call is compared.
    for stage in (Stage.SHADOWING, Stage.SERVING):
        assert awaited.call("a") == blocking.call("a") == "A"
        assert awaited.recorded() == blocking.recorded()
        assert awaited.stage() == stage.value
    recorded = awaited.recorded()
    assert len(recorded["corpus"]) == 4
    assert [row["outcome"] for row in recorded["shadow"]] == ["match"]
    assert len(recorded["calls"]) == 5


@pytest.mark.parametrize(("crystal", "outcome"), [(_agrees, "match"), (_disagrees, "diff")])
def test_shadowing_is_equal(tmp_path, crystal, outcome):
    blocking, awaited = _twins(tmp_path, stage=Stage.SHADOWING, crystal=crystal)
    assert awaited.call("a") == blocking.call("a") == "A"
    recorded = awaited.recorded()
    assert recorded == blocking.recorded()
    assert [row["outcome"] for row in recorded["shadow"]] == [outcome]


def test_serving_is_equal_and_calls_the_function_only_on_a_miss(tmp_path):
    blocking, awaited = _twins(tmp_path, stage=Stage.SERVING, crystal=_covers_only_a)
    for text, calls in (("a", []), ("b", ["b"])):
        assert awaited.call(text) == blocking.call(text) == text.upper()
        assert awaited.calls == blocking.calls == calls
        assert awaited.recorded() == blocking.recorded()
    recorded = awaited.recorded()
    assert [source for _, source, _ in recorded["calls"]] == ["crystal", "model"]
    assert [row["outcome"] for row in recorded["serving"]] == ["miss"]


@pytest.mark.parametrize(
    ("crystal", "answer", "ledger", "outcome", "stage"),
    [
        (_agrees, "A", "serving", "canary_match", Stage.SERVING),
        (_disagrees, "wrong", "shadow", "canary_diff", Stage.SHADOWING),
    ],
    ids=["match", "diff"],
)
def test_the_canary_is_equal(tmp_path, crystal, answer, ledger, outcome, stage):
    blocking, awaited = _twins(tmp_path, stage=Stage.SERVING, crystal=crystal, draw=0.0)
    assert awaited.call("a") == blocking.call("a") == answer
    assert awaited.calls == blocking.calls == ["a"]
    recorded = awaited.recorded()
    assert recorded == blocking.recorded()
    assert [row["outcome"] for row in recorded[ledger]] == [outcome]
    assert awaited.stage() == stage.value


@pytest.mark.parametrize("stage", list(Stage))
def test_an_exception_reaches_the_caller_unchanged(tmp_path, stage):
    error = ValueError("no answer")
    twins = _twins(tmp_path, stage=stage, error=error)
    for app in twins:
        with pytest.raises(ValueError) as caught:
            app.call("a")
        assert caught.value is error
        assert app.calls == ["a"]
    blocking, awaited = twins
    assert awaited.recorded() == blocking.recorded()
    assert awaited.recorded()["calls"] == []


@pytest.mark.parametrize("stage", [Stage.RECORDED, Stage.SHADOWING])
def test_a_cancelled_call_propagates_and_records_nothing(tmp_path, stage):
    app = App(tmp_path, True, stage=stage, crystal=_agrees, error=asyncio.CancelledError())
    before = app.recorded()
    with pytest.raises(asyncio.CancelledError):
        app.call("a")
    assert app.calls == ["a"]
    assert app.recorded() == before


def test_overlapping_calls_keep_their_own_answer_row_and_usage(tmp_path):
    async def both() -> list[str]:
        barrier = asyncio.Barrier(2)

        @crystallize(crystals=CrystalRegistry(), root=tmp_path, name="shout")
        async def shout(text: str) -> str:
            report_usage(input_tokens=len(text), output_tokens=0)
            await barrier.wait()  # passes only while both calls are inside the function
            report_usage(input_tokens=0, output_tokens=len(text))
            return text.upper()

        return await asyncio.wait_for(asyncio.gather(shout("a"), shout("bbb")), timeout=10)

    assert asyncio.run(both()) == ["A", "BBB"]
    path = tmp_path / "state.db"
    # A call writes its corpus row and its call row without awaiting, so the two orders agree.
    rows = {
        (row.input_json, row.output_json, call.usage.input_tokens, call.usage.output_tokens)
        for row, call in zip(read_corpus("shout", path), read_calls(path), strict=True)
    }
    assert rows == {
        ('{"text":"a"}', '{"result":"A"}', 1, 1),
        ('{"text":"bbb"}', '{"result":"BBB"}', 3, 3),
    }


def test_bad_arguments_and_answers_raise_when_awaited(tmp_path):
    @crystallize(crystals=CrystalRegistry(), root=tmp_path, name="shout")
    async def shout(text: str) -> str:
        return 7  # type: ignore[return-value]

    for argument, message in ((7, "arguments of 'shout'"), ("a", "return value of 'shout'")):
        call = shout(argument)  # nothing raises before the await
        with pytest.raises(TypeError, match=message):
            asyncio.run(call)
    assert read_corpus("shout", tmp_path / "state.db") == []


def test_a_blocking_function_may_raise_stop_iteration(tmp_path):
    error = StopIteration("done")
    app = App(tmp_path, False, error=error)
    with pytest.raises(StopIteration) as caught:
        app.call("a")
    assert caught.value is error
