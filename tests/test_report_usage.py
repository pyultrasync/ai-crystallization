"""report_usage: a decorated function's own token counts reach its call row (hermetic)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Stage,
    TokenUsage,
    crystallization_report,
    crystallize,
    read_calls,
    render_report,
    report_usage,
    wait_for_comparisons,
)
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit


def _decorate(root, func, name="shout", crystals=None, draw=0.99):
    return crystallize(
        crystals=crystals or CrystalRegistry(),
        root=root,
        name=name,
        auto_advance=False,
        canary_rng=lambda: draw,
    )(func)


def _usage(root, name="shout") -> list[tuple[int, int] | None]:
    rows = [r for r in read_calls(root / "state.db") if r.route_key == name]
    return [r.usage and (r.usage.input_tokens, r.usage.output_tokens) for r in rows]


def _stage(root, stage, crystals):
    store = StateStore(root / "state.db")
    store.load()
    store.set_stage("shout", stage.value)
    crystal = crystals.get("shout")
    store.set_promoted_candidate("shout", crystal and crystal.identity)
    store.persist()


def _shout_crystal(payload):
    return payload.text.upper()


def _report(root):
    [row] = crystallization_report(
        state_path=root / "state.db",
    )
    return row


def _reports(text: str) -> str:
    report_usage(input_tokens=11, output_tokens=7)
    return text.upper()


def _silent(text: str) -> str:
    return text.upper()


@pytest.mark.parametrize("stage", list(Stage))  # SERVING has no crystal here: the function answers
@pytest.mark.parametrize(("func", "usage"), [(_reports, (11, 7)), (_silent, None)])
def test_the_row_has_what_the_function_reported(tmp_path, stage, func, usage):
    crystals = CrystalRegistry()
    _stage(tmp_path, stage, crystals)
    assert _decorate(tmp_path, func, crystals=crystals)("a") == "A"
    assert _usage(tmp_path) == [usage]


@pytest.mark.parametrize(
    ("funcs", "avoided", "cell"),
    [
        ([_reports], 36.0, "36"),  # 2 crystal calls x (11 + 7)
        ([_reports, _silent], 36.0, "36"),  # the call without usage is left out of the mean
        ([_silent], None, "unknown"),
    ],
    ids=["reported", "mixed", "unreported"],
)
def test_the_savings_report_counts_reported_tokens(tmp_path, funcs, avoided, cell):
    crystals = CrystalRegistry()
    for func in funcs:
        _decorate(tmp_path, func, crystals=crystals)("a")
    crystals.register(Crystal(route_key="shout", impl=_shout_crystal))
    _stage(tmp_path, Stage.SERVING, crystals)
    served = _decorate(tmp_path, funcs[0], crystals=crystals)
    assert [served("b"), served("c")] == ["B", "C"]
    row = _report(tmp_path)
    assert (row.crystal_calls, row.model_calls) == (2, len(funcs))
    assert row.estimated_tokens_avoided == avoided
    assert render_report([row]).splitlines()[-1].split()[-2] == cell


def test_several_reports_in_one_call_are_summed(tmp_path):
    def shout(text: str) -> str:
        report_usage(input_tokens=1, output_tokens=2)
        report_usage(input_tokens=10, output_tokens=20)
        return text.upper()

    shout = _decorate(tmp_path, shout)
    shout("a")
    shout("b")
    assert _usage(tmp_path) == [(11, 22), (11, 22)]


def test_overlapping_calls_keep_their_own_usage(tmp_path):
    barrier = Barrier(2, timeout=30)

    def make(name, tokens):
        def func(text: str) -> str:
            barrier.wait()  # both calls are in progress before either reports
            report_usage(input_tokens=tokens, output_tokens=tokens * 2)
            barrier.wait()  # and both have reported before either returns
            return text

        return _decorate(tmp_path, func, name=name)

    calls = [make("one", 1), make("two", 100)]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda call: call("a"), calls)) == ["a", "a"]
    assert _usage(tmp_path, "one") == [(1, 2)]
    assert _usage(tmp_path, "two") == [(100, 200)]


def test_nested_calls_keep_their_own_usage(tmp_path):
    inner = _decorate(tmp_path, _reports, name="inner")

    def outer(text: str) -> str:
        report_usage(input_tokens=1, output_tokens=2)
        answer = inner(text)
        report_usage(input_tokens=1, output_tokens=2)
        return answer

    _decorate(tmp_path, outer, name="outer")("a")
    assert _usage(tmp_path, "inner") == [(11, 7)]
    assert _usage(tmp_path, "outer") == [(2, 4)]


def test_a_report_from_async_code_inside_the_function_counts(tmp_path):
    async def ask(text: str) -> str:
        return await asyncio.to_thread(_reports, text)

    def shout(text: str) -> str:
        return asyncio.run(ask(text))

    assert _decorate(tmp_path, shout)("a") == "A"
    assert _usage(tmp_path) == [(11, 7)]


def test_outside_a_decorated_call_nothing_happens(tmp_path):
    report_usage(input_tokens=1, output_tokens=2)
    assert list(tmp_path.iterdir()) == []
    _decorate(tmp_path, _silent)("a")
    report_usage(input_tokens=1, output_tokens=2)
    assert _usage(tmp_path) == [None]


def test_a_call_that_raises_writes_no_row_and_leaks_nothing(tmp_path):
    def shout(text: str) -> str:
        if text == "bad":
            report_usage(input_tokens=1, output_tokens=2)
            raise RuntimeError("boom")
        return text.upper()

    shout = _decorate(tmp_path, shout)
    with pytest.raises(RuntimeError, match="boom"):
        shout("bad")
    assert _usage(tmp_path) == []
    report_usage(input_tokens=1, output_tokens=2)
    shout("a")
    assert _usage(tmp_path) == [None]


def test_the_canary_run_adds_no_usage_to_the_crystals_row(tmp_path):
    ran = []

    def shout(text: str) -> str:
        ran.append(text)
        return _reports(text)

    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="shout", impl=_shout_crystal))
    _stage(tmp_path, Stage.SERVING, crystals)
    assert _decorate(tmp_path, shout, crystals=crystals, draw=0.0)("a") == "A"
    wait_for_comparisons()
    assert ran == ["a"]
    assert _usage(tmp_path) == [None]


def test_unreadable_counts_are_logged_and_the_answer_is_kept(tmp_path, caplog):
    def shout(text: str) -> str:
        report_usage(input_tokens=None, output_tokens=7)  # type: ignore[arg-type]
        return text.upper()

    assert _decorate(tmp_path, shout)("a") == "A"
    assert _usage(tmp_path) == [None]
    assert "reported token usage was not recorded" in caplog.text


def test_reported_zero_is_not_unknown(tmp_path):
    def shout(text: str) -> str:
        report_usage(input_tokens=0, output_tokens=0)
        return text.upper()

    _decorate(tmp_path, shout)("a")
    [row] = read_calls(tmp_path / "state.db")
    assert row.usage == TokenUsage(input_tokens=0, output_tokens=0)
