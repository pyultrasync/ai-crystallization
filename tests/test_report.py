"""The per-route report: exact figures, and unknown kept apart from zero (hermetic)."""

from __future__ import annotations

import re

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CallRow,
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    ModelReply,
    Route,
    RouteReport,
    Stage,
    TokenUsage,
    crystallization_report,
    read_calls,
    render_report,
    serve,
)
from ai_crystallization.calls import append_call
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


HI = '{"greeting":"hi"}'
YO = '{"greeting":"yo"}'
SMALL = ModelReply(HI, TokenUsage(input_tokens=10, output_tokens=8))  # 18 tokens
LARGE = ModelReply(HI, TokenUsage(input_tokens=20, output_tokens=10))  # 30 tokens


def _crystal(payload: BaseModel) -> BaseModel:
    if payload.name != "Amir":
        raise CrystalMiss("unrecognized input")
    return GreetOut(greeting="hi")


def _paths(root):
    return {
        "state_path": root / "state.json",
    }


def _serve(root, key, stage, *replies, name="Amir"):
    """Serve one call per reply; a None reply means the model must not be called."""
    store = StateStore(root / "state.json")
    store.load()
    store.set_stage(key, stage.value)
    crystals = CrystalRegistry()
    crystal = crystals.register(Crystal(route_key=key, impl=_crystal))
    store.set_promoted_candidate(key, crystal.identity)
    store.persist()
    route = Route(key=key, input_schema=GreetIn, output_schema=GreetOut, instructions="Greet.")
    for reply in replies:

        def model(*, system, prompt, reply=reply):
            assert reply is not None, "the crystal should have answered"
            return reply

        serve(
            route,
            GreetIn(name=name),
            crystals=crystals,
            model=model,
            auto_advance=False,
            canary_rng=lambda: 0.99,
            **_paths(root),
        )


def _cells(text, key):
    """The rendered line of one route, split into its cells."""
    [line] = [ln for ln in text.splitlines() if ln.split()[0] == key]
    return re.split(r"\s{2,}", line)


def _full_route(root):
    _serve(root, "full", Stage.RECORDED, SMALL, LARGE, *[HI] * 18)
    _serve(root, "full", Stage.SHADOWING, HI, HI, HI, YO)  # three matches, one diff
    _serve(root, "full", Stage.SERVING, None, None, None)
    _serve(root, "full", Stage.SERVING, HI, name="Bea")  # crystal miss: the model answers


FULL = RouteReport(
    route_key="full",
    stage=Stage.SERVING,
    crystal_calls=3,
    model_calls=25,
    shadow_match_rate=0.75,
    scout_fitness=21.0,  # 21 corpus rows, and the one repeated input always agrees
    estimated_tokens_avoided=72.0,  # 3 x mean(18, 30); 23 calls without usage are left out
    coverage=1.0,  # the crystal answered all four shadowed calls
)


def test_every_figure_is_exact_and_rendered(tmp_path):
    _full_route(tmp_path)
    report = crystallization_report(**_paths(tmp_path))
    assert report == [FULL]
    text = render_report(report)
    assert re.split(r"\s{2,}", text.splitlines()[0]) == [
        "route",
        "stage",
        "crystal calls",
        "model calls",
        "shadow match rate",
        "scout fitness",
        "estimated tokens avoided",
        "shadow coverage",
    ]
    assert _cells(text, "full") == ["full", "serving", "3", "25", "75.0%", "21.0", "72", "100.0%"]


def test_unknown_and_zero_stay_distinct_and_routes_do_not_mix(tmp_path):
    _full_route(tmp_path)
    _serve(tmp_path, "no-usage", Stage.RECORDED, HI)
    _serve(tmp_path, "no-usage", Stage.SERVING, None, None)
    _serve(tmp_path, "no-crystal", Stage.RECORDED, LARGE)
    report = crystallization_report(**_paths(tmp_path), route_keys=["never-called", "full"])
    assert report == [
        FULL,
        RouteReport("never-called", Stage.RECORDED, None, None, None, None, None),
        RouteReport("no-crystal", Stage.RECORDED, 0, 1, None, None, 0.0),
        RouteReport("no-usage", Stage.SERVING, 2, 1, None, None, None),
    ]
    text = render_report(report)
    unknown = "unknown"
    assert _cells(text, "never-called") == ["never-called", "recorded"] + [unknown] * 6
    assert _cells(text, "no-crystal") == [
        "no-crystal",
        "recorded",
        "0",
        "1",
        unknown,
        unknown,
        "0",
        unknown,
    ]
    assert _cells(text, "no-usage") == [
        "no-usage",
        "serving",
        "2",
        "1",
        unknown,
        unknown,
        unknown,
        unknown,
    ]


def test_measured_zero_is_reported_as_zero(tmp_path):
    _serve(tmp_path, "zero", Stage.RECORDED, *[HI, YO] * 10)  # one input, answers disagree
    _serve(tmp_path, "zero", Stage.SHADOWING, YO)
    [row] = crystallization_report(**_paths(tmp_path))
    assert (row.shadow_match_rate, row.scout_fitness) == (0.0, 0.0)


def test_coverage_is_the_share_of_shadowed_calls_the_candidate_answered(tmp_path):
    _serve(tmp_path, "partial", Stage.SHADOWING, HI)  # one match
    _serve(tmp_path, "partial", Stage.SHADOWING, HI, HI, HI, name="Bea")  # three misses
    report = crystallization_report(**_paths(tmp_path))
    assert [row.coverage for row in report] == [0.25]
    assert _cells(render_report(report), "partial")[-1] == "25.0%"


def test_scout_that_could_not_measure_is_unknown(tmp_path):
    for i in range(20):  # enough rows, but no input repeats
        _serve(tmp_path, "distinct", Stage.RECORDED, HI, name=f"n{i}")
    [row] = crystallization_report(**_paths(tmp_path))
    assert row.scout_fitness is None


def test_nothing_recorded_is_an_empty_report_and_writes_nothing(tmp_path):
    report = crystallization_report(**_paths(tmp_path))
    assert report == []
    assert render_report(report) == "No routes recorded."
    assert list(tmp_path.iterdir()) == []


def test_each_source_is_named_with_the_count_of_its_call_rows(tmp_path):
    path = _paths(tmp_path)["state_path"]
    sources = (
        [("r", "crystal", "table")] * 3
        + [("r", "crystal", "model_written")] * 2
        + [("r", "crystal", None)]
        + [("r", "model", None)] * 4
        + [("plain", "crystal", None)]
    )
    for key, source, kind in sources:
        row = CallRow(ts=1.0, route_key=key, source=source, latency_s=0.5, crystal_kind=kind)
        append_call(path, row)
    assert [(r.route_key, r.source, r.crystal_kind) for r in read_calls(path)] == sources
    plain, figures = crystallization_report(**_paths(tmp_path))
    assert (plain.crystal_calls, plain.table_calls, plain.model_written_calls) == (1, None, None)
    assert (figures.crystal_calls, figures.model_calls) == (6, 4)
    assert (figures.table_calls, figures.model_written_calls) == (3, 2)
    assert render_report([plain, figures]).splitlines()[-1] == (
        "answers by source: r 3 table, 2 model-written function, 1 other crystal, 4 model"
    )
