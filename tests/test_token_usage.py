"""Token usage a model call reports reaches its call row, never the answer (hermetic)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    ModelReply,
    Route,
    Stage,
    TokenUsage,
    read_calls,
    read_corpus,
    serve,
)
from ai_crystallization.state import StateStore, utc_text

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route(
    key="greet",
    input_schema=GreetIn,
    output_schema=GreetOut,
    instructions="Return a greeting for the given name.",
)
TEXT = '{"greeting":"hi"}'
ANSWER = GreetOut(greeting="hi")
USAGE = TokenUsage(input_tokens=11, output_tokens=7)


def _serve(root, *replies, stage=Stage.RECORDED, crystals=None, **kwargs):
    """Serve one call; the model gives `replies` in order (none: the built-in model)."""
    root.mkdir(exist_ok=True)
    store = StateStore(root / "state.json")
    store.set_stage("greet", stage.value)
    current = crystals and crystals.get("greet")
    store.set_promoted_candidate("greet", current and current.identity)
    store.persist()
    queue = iter(replies)
    if replies:
        kwargs["model"] = lambda *, system, prompt: next(queue)
    return serve(
        ROUTE,
        GreetIn(name="Amir"),
        state_path=root / "state.json",
        crystals=crystals or CrystalRegistry(),
        canary_rng=lambda: 0.99,
        **kwargs,
    )


def _usage(root) -> TokenUsage | None:
    [row] = read_calls(root / "state.json")
    return row.usage


@pytest.mark.parametrize("stage", list(Stage))  # SERVING has no crystal here: model fallback
@pytest.mark.parametrize(
    ("reply", "usage"),
    [
        (ModelReply(TEXT, USAGE), USAGE),
        (ModelReply(TEXT), None),
        (TEXT, None),
    ],
    ids=["usage", "reply-without-usage", "plain-text"],
)
def test_reported_usage_is_on_the_row_and_the_answer_is_unchanged(tmp_path, stage, reply, usage):
    served = _serve(tmp_path, reply, stage=stage)
    assert type(served) is GreetOut
    assert served == ANSWER
    assert _usage(tmp_path) == usage
    assert all(r.output_json == TEXT for r in read_corpus("greet", tmp_path / "state.json"))


@pytest.mark.parametrize(
    ("first", "second", "usage"),
    [
        (
            ModelReply("bad", USAGE),
            ModelReply(TEXT, USAGE),
            TokenUsage(input_tokens=22, output_tokens=14),
        ),
        ("bad", ModelReply(TEXT, USAGE), USAGE),
        (ModelReply("bad", USAGE), TEXT, USAGE),
        ("bad", TEXT, None),
    ],
    ids=["both", "retry-only", "first-only", "neither"],
)
def test_retry_sums_the_usage_that_was_reported(tmp_path, first, second, usage):
    assert _serve(tmp_path, first, second) == ANSWER
    assert _usage(tmp_path) == usage


def test_reported_zero_is_not_the_same_as_unreported(tmp_path):
    zero = TokenUsage(input_tokens=0, output_tokens=0)
    _serve(tmp_path, ModelReply(TEXT, zero))
    assert _usage(tmp_path) == zero


def test_crystal_and_live_answers_have_no_usage(tmp_path):
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=lambda payload: ANSWER))
    _serve(tmp_path / "crystal", stage=Stage.SERVING, crystals=crystals)
    _serve(tmp_path / "live", live=lambda payload: ANSWER)
    assert _usage(tmp_path / "crystal") is None
    assert _usage(tmp_path / "live") is None


@pytest.mark.parametrize(
    ("extra", "usage"),
    [
        ({"usage": SimpleNamespace(input_tokens=11, output_tokens=7)}, USAGE),
        ({"usage": SimpleNamespace(input_tokens=None, output_tokens=7)}, None),
        ({"usage": None}, None),
        ({}, None),
    ],
    ids=["reported", "unreadable", "null", "absent"],
)
def test_builtin_anthropic_call_reports_its_usage(tmp_path, monkeypatch, extra, usage):
    reply = SimpleNamespace(content=[SimpleNamespace(type="text", text=TEXT)], **extra)
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: reply))
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **_: client))
    assert _serve(tmp_path) == ANSWER
    assert _usage(tmp_path) == usage


def test_row_stored_without_usage_still_loads(tmp_path):
    StateStore(tmp_path / "state.json")._append(
        "INSERT INTO calls (route, ts, source, latency_s) VALUES (?, ?, ?, ?)",
        "greet",
        utc_text(1.0),
        "model",
        2.0,
    )
    assert _usage(tmp_path) is None
