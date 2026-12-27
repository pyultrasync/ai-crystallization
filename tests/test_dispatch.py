"""The public serve() entry point on the real registry, corpus, shadow and crystal code.

Only the model is faked: an injected ModelCallable, or the Anthropic SDK client."""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Route,
    ShadowRow,
    Stage,
    read_corpus,
    read_ledger,
    serve,
    shadow_window,
)
from ai_crystallization.lifecycle import advance_persisted, demote_persisted
from ai_crystallization.shadow import append_row
from ai_crystallization.state import StateStore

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
AMIR = GreetIn(name="Amir")
LIVE = GreetOut(greeting="hello Amir")
CRYSTAL = GreetOut(greeting="crystal Amir")


class CountingModel:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, system: str, prompt: str) -> str:
        self.calls += 1
        return LIVE.model_dump_json()


def _raise(exc: Exception):
    def impl(payload):
        raise exc

    return impl


def _candidate(payload):
    """Stands in as the identity of test candidates that capture live objects."""


class Harness:
    def __init__(self, root) -> None:
        self.root = root
        self.model = CountingModel()
        self.crystals = CrystalRegistry()
        self.store = StateStore(root / "state.json")
        self.shadow = root / "state.json"

    def stage(self, value: str) -> None:
        self.store.set_stage("greet", value)
        current = self.crystals.get("greet")
        self.store.set_promoted_candidate("greet", current and current.identity)
        self.store.persist()

    def crystal(self, impl) -> None:
        self.crystals.register(Crystal(route_key="greet", impl=impl, adapts=_candidate))

    def serve(self, payload=AMIR, **overrides):
        kwargs = {
            "state_path": self.root / "state.json",
            "crystals": self.crystals,
            "model": self.model,
            "now": lambda: 1.0,
            "canary_rng": lambda: 0.99,
        }
        return serve(ROUTE, payload, **(kwargs | overrides))

    def corpus(self):
        return read_corpus("greet", self.root / "state.json")

    def counts(self) -> tuple[int, int, int, int]:
        """(model calls, corpus rows, shadow rows, serving rows)"""
        return (
            self.model.calls,
            len(self.corpus()),
            len(read_ledger(self.shadow)),
            len(read_ledger(self.shadow, "serving")),
        )


@pytest.fixture
def h(tmp_path) -> Harness:
    return Harness(tmp_path)


@pytest.mark.parametrize("stage", [None, "recorded", "scouted", "built"])
def test_before_shadowing_returns_live_and_records_one_corpus_row(h, stage):
    h.crystal(_raise(AssertionError("crystal must not run before shadowing")))
    if stage is not None:
        h.stage(stage)
    assert h.serve() == LIVE
    assert h.counts() == (1, 1, 0, 0)
    [row] = h.corpus()
    assert GreetIn.model_validate_json(row.input_json) == AMIR
    assert GreetOut.model_validate_json(row.output_json) == LIVE
    assert (row.route_key, row.validated) == ("greet", True)


@pytest.mark.parametrize(
    ("impl", "outcome", "diff", "failure"),
    [
        (lambda p: LIVE, "match", [], None),
        (lambda p: CRYSTAL, "diff", ["greeting"], None),
        (_raise(CrystalMiss("unknown")), "miss", [], None),
        (_raise(RuntimeError("bug")), "candidate_failure", [], "raised"),
    ],
    ids=["match", "diff", "miss", "raises"],
)
def test_shadowing_returns_live_and_records_the_comparison(h, impl, outcome, diff, failure):
    h.crystal(impl)
    h.stage("shadowing")
    assert h.serve() == LIVE
    assert h.counts() == (1, 0, 1, 0)
    [row] = read_ledger(h.shadow)
    assert (row.outcome, row.diff_fields, row.failure_kind) == (outcome, diff, failure)


def test_serving_hit_is_answered_by_the_crystal_without_the_model(h):
    h.crystal(lambda p: CRYSTAL)
    h.stage("serving")
    assert h.serve() == CRYSTAL
    assert h.counts() == (0, 0, 0, 0)


@pytest.mark.parametrize(
    ("impl", "outcome", "failure"),
    [
        (None, "miss", None),
        (_raise(CrystalMiss("unknown")), "miss", None),
        (_raise(RuntimeError("bug")), "candidate_failure", "raised"),
        (lambda p: {"greeting": "untyped"}, "candidate_failure", "malformed"),
    ],
    ids=["no-crystal", "miss", "raises", "malformed"],
)
def test_serving_without_a_crystal_answer_falls_back_to_live(h, impl, outcome, failure):
    if impl is not None:
        h.crystal(impl)
    h.stage("serving")
    assert h.serve() == LIVE
    assert h.counts() == (1, 1, 0, 1)
    [row] = read_ledger(h.shadow, "serving")
    assert (row.outcome, row.failure_kind) == (outcome, failure)


def _crystal_that_raises(payload):
    raise RuntimeError("bug")


def _crystal_with_unvalidated_answer(payload):
    return GreetOut.model_construct(greeting=5)


@pytest.mark.parametrize(
    ("impl", "failure"),
    [
        (_crystal_that_raises, "raised"),
        (_crystal_with_unvalidated_answer, "malformed"),
    ],
)
def test_failure_row_names_the_route_the_crystal_and_the_kind(h, impl, failure):
    h.crystal(impl)
    h.stage("serving")
    assert h.serve() == LIVE
    assert h.counts() == (1, 1, 0, 1)
    assert read_ledger(h.shadow, "serving") == [
        ShadowRow(1.0, "greet", "candidate_failure", [], failure, f"{__name__}.{impl.__name__}")
    ]


def test_failure_row_is_kept_when_the_model_also_fails(h):
    error = ValueError("provider down")
    h.crystal(_crystal_that_raises)
    h.stage("serving")
    with pytest.raises(ValueError) as caught:
        h.serve(live=_raise(error))
    assert caught.value is error
    assert h.counts() == (0, 0, 0, 1)


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_process_control_exceptions_from_a_crystal_propagate(h, exc):
    h.crystal(_raise(exc()))
    h.stage("serving")
    with pytest.raises(exc):
        h.serve()
    assert h.counts() == (0, 0, 0, 0)


def test_serving_rows_written_before_the_crystal_field_still_parse(h):
    append_row(h.shadow, ShadowRow(1.0, "greet", "candidate_failure", [], "raised"), "serving")
    assert read_ledger(h.shadow, "serving") == [
        ShadowRow(1.0, "greet", "candidate_failure", [], "raised", None)
    ]


def test_retired_returns_live_and_records_nothing(h):
    h.crystal(_raise(AssertionError("a retired crystal must not run")))
    h.stage("retired")
    assert h.serve() == LIVE
    assert h.counts() == (1, 0, 0, 0)


@pytest.mark.parametrize("stage", [s.value for s in Stage])
def test_supplied_live_function_replaces_the_model_at_every_stage(h, stage):
    h.crystal(_raise(CrystalMiss("unknown")))
    h.stage(stage)
    seen = []

    def live(payload):
        seen.append(payload)
        return LIVE

    assert h.serve(live=live) == LIVE
    assert seen == [AMIR]
    assert h.model.calls == 0


def test_built_in_model_call_is_the_default(h, monkeypatch):
    requests = []

    class FakeAnthropic:
        def __init__(self, **_) -> None:
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **request):
            requests.append(request)
            block = SimpleNamespace(type="text", text=LIVE.model_dump_json())
            return SimpleNamespace(content=[block])

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    assert h.serve(model=None) == LIVE
    assert len(requests) == 1
    assert h.serve(model=None, live=lambda p: LIVE) == LIVE
    assert len(requests) == 1


def test_wrong_wiring_fails_loud(h):
    with pytest.raises(TypeError, match="returned dict, not GreetOut"):
        h.serve(live=lambda p: {"greeting": "untyped"})
    assert h.counts() == (0, 0, 0, 0)


def test_unknown_stage_is_logged_and_the_model_answers(h, caplog):
    h.crystal(_raise(AssertionError("a crystal must not run in an unknown stage")))
    h.stage("BOGUS")
    assert h.serve() == LIVE
    assert h.counts() == (1, 0, 0, 0)
    assert "the state of route 'greet' could not be read" in caplog.text
    assert "BOGUS" in caplog.text


def test_one_route_through_every_persisted_stage(h):
    def impl(payload):
        if payload != AMIR:
            raise CrystalMiss("unrecognized input")
        return GreetOut(greeting="hello Amir")

    def advance(stage: Stage) -> Stage:
        window = shadow_window(h.shadow, "greet")
        return advance_persisted(h.store, "greet", stage, window=window, min_window=1)

    h.crystal(impl)
    stage = Stage.RECORDED
    h.stage(stage.value)
    for rows in (1, 2, 3):  # recorded, scouted, built
        assert h.serve(auto_advance=False) == LIVE
        assert h.counts() == (rows, rows, 0, 0)
        stage = advance(stage)

    assert stage is Stage.SHADOWING
    assert h.serve(auto_advance=False) == LIVE
    assert h.counts() == (4, 3, 1, 0)

    stage = advance(stage)
    assert stage is Stage.SERVING
    assert h.serve(auto_advance=False) == LIVE
    assert h.counts() == (4, 3, 1, 0)
    assert h.serve(GreetIn(name="X9"), auto_advance=False) == LIVE  # miss
    assert h.counts() == (5, 4, 1, 1)
    assert shadow_window(h.shadow, "greet").total == 1  # not promotion evidence

    stage = demote_persisted(h.store, "greet", stage)
    assert h.serve(auto_advance=False) == LIVE
    assert h.counts() == (6, 4, 2, 1)

    stage = advance(advance(stage))
    assert stage is Stage.RETIRED
    assert h.serve(auto_advance=False) == LIVE
    assert h.counts() == (7, 4, 2, 1)
