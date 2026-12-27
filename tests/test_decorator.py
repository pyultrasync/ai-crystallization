"""@crystallize on the real registry, corpus, shadow, lifecycle and serve code. No network."""

from __future__ import annotations

import inspect
from typing import Any, AsyncIterator, Callable, Iterator

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Stage,
    crystallize,
    read_corpus,
    read_ledger,
    shadow_window,
)
from ai_crystallization.lifecycle import advance_persisted
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit


class Ticket(BaseModel):
    subject: str
    tags: list[str] = []


class Label(BaseModel):
    team: str


def _candidate(payload):
    """Stands in as the identity of test candidates that capture live objects."""


class Harness:
    def __init__(self, root) -> None:
        self.root = root
        self.crystals = CrystalRegistry()
        self.calls = 0

        @crystallize(crystals=self.crystals, root=root, name="shout", canary_rng=lambda: 0.99)
        def shout(text: str, times: int = 1) -> str:
            """Upper-case the text."""
            self.calls += 1
            return text.upper() * times

        self.shout = shout

    def crystal(self, impl, key: str = "shout") -> None:
        self.crystals.register(Crystal(route_key=key, impl=impl, adapts=_candidate))

    def stage(self, stage: Stage, key: str = "shout") -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        store = StateStore(self.root / "state.db")
        store.load()
        store.set_stage(key, stage.value)
        current = self.crystals.get(key)
        store.set_promoted_candidate(key, current and current.identity)
        store.persist()

    def advance(self, stage: Stage) -> Stage:
        store = StateStore(self.root / "state.db")
        store.load()
        window = shadow_window(self.root / "state.db", "shout")
        return advance_persisted(store, "shout", stage, window=window, min_window=1)

    def counts(self) -> tuple[int, int, int, int]:
        """(function calls, corpus rows, shadow rows, serving rows)"""
        return (
            self.calls,
            len(read_corpus("shout", self.root / "state.db")),
            len(read_ledger(self.root / "state.db")),
            len(read_ledger(self.root / "state.db", "serving")),
        )


@pytest.fixture
def h(tmp_path) -> Harness:
    return Harness(tmp_path / "crystals")


def _raise(exc: Exception):
    def impl(payload):
        raise exc

    return impl


def test_one_function_from_recorded_to_crystal_served(h):
    assert h.shout("a", times=2) == "AA"
    assert h.counts() == (1, 1, 0, 0)
    [row] = read_corpus("shout", h.root / "state.db")
    assert (row.input_json, row.output_json) == ('{"text":"a","times":2}', '{"result":"AA"}')

    h.crystal(lambda p: p.text.upper() * p.times)
    stage = Stage.RECORDED
    while stage is not Stage.SHADOWING:
        stage = h.advance(stage)
    assert h.shout("b") == "B"
    assert h.counts() == (2, 1, 1, 0)
    [shadow] = read_ledger(h.root / "state.db")
    assert (shadow.route_key, shadow.outcome) == ("shout", "match")

    assert h.advance(stage) is Stage.SERVING
    assert h.shout("c", 3) == "CCC"
    assert h.counts() == (2, 1, 1, 0)


BAD_CRYSTALS = pytest.mark.parametrize(
    ("impl", "outcome", "failure"),
    [
        (None, "miss", None),
        (_raise(CrystalMiss("unknown")), "miss", None),
        (_raise(RuntimeError("bug")), "candidate_failure", "raised"),
        (lambda p: 7, "candidate_failure", "malformed"),
        (lambda p: None, "candidate_failure", "malformed"),
    ],
    ids=["no-crystal", "declines", "raises", "wrong-type", "none"],
)


@BAD_CRYSTALS
def test_serving_falls_back_to_the_function(h, impl, outcome, failure):
    if impl is not None:
        h.crystal(impl)
    h.stage(Stage.SERVING)
    assert h.shout("a") == "A"
    assert h.counts() == (1, 1, 0, 1)
    [row] = read_ledger(h.root / "state.db", "serving")
    assert (row.outcome, row.failure_kind) == (outcome, failure)


def test_nested_unvalidated_answer_falls_back_and_names_the_users_crystal(tmp_path):
    h = Harness(tmp_path)

    @crystallize(crystals=h.crystals, root=tmp_path, name="triage")
    def triage(ticket: Ticket) -> Label:
        return Label(team="billing")

    def bad_triage(payload):
        return Label.model_construct(team=None)

    h.crystal(bad_triage, "triage")
    h.stage(Stage.SERVING, "triage")
    assert triage(Ticket(subject="refund")) == Label(team="billing")
    [row] = read_ledger(tmp_path / "state.db", "serving")
    assert (row.route_key, row.failure_kind) == ("triage", "malformed")
    assert row.crystal == f"{__name__}.{bad_triage.__qualname__}"


@BAD_CRYSTALS
def test_bad_candidate_in_shadow_never_reaches_the_caller(h, impl, outcome, failure):
    if impl is not None:
        h.crystal(impl)
    h.stage(Stage.SHADOWING)
    assert h.shout("a") == "A"
    assert h.counts() == (1, 0, 1, 0)
    [row] = read_ledger(h.root / "state.db")
    assert (row.outcome, row.failure_kind) == (outcome, failure)


def test_wrong_candidate_answer_in_shadow_is_a_diff_row(h):
    h.crystal(lambda p: "wrong")
    h.stage(Stage.SHADOWING)
    assert h.shout("a") == "A"
    [row] = read_ledger(h.root / "state.db")
    assert (row.outcome, row.diff_fields) == ("diff", ["result"])


@pytest.mark.parametrize("stage", list(Stage))
def test_function_exception_reaches_the_caller_once(tmp_path, stage):
    h = Harness(tmp_path)
    error = ValueError("provider down")
    calls = []

    @crystallize(crystals=h.crystals, root=tmp_path, name="broken")
    def broken(text: str) -> str:
        calls.append(text)
        raise error

    h.stage(stage, "broken")
    with pytest.raises(ValueError) as caught:
        broken("a")
    assert caught.value is error
    assert calls == ["a"]
    assert read_corpus("broken", tmp_path / "state.db") == []


def test_model_types_and_identity_survive_both_paths(tmp_path):
    h = Harness(tmp_path)
    answer = Label(team="billing")

    @crystallize(crystals=h.crystals, root=tmp_path, name="triage", canary_rng=lambda: 0.99)
    def triage(ticket: Ticket) -> Label:
        ticket.tags.append("seen")
        return answer

    ticket = Ticket(subject="refund")
    assert triage(ticket) is answer
    assert ticket.tags == ["seen"]  # the function got the caller's own object
    [row] = read_corpus("triage", tmp_path / "state.db")
    assert row.input_json == '{"ticket":{"subject":"refund","tags":[]}}'

    h.crystal(lambda p: Label(team=p.ticket.subject), "triage")
    h.stage(Stage.SERVING, "triage")
    served = triage(ticket)
    assert type(served) is Label
    assert served == Label(team="refund")


def test_metadata_is_kept_and_the_default_key_is_the_qualified_name(h):
    assert h.shout.__name__ == "shout"
    assert h.shout.__doc__ == "Upper-case the text."
    assert str(inspect.signature(h.shout)) == "(text: 'str', times: 'int' = 1) -> 'str'"

    def plain(text: str) -> str:
        return text

    decorated = crystallize(crystals=h.crystals, root=h.root)(plain)
    assert decorated("a") == "a"
    key = f"{plain.__module__}.{plain.__qualname__}"
    assert len(read_corpus(key, h.root / "state.db")) == 1


def test_values_that_break_the_annotations_fail_loud(h):
    with pytest.raises(TypeError, match="arguments of 'shout'"):
        h.shout(5)
    assert h.counts() == (0, 0, 0, 0)

    @crystallize(crystals=h.crystals, root=h.root, name="liar")
    def liar(text: str) -> str:
        return 5

    with pytest.raises(TypeError, match="return value of 'liar'"):
        liar("a")
    assert read_corpus("liar", h.root / "state.db") == []


async def _async_generator(text: str) -> AsyncIterator[str]:
    yield text


def _generator(text: str) -> Iterator[str]:
    yield text


def _stream(text: str) -> Iterator[str]:
    return iter(text)


def _no_param_hint(text) -> str:
    return text


def _no_return_hint(text: str):
    return text


def _variadic(*texts: str) -> str:
    return "".join(texts)


def _reserved(model_dump: str) -> str:
    return model_dump


def _client(text: str, client: StateStore) -> str:
    return text


def _callback(hook: Callable[[], Any]) -> str:
    return "x"


class _Service:
    def method(self, text: str) -> str:
        return text


@pytest.mark.parametrize(
    ("func", "reason"),
    [
        (_async_generator, "generator functions"),
        (_generator, "generator functions"),
        (_stream, "iterator"),
        (_no_param_hint, "'text' has no type annotation"),
        (_no_return_hint, "no return type"),
        (_variadic, r"\*args"),
        (_reserved, "reserved"),
        (_client, "_client"),
        (_callback, "_callback"),
        (_Service().method, "not a plain function"),
        (_Service.method, "'self' has no type annotation"),
    ],
)
def test_unsupported_functions_are_rejected_when_decorated(tmp_path, func, reason):
    with pytest.raises(TypeError, match=reason):
        crystallize(crystals=CrystalRegistry(), root=tmp_path)(func)
    assert list(tmp_path.iterdir()) == []
