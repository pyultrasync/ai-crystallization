"""A redaction function decides what is stored: the model gets the original input, the caller the
original answer, and rows, logs, candidates and builder prompts only the redacted view."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    Route,
    StageCause,
    crystallize,
    generate_candidate,
    read_calls,
    read_corpus,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.shadow import read_ledger, serve_with_shadow
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit

SECRET = "amy@secret.example"
KEY = "triage:redacted"
SOURCE = (
    "def answer(data):\n"
    '    return {"team": "billing" if "invoice" in data["topic"] else "support", "note": "ok"}\n'
)
GIVEN: list[BaseModel] = []  # what the hand-written candidate got; a global keeps its identity


class Ticket(BaseModel):
    email: str
    topic: str


class Team(BaseModel):
    team: str
    note: str = "ok"


def hide(value):
    """Hides the e-mail address of an input and the secret in the note of an answer."""
    if hasattr(value, "email"):
        value.email = "hidden"
    elif SECRET in value.note:
        value.note = "hidden"
    return value


def _team(topic: str) -> str:
    return "billing" if "invoice" in topic else "support"


def by_hand(payload: Ticket) -> Team:
    GIVEN.append(payload.model_copy())
    if payload.topic == "unknown":
        raise CrystalMiss("not covered")
    return Team(team=_team(payload.topic))


def says_the_secret(payload: Ticket) -> Team:
    return Team(team="crystal", note=SECRET)


class App:
    def __init__(self, root: Path, redact=hide) -> None:
        self.path = root / "state.db"
        self.route = Route("triage", Ticket, Team, "Name the team.", redact)
        self.crystals = CrystalRegistry()
        self.draw = 0.99  # no canary; 0.0 samples the call
        self.asked: list[BaseModel] = []
        self.prompts: list[str] = []
        self.reply: Team | Exception | None = None  # None: the rule

    def _live(self, payload: Ticket) -> Team:
        self.asked.append(payload.model_copy())
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply or Team(team=_team(payload.topic))

    def call(self, topic: str = "invoice", **settings) -> Team:
        answer = serve(
            self.route,
            Ticket(email=SECRET, topic=topic),
            state_path=self.path,
            crystals=self.crystals,
            live=self._live,
            canary_rng=lambda: self.draw,
            min_rows=3,
            min_window=2,
            **settings,
        )
        wait_for_comparisons()
        return answer

    def _builder(self, *, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return SOURCE

    def generate(self, **settings) -> str:
        return generate_candidate(
            self.route,
            state_path=self.path,
            crystals=self.crystals,
            model=self._builder,
            **settings,
        ).outcome

    def register(self, impl) -> Crystal:
        return self.crystals.register(Crystal(route_key=self.route.key, impl=impl))

    def state(self):
        store = StateStore(self.path)
        store.load()
        return store.get_route(self.route.key)

    def sources(self) -> list[str]:
        return [row.source for row in read_calls(self.path) if row.route_key == self.route.key]


def _serving(root: Path, impl=by_hand) -> App:
    app = App(root)
    crystal = app.register(impl)
    store = StateStore(app.path)
    store.set_stage(KEY, "serving")
    store.set_promoted_candidate(KEY, crystal.identity)
    store.persist()
    return app


def stored(path: Path) -> str:
    """Everything the store holds, with the generated source files."""
    with closing(sqlite3.connect(path)) as db:
        tables = [
            name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        rows = [repr(row) for table in tables for row in db.execute(f"SELECT * FROM {table}")]
    return "\n".join(rows + [file.read_text() for file in path.parent.rglob("*.py")])


def test_input_redacted_route_is_served_and_the_original_is_nowhere(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    app = App(tmp_path)
    for topic in ("invoice 1", "crash 1", "invoice 2", "crash 2"):
        app.call(topic, auto_advance=False, error_limit=0)
    assert app.generate(error_limit=0) == "registered"
    for topic in ("invoice 3", "crash 3", "invoice 4"):
        app.call(topic, error_limit=0)
    assert app.state().stage == "serving"

    app.draw = 0.0
    assert app.call("invoice 5", error_limit=0) == Team(team="billing")
    assert app.sources()[-1] == "crystal"
    assert [row.outcome for row in read_ledger(app.path, "serving")] == ["canary_match"]
    app.reply = Team(team="sales")
    app.call("invoice 6", error_limit=0)
    assert read_ledger(app.path)[-1].outcome == "canary_diff"
    assert app.state().stage == "shadowing"

    held = stored(app.path)
    assert "hidden" in held and "invoice 6" in held
    assert SECRET not in held
    assert SECRET not in caplog.text
    assert len(app.prompts) == 1 and "hidden" in app.prompts[0]
    assert SECRET not in app.prompts[0]
    assert {ticket.email for ticket in app.asked} == {SECRET}


def test_lookup_built_from_redacted_rows_serves_and_records_a_contradiction_redacted(tmp_path):
    app = App(tmp_path)
    for _ in range(5):
        app.call()
    assert app.state().stage == "serving"
    app.call()
    assert app.sources() == ["model"] * 5 + ["crystal"]

    app.call("crash")  # the lookup declines it, so the model answers and it is recorded
    app.draw, app.reply = 0.0, Team(team="sales")
    app.call()
    last = read_corpus(KEY, app.path)[-1]
    assert Ticket.model_validate_json(last.input_json) == Ticket(email="hidden", topic="invoice")
    assert Team.model_validate_json(last.output_json) == app.reply
    assert SECRET not in stored(app.path)


def hide_email(value):
    """The redaction function of the guide:
    https://github.com/pyultrasync/ai-crystallization/blob/main/docs/guide.md#keep-sensitive-values-out-of-the-store"""
    if hasattr(value, "email"):
        value.email = "hidden"
    return value


def _stage(path: Path) -> str:
    store = StateStore(path)
    store.load()
    state = store.get_route(KEY)
    return "recorded" if state is None else state.stage


def test_a_hidden_field_that_decides_the_answer_builds_no_table(tmp_path):
    @crystallize(
        crystals=CrystalRegistry(), root=tmp_path, name="triage", min_rows=3, redact=hide_email
    )
    def triage(email: str, ticket: str) -> str:
        return "sales" if email == "bea@example.com" else "support"

    path = tmp_path / "state.db"
    assert triage("amy@example.com", "one") == "support"
    assert triage("bea@example.com", "one") == "sales"
    assert [triage("amy@example.com", "two") for _ in range(3)] == ["support"] * 3
    assert StateStore(path).read_candidates(KEY) == []
    assert _stage(path) == "recorded"

    assert triage("bea@example.com", "two") == "sales"
    assert read_calls(path)[-1].source == "model"


def test_a_redacting_route_needs_twenty_matches_by_default(tmp_path):
    @crystallize(
        crystals=CrystalRegistry(), root=tmp_path, name="triage", min_rows=3, redact=hide_email
    )
    def triage(email: str, ticket: str) -> str:
        return "support"

    stages = []
    for _ in range(23):
        triage("amy@example.com", "one")
        stages.append(_stage(tmp_path / "state.db"))
    assert stages == ["recorded"] * 2 + ["shadowing"] * 20 + ["serving"]


def test_candidate_gets_only_the_redacted_input_and_the_model_the_original(tmp_path):
    GIVEN.clear()
    redacted_inputs = []

    def counting(value):
        if isinstance(value, Ticket):
            redacted_inputs.append(value)
        return hide(value)

    app = App(tmp_path, counting)
    app.register(by_hand)
    app.draw = 0.0
    payload = Ticket(email=SECRET, topic="invoice")
    for _ in range(5):  # recorded, two shadowed, two served with a canary
        serve(
            app.route,
            payload,
            state_path=app.path,
            crystals=app.crystals,
            live=app._live,
            canary_rng=lambda: 0.0,
            min_window=2,
        )
        wait_for_comparisons()
    assert app.sources() == ["model"] * 3 + ["crystal"] * 2
    assert GIVEN == [Ticket(email="hidden", topic="invoice")] * 4
    assert app.asked == [payload] * 5
    assert payload == Ticket(email=SECRET, topic="invoice")
    assert len(redacted_inputs) == 5  # once for each call


def test_changed_answer_keeps_the_route_with_the_model_for_good(tmp_path):
    answer = Team(team="billing", note=SECRET)
    app = App(tmp_path)
    app.reply = answer
    assert app.call() == answer
    app.register(by_hand)
    assert [app.call() for _ in range(4)] == [answer] * 4

    app = App(tmp_path)  # a restart; the answers no longer need redaction
    app.register(by_hand)
    for _ in range(4):
        assert app.call() == Team(team="billing")
    assert app.sources() == ["model"] * 9
    [row] = read_corpus(KEY, app.path)
    assert not row.validated
    assert Ticket.model_validate_json(row.input_json).email == "hidden"
    assert Team.model_validate_json(row.output_json).note == "hidden"
    assert read_ledger(app.path) == []
    assert SECRET not in stored(app.path)


@pytest.mark.parametrize(("topic", "source"), [("invoice", "crystal"), ("unknown", "model")])
def test_changed_answer_ends_serving(tmp_path, topic, source):
    app = _serving(tmp_path)
    app.draw = 0.0  # `invoice` is checked by the canary, `unknown` is declined by the crystal
    app.reply = Team(team="billing", note=SECRET)
    app.call(topic)
    assert app.sources() == [source]
    state = app.state()
    assert (state.stage, state.promoted_candidate) == ("shadowing", None)
    assert state.history[-1].evidence == "redaction changed an answer"
    assert state.history[-1].cause is StageCause.REDACTION
    app.reply = None
    for _ in range(4):
        app.call()
    assert app.sources() == [source] + ["model"] * 4
    assert app.state().stage == "shadowing"
    assert SECRET not in stored(app.path)


def test_crystal_answer_that_redaction_would_change_is_not_returned(tmp_path):
    app = _serving(tmp_path, says_the_secret)
    assert app.call() == Team(team="billing")
    assert app.sources() == ["model"]
    assert [row.outcome for row in read_ledger(app.path, "serving")] == ["miss"]
    assert app.state().stage == "serving"


@pytest.mark.parametrize("schema", [Ticket, Team])
@pytest.mark.parametrize("raises", [True, False])
def test_failed_redaction_stores_only_the_call(tmp_path, caplog, schema, raises):
    def broken(value):
        if not isinstance(value, schema):
            return hide(value)
        if raises:
            raise ValueError(f"cannot redact {value!r}")
        return {"kept": repr(value)}  # not a `schema` instance

    app = App(tmp_path, broken)
    app.reply = Team(team="billing", note=SECRET)
    assert app.call() == app.reply
    assert app.sources() == ["model"]
    assert read_corpus(KEY, app.path) == [] == read_ledger(app.path)
    assert ("ValueError" if raises else "does not fit the schema") in caplog.text
    assert SECRET not in caplog.text
    assert SECRET not in stored(app.path)


def test_failed_canary_call_does_not_log_the_input(tmp_path, caplog):
    app = _serving(tmp_path)
    app.draw = 0.0
    app.reply = RuntimeError(f"no answer for {SECRET}")
    assert app.call() == Team(team="billing")
    assert "the live call failed (RuntimeError)" in caplog.text
    assert SECRET not in caplog.text


def test_nothing_recorded_without_redaction_is_used(tmp_path):
    plain = App(tmp_path, redact=None)
    for _ in range(5):
        plain.call()
    assert plain.state().stage == "serving"
    assert SECRET in stored(plain.path)

    app = App(tmp_path)
    assert app.generate() == "no_corpus"
    assert app.prompts == []
    for topic in ("invoice 1", "crash 1", "invoice 2", "crash 2"):
        app.call(topic, auto_advance=False)
    assert app.sources() == ["model"] * 4
    assert app.generate() == "registered"
    assert SECRET not in app.prompts[0]


def test_decorated_function_serves_a_candidate_registered_under_its_plain_name(tmp_path):
    GIVEN.clear()
    crystals = CrystalRegistry()
    asked = []

    def hand_written(payload) -> str:
        GIVEN.append(payload.model_copy())
        return _team(payload.topic)

    crystals.register(Crystal(route_key="triage", impl=hand_written))

    @crystallize(
        crystals=crystals,
        root=tmp_path,
        name="triage",
        min_window=2,
        canary_rng=lambda: 0.99,
        redact=lambda value: hide(value) if hasattr(value, "email") else value,
    )
    def triage(email: str, topic: str) -> str:
        asked.append(email)
        return _team(topic)

    assert [triage(SECRET, "invoice") for _ in range(4)] == ["billing"] * 4
    path = tmp_path / "state.db"
    assert [(row.route_key, row.source) for row in read_calls(path)] == [
        (KEY, source) for source in ("model", "model", "model", "crystal")
    ]
    assert [payload.email for payload in GIVEN] == ["hidden"] * 3
    assert asked == [SECRET] * 3
    assert SECRET not in stored(path)


def test_wrong_use_is_refused(tmp_path):
    with pytest.raises(ValueError, match="redact must be callable"):
        Route("triage", Ticket, Team, "", redact="email")
    app = App(tmp_path)
    with pytest.raises(ValueError, match="call serve"):
        serve_with_shadow(
            app.route,
            Ticket(email=SECRET, topic="invoice"),
            app.crystals,
            app.path,
            live_fn=app._live,
        )
    assert app.asked == []
    assert not app.path.exists()
