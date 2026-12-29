"""A lookup that a live answer contradicted is rebuilt without the contradicted input (hermetic)."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CorpusRecorder,
    CrystalRegistry,
    Route,
    build_candidate,
    crystallization_report,
    crystallize,
    dispatch,
    read_ledger,
    render_report,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.corpus import read_corpus
from ai_crystallization.state import RouteState, StateStore, StoredCandidate

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route("greet", GreetIn, GreetOut, "Return a greeting.")


class App:
    """One process that serves 'greet'. Another App on the same root is a restart."""

    def __init__(self, root: Path, **settings) -> None:
        self.root = root
        self.state_path = root / "state.db"
        self.draw = 0.99  # above the canary rate: no canary
        self.settings = {"canary_rng": lambda: self.draw, "min_window": 3, "min_rows": 7} | settings
        self.crystals = CrystalRegistry()
        self.corpus = CorpusRecorder(self.state_path)
        self.replies: dict[str, str] = {}
        self.model_calls = 0

    def _reply(self, name: str) -> str:
        self.model_calls += 1
        return self.replies.get(name, "hello")

    def _model(self, *, system: str, prompt: str) -> str:
        name = json.loads(prompt.rsplit("Input: ", 1)[1])["name"]
        return json.dumps({"greeting": self._reply(name)})

    def call(self, name: str) -> str:
        return serve(
            ROUTE,
            GreetIn(name=name),
            state_path=self.state_path,
            crystals=self.crystals,
            model=self._model,
            **self.settings,
        ).greeting

    def calls(self, *names: str) -> int:
        """Call once per name, and return how many model calls that took."""
        before = self.model_calls
        for name in names:
            self.call(name)
        return self.model_calls - before

    def canary(self, name: str) -> None:
        """One sampled call: the crystal answers, and the model is asked as well."""
        self.draw = 0.0
        try:
            assert self.call(name) == "hello"
            wait_for_comparisons()
        finally:
            self.draw = 0.99

    def build(self) -> None:
        build_candidate(ROUTE, state_path=self.state_path, crystals=self.crystals)

    def state(self) -> RouteState:
        store = StateStore(self.state_path)
        store.load()
        return store.get_route("greet")

    def stage(self) -> str:
        return self.state().stage

    def stored(self) -> list[StoredCandidate]:
        return StateStore(self.state_path).read_candidates("greet")

    def answers(self) -> list[list[str]]:
        """The names each stored lookup answers, oldest version first."""
        return [[json.loads(given)["name"] for given, _ in row.table] for row in self.stored()]

    def recorded(self, name: str) -> list[str]:
        return [
            next(iter(json.loads(row.output_json).values()))
            for row in read_corpus("greet", self.state_path)
            if json.loads(row.input_json)["name"] == name
        ]

    def outcomes(self, version: int) -> list[str]:
        """The shadow-ledger outcomes of the identity stored as `version`."""
        identity = self.stored()[version - 1].identity
        rows = read_ledger(self.root / "state.db")
        return [row.outcome for row in rows if row.candidate == identity]


class DecoratedApp(App):
    """The same route through @crystallize."""

    def __init__(self, root: Path, **settings) -> None:
        super().__init__(root, **settings)

        @crystallize(crystals=self.crystals, root=root, name="greet", **self.settings)
        def greet(name: str) -> str:
            return self._reply(name)

        self.call = greet


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _two_answers(varying: int, repeated: int) -> str:
    return (
        f"route 'greet' has two answers for {varying} of {repeated} repeated inputs: no code is "
        "built for those inputs, and they stay with the function"
    )


both_apps = pytest.mark.parametrize("app_type", [App, DecoratedApp])
ALL = ["Amir", "Bea", "Cleo"]
NOT_LOADED = "route 'greet' is serving but its promoted crystal is not loaded: the model answers"


def _shadowing(app: App) -> App:
    """Version 1 is built from three identical answers for each name."""
    recorder = type(app)(app.root, auto_advance=False)
    assert recorder.calls(*ALL, *ALL, "Amir", "Bea") == 8
    assert app.calls("Cleo") == 1
    assert (app.stage(), app.answers()) == ("shadowing", [ALL])
    return app


def _serving(app: App) -> App:
    assert _shadowing(app).calls(*ALL) == 3
    assert app.stage() == "serving"
    return app


def _contradicted(app: App) -> App:
    """The canary contradicts Amir, which demotes version 1."""
    _serving(app).replies["Amir"] = "changed"
    app.canary("Amir")
    assert app.stage() == "shadowing"
    return app


def _rebuild_serves(app: App) -> None:
    """From the call that builds version 2 until it serves."""
    app.calls("Bea")
    assert app.answers() == [ALL, ["Bea", "Cleo"]]
    assert app.outcomes(2) == []
    assert app.call("Amir") == "changed"
    app.calls("Bea", "Cleo")
    assert app.outcomes(2) == ["miss", "match", "match"]
    assert app.stage() == "shadowing"
    app.calls("Bea")
    assert app.stage() == "serving"
    assert app.state().promoted_candidate == app.stored()[1].identity
    assert app.calls("Bea", "Cleo") == 0
    assert app.calls("Amir") == 1
    assert app.call("Amir") == "changed"


@both_apps
def test_recovers_after_a_canary_contradiction(tmp_path, app_type):
    app = _contradicted(app_type(tmp_path))
    assert app.recorded("Amir") == ["hello"] * 3 + ["changed"]
    _rebuild_serves(app)


@both_apps
def test_recovers_after_a_contradiction_in_shadow(tmp_path, app_type):
    app = _shadowing(app_type(tmp_path))
    app.calls("Bea")
    assert app.recorded("Bea") == ["hello"] * 3  # a shadow call the lookup covers is not recorded
    app.replies["Amir"] = "changed"
    assert app.call("Amir") == "changed"
    assert app.recorded("Amir") == ["hello"] * 3 + ["changed"]
    assert app.outcomes(1) == ["match", "diff"]
    _rebuild_serves(app)


def test_blocked_lookup_never_serves_again(tmp_path):
    app = _contradicted(App(tmp_path))
    app.calls("Bea")
    blocked, rows = app.stored()[0].identity, app.outcomes(1)
    for process in (app, App(tmp_path)):  # the second has the default reply: it agrees again
        for name in ["Amir", "Bea", "Amir", "Cleo"] * 2:
            process.calls(name)
            assert process.state().promoted_candidate != blocked
    assert app.outcomes(1) == rows
    assert app.stage() == "serving"
    assert App(tmp_path).calls("Amir") == 1


def test_recovery_adds_no_model_call(tmp_path):
    app = _contradicted(App(tmp_path))
    assert app.model_calls == 1 + 3 + 1  # the last recorded, shadowed, canary
    assert app.calls("Bea") == 1  # builds version 2
    assert app.calls("Bea", "Cleo", "Bea") == 3  # its window
    assert app.stage() == "serving"
    assert app.calls("Bea", "Cleo", "Bea") == 0


@pytest.mark.parametrize(
    ("first", "later"),
    [
        (["Amir"] * 6, ["Amir"] * 6),  # no input with one answer is left
        (["Amir", "Bea"] * 3, ["Bea"]),  # four rows of the other input, not six
    ],
)
def test_without_enough_evidence_the_model_keeps_answering(tmp_path, caplog, first, later):
    app = App(tmp_path, min_rows=6)
    app.calls(*first)
    app.replies["Amir"] = "changed"
    assert app.call("Amir") == "changed"
    assert app.calls(*later) == len(later)
    assert (len(app.stored()), app.stage()) == (1, "shadowing")
    assert _warnings(caplog) == [_two_answers(1, 1 if len(set(first)) == 1 else 2)]


def test_rebuilds_once_and_again_after_a_second_contradiction(tmp_path):
    app = _contradicted(App(tmp_path))
    app.calls("Bea", "Amir", "Amir", "Bea", "Amir")
    assert app.answers() == [ALL, ["Bea", "Cleo"]]

    app.replies["Cleo"] = "changed"
    app.calls("Cleo", "Bea", "Bea", "Bea")
    assert app.answers() == [ALL, ["Bea", "Cleo"], ["Bea"]]
    app.calls("Bea", "Bea", "Bea")
    assert app.stage() == "serving"
    assert app.calls("Bea") == 0
    assert app.calls("Amir", "Cleo") == 2


def test_rebuild_equal_to_an_older_lookup_needs_a_fresh_window(tmp_path):
    app = App(tmp_path, min_rows=6)
    app.calls(*["Bea", "Cleo"] * 3)
    app.calls("Bea", "Cleo")
    assert app.outcomes(1) == ["match"] * 2
    for _ in range(3):
        app.corpus.append("greet", '{"name":"Amir"}', '{"greeting":"hello"}', True)
    app.build()
    app.replies["Amir"] = "changed"
    app.calls("Amir")
    assert app.answers() == [["Bea", "Cleo"], ALL, ["Bea", "Cleo"]]
    assert app.stored()[0].identity == app.stored()[2].identity

    app.calls("Bea", "Cleo")
    assert app.stage() == "shadowing"
    app.calls("Bea")
    assert app.stage() == "serving"


def test_contradicted_replacement_is_rebuilt_while_the_promoted_lookup_serves(tmp_path):
    app = _serving(App(tmp_path))
    promoted = app.state().promoted_candidate
    assert App(tmp_path, auto_advance=False).calls(*["Dara", "Eve"] * 3) == 6
    app.build()
    app.replies["Dara"] = "changed"
    assert app.call("Dara") == "changed"
    assert app.answers()[1:] == [[*ALL, "Dara", "Eve"], [*ALL, "Eve"]]
    assert app.calls(*ALL) == 0
    assert (app.stage(), app.state().promoted_candidate) == ("serving", promoted)

    assert app.calls("Eve", "Eve", "Eve") == 3
    assert app.state().promoted_candidate == app.stored()[2].identity
    assert app.calls(*ALL, "Eve") == 0
    assert app.calls("Dara") == 1


@both_apps
def test_second_rebuild_in_a_row_does_not_report_the_promoted_lookup_as_lost(
    tmp_path, caplog, app_type
):
    app = _serving(app_type(tmp_path))
    promoted = app.state().promoted_candidate
    recorder = app_type(tmp_path, auto_advance=False)
    assert recorder.calls("Dara", "Eve", "Dara", "Eve", "Eve") == 5
    assert app.calls("Dara") == 1
    assert app.answers()[1:] == [[*ALL, "Dara", "Eve"]]
    app.replies["Dara"] = "changed"
    assert app.call("Dara") == "changed"
    assert app.answers()[2:] == [[*ALL, "Eve"]]
    assert (app.stage(), app.state().promoted_candidate) == ("serving", promoted)
    assert app.calls(*ALL) == 0
    assert NOT_LOADED not in _warnings(caplog)


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM candidates WHERE version = 1",
        "UPDATE candidates SET candidate = replace(candidate, 'hello', 'jello') WHERE version = 1",
    ],
    ids=["no-copy", "copy-does-not-load"],
)
def test_promoted_lookup_without_a_copy_that_runs_is_reported(tmp_path, caplog, damage):
    app = _serving(App(tmp_path))
    assert App(tmp_path, auto_advance=False).calls(*["Dara", "Eve"] * 3) == 6
    app.build()
    with closing(sqlite3.connect(app.state_path)) as db, db:
        assert db.execute(damage).rowcount == 1
    app.replies["Dara"] = "changed"
    app.calls("Dara")  # contradicts version 2, which is rebuilt
    assert app.calls("Amir") == 1
    assert app.stage() == "serving"
    assert NOT_LOADED in _warnings(caplog)


def test_recovery_continues_after_a_restart(tmp_path):
    _contradicted(App(tmp_path))
    app = App(tmp_path)
    app.calls("Bea")
    assert app.answers() == [ALL, ["Bea", "Cleo"]]
    app.calls("Bea")
    app = App(tmp_path)
    app.calls("Bea", "Cleo")
    assert app.stage() == "serving"
    assert app.calls("Bea", "Cleo") == 0
    assert len(app.stored()) == 2


def test_other_process_adopts_the_stored_rebuild(tmp_path):
    app, other = _serving(App(tmp_path)), App(tmp_path)
    assert other.calls("Amir") == 0
    app.replies["Amir"] = "changed"
    app.canary("Amir")
    app.calls("Bea")
    assert other.crystals.get("greet").version == 1

    other.calls("Bea")
    current = other.crystals.get("greet")
    assert (current.version, current.identity) == (2, app.stored()[1].identity)
    other.calls("Bea", "Cleo", "Bea")
    assert other.stage() == "serving"
    assert len(app.stored()) == 2


def test_contradiction_and_demotion_are_stored_together(tmp_path, monkeypatch, caplog):
    def failing(store, route, row):
        raise OSError("disk full")

    app = _serving(App(tmp_path))
    before = app.state()
    app.replies["Amir"] = "changed"
    with monkeypatch.context() as patch:
        patch.setattr(StateStore, "append_history", failing)
        app.canary("Amir")
    assert "canary comparison for 'greet' failed (OSError)" in caplog.text
    assert app.recorded("Amir") == ["hello"] * 3
    assert app.state() == before


def test_failed_recording_in_shadow_does_not_cost_the_answer(tmp_path, monkeypatch, caplog):
    def failing(store, route, ts, input_json, output_json, validated):
        raise OSError(f"disk full: {input_json} {output_json}")

    app = _shadowing(App(tmp_path))
    app.replies["Amir"] = "changed"
    with monkeypatch.context() as patch:
        patch.setattr(StateStore, "append_corpus", failing)
        assert app.call("Amir") == "changed"
    assert "was not recorded (OSError)" in caplog.text
    assert "Amir" not in caplog.text and "changed" not in caplog.text
    assert app.recorded("Amir") == ["hello"] * 3

    assert app.call("Amir") == "changed"
    assert app.recorded("Amir") == ["hello"] * 3 + ["changed"]


def test_unloadable_rebuild_recovers_in_spite_of_the_recorded_contradiction(tmp_path):
    _rebuild_serves(_contradicted(App(tmp_path)))
    with closing(sqlite3.connect(tmp_path / "state.db")) as db, db:
        db.execute("UPDATE candidates SET candidate = replace(candidate, 'hello', 'jello')")

    app = App(tmp_path)
    app.calls("Bea")
    assert app.state().history[-1].to == "shadowing"
    assert app.answers()[2:] == [["Bea", "Cleo"]]
    app.calls("Bea", "Cleo", "Bea")
    assert app.stage() == "serving"
    assert app.calls("Bea", "Cleo") == 0


def test_without_auto_advance_contradictions_are_only_recorded(tmp_path):
    _shadowing(App(tmp_path))
    app = App(tmp_path, auto_advance=False)
    app.replies["Amir"] = "changed"
    app.calls("Amir", "Bea", "Bea", "Bea")
    assert app.recorded("Amir") == ["hello"] * 3 + ["changed"]
    assert app.recorded("Bea") == ["hello"] * 6
    assert (len(app.stored()), app.stage()) == (1, "shadowing")


@both_apps
def test_an_input_with_two_answers_does_not_block_the_first_lookup(tmp_path, app_type):
    app = app_type(tmp_path, min_rows=6, min_window=None)
    assert app.call("Amir") == "hello"
    app.replies["Amir"] = "changed"
    assert app.call("Amir") == "changed"
    app.calls(*["Bea"] * 6)
    assert (app.stage(), app.answers()) == ("shadowing", [["Bea"]])
    app.calls("Bea")
    assert app.stage() == "serving"
    assert app.calls("Bea") == 0
    assert app.calls("Amir") == 1
    assert app.call("Amir") == "changed"


@both_apps
def test_a_second_answer_before_serving_keeps_the_input_with_the_function(tmp_path, app_type):
    app = app_type(tmp_path, min_rows=6, min_window=None)
    app.calls(*["Amir", "Bea"] * 3)
    assert (app.stage(), app.answers()) == ("shadowing", [["Amir", "Bea"]])
    app.replies["Amir"] = "changed"
    assert app.call("Amir") == "changed"
    assert app.stage() == "shadowing"

    app.calls("Bea", "Bea", "Bea")  # six rows of inputs with one answer: the lookup is rebuilt
    assert (app.stage(), app.answers()[1:]) == ("shadowing", [["Bea"]])
    app.calls("Bea")
    assert app.stage() == "serving"
    assert app.calls("Bea") == 0
    assert app.calls("Amir") == 1
    assert app.call("Amir") == "changed"


@both_apps
def test_two_answers_are_logged_once_and_counted_in_the_report(
    tmp_path, monkeypatch, caplog, app_type
):
    app = app_type(tmp_path, min_rows=100)
    app.calls("Bea", "Bea", "Amir", "Cleo")
    assert _warnings(caplog) == []
    app.replies |= {"Amir": "changed", "Cleo": "changed"}
    app.calls("Amir")
    assert _warnings(caplog) == [_two_answers(1, 2)]
    app.calls("Cleo", "Amir")
    app_type(tmp_path, min_rows=100).calls("Bea")
    assert _warnings(caplog) == [_two_answers(1, 2)]

    [row] = crystallization_report(state_path=app.state_path)
    assert (row.two_answer_inputs, row.repeated_inputs) == (2, 3)
    assert render_report([row]).endswith("\nrepeated inputs with two answers: greet 2 of 3")

    caplog.clear()
    monkeypatch.setattr(dispatch, "_warned", set())  # as in a new process
    app_type(tmp_path, min_rows=100).calls("Bea", "Bea")
    assert _warnings(caplog) == [_two_answers(2, 3)]


@both_apps
def test_steady_function_has_no_warning_and_no_counts(tmp_path, caplog, app_type):
    app = app_type(tmp_path, min_rows=6)
    app.calls(*["Amir", "Bea"] * 3)
    assert _warnings(caplog) == []
    [row] = crystallization_report(state_path=app.state_path)
    assert (row.two_answer_inputs, row.repeated_inputs) == (None, None)
    assert "two answers" not in render_report([row])
