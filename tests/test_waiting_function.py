"""A model-written function waits beside the table of recorded answers and changes nothing of it.
Once its own evidence is accepted, it answers what the table declines (hermetic)."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Route,
    Stage,
    crystallization_report,
    generate_candidate,
    read_calls,
    read_corpus,
    read_ledger,
    render_report,
    serve,
    shadow_window,
    wait_for_comparisons,
)
from ai_crystallization.build import is_lookup
from ai_crystallization.lifecycle import advance_persisted, candidate_window, demote_persisted
from ai_crystallization.state import RECENT_CANDIDATES, RouteState, StateStore, StoredCandidate

pytestmark = pytest.mark.unit


class In(BaseModel):
    n: int


class Out(BaseModel):
    value: int


ROUTE = Route("double", In, Out, "Double n.")
GOOD = 'def answer(data):\n    return {"value": data["n"] * 2}\n'
SOME = (
    'def answer(data):\n    if data["n"] > 900:\n        return None\n'
    '    return {"value": data["n"] * 2}\n'
)
WRONG = 'def answer(data):\n    return {{"value": 0 if data["n"] == {bad} else data["n"] * 2}}\n'
RAISES = 'def answer(data):\n    1 // (data["n"] - {bad})\n    return {{"value": data["n"] * 2}}\n'
FIRST = [1, 2, 3, 4, 5]


class App:
    """One process. Another App on the same root is another process, or a restart."""

    def __init__(self, root: Path, route: Route = ROUTE, **settings) -> None:
        self.root, self.route, self.settings = root, route, settings
        self.path = root / "state.db"
        self.crystals = CrystalRegistry()
        self.draw = 0.99
        self.said: dict[int, int] = {}  # live answers that are not n * 2
        self.live_calls = 0

    def _live(self, payload: In) -> Out:
        self.live_calls += 1
        return Out(value=self.said.get(payload.n, payload.n * 2))

    def call(self, *numbers: int) -> tuple[str, str | None]:
        """Call once per number, and give the source and the kind on the last call row."""
        for n in numbers:
            serve(
                self.route,
                In(n=n),
                state_path=self.path,
                crystals=self.crystals,
                live=self._live,
                canary_rng=lambda: self.draw,
                **self.settings,
            )
            wait_for_comparisons()
        row = read_calls(self.path)[-1]
        return row.source, row.crystal_kind

    def generate(self, source: str = GOOD) -> Crystal:
        result = generate_candidate(
            self.route,
            state_path=self.path,
            crystals=self.crystals,
            model=lambda *, system, prompt: source,
            error_limit=self.settings.get("error_limit"),
        )
        assert result.crystal is not None, result.reason
        return result.crystal

    def current(self) -> Crystal | None:
        return self.crystals.get(self.route.key)

    def waiting(self) -> Crystal | None:
        return self.crystals.waiting(self.route.key)

    def store(self) -> StateStore:
        store = StateStore(self.path)
        store.load()
        return store

    def state(self) -> RouteState | None:
        return self.store().get_route(self.route.key)

    def stored(self) -> list[StoredCandidate]:
        return self.store().read_candidates(self.route.key)

    def shadowed(self) -> list[tuple[str, str | None]]:
        return [(row.outcome, row.candidate) for row in read_ledger(self.path)]


def _serving(app: App) -> App:
    """The first table comes from 1 to 5, called four times, and serves after one match."""
    app.call(*FIRST * 4)
    assert (app.state().stage, app.waiting()) == ("shadowing", None)
    app.call(1)
    assert app.state().promoted_candidate == app.current().identity
    assert is_lookup(app.current())
    return app


def _both(app: App) -> tuple[str, str]:
    """The identities of a promoted table and of the function accepted beside it."""
    table, function = _serving(app).current().identity, app.generate(SOME).identity
    app.call(*range(100, 120))
    assert (app.state().promoted_candidate, app.state().accepted_function) == (table, function)
    return table, function


def test_first_table_is_built_and_serves_while_a_function_waits(tmp_path):
    app = App(tmp_path)
    app.call(*FIRST)
    function = app.generate()
    assert (app.current(), app.waiting()) == (None, function)
    app.call(*FIRST * 3)
    assert app.state().stage == "shadowing"
    app.call(1)
    assert app.state().promoted_candidate == app.current().identity != function.identity
    assert app.call(1) == ("crystal", "table")
    assert app.waiting() is function


def test_serving_table_learns_a_new_input_while_a_function_waits(tmp_path):
    app = _serving(App(tmp_path))
    function = app.generate()
    app.call(6, 6, 6)
    assert [row.source is None for row in app.stored()] == [True, False, True]
    assert app.call(6) == ("model", None)
    assert app.call(6) == ("crystal", "table")
    assert app.waiting() is function


# Words mark where a run may register its function; "restart" and "canary" act in every run.
SEQUENCE = [
    *(FIRST + ["recorded"] + FIRST * 3),
    *["shadowing", 1, 7],  # promoted at 1
    *[8, 8, 6, 6, 6, "rebuilt"],  # a table with 6 gathers matches
    *[8, 9, 6, 8, 6],  # declined once, it is replaced by a table with 8
    *["restart", 7, 7, 7, 1, 8],  # and that one by a table with 7
    *["canary", 1, 2, 10, 10, "restart", 10, 2, 11, 3, 11, 11, 10, 11, 4, 1, 10],
]


def _run(root: Path, at: str | None = None, source: str = "") -> tuple[App, list[dict]]:
    root.mkdir()
    app, seen = App(root), []
    for step in SEQUENCE:
        if step == "restart":
            said = app.said
            app = App(root)
            app.said = said
        elif step == "canary":  # the next call is compared, and the model has changed its mind
            app.draw, app.said = 0.0, {1: 77}
        elif isinstance(step, str):
            if step == at:
                app.generate(source)
        else:
            last = app.call(step)
            app.draw = 0.99
            seen.append(_observed(app) | {"input": step, "last call": last})
    return app, seen


def _observed(app: App) -> dict:
    """All that a waiting function must not change. Only version numbers are left out."""
    state = app.state()
    return {
        "stage": state and state.stage,
        "promoted": state and state.promoted_candidate,
        "history": [
            (row.from_stage, row.to, re.sub(r"version \d+", "version", row.evidence), row.cause)
            for row in (state.history if state else [])
        ],
        "tables": [row.table for row in app.stored() if row.source is None],
        "current": app.current() and app.current().identity,
        "shadow": [
            (row.outcome, row.candidate, row.input_json, row.live_output_json)
            for row in read_ledger(app.path)
            if "source_output" not in (row.candidate or "")
        ],
        "serving": [(row.outcome, row.candidate) for row in read_ledger(app.path, "serving")],
        "corpus": [
            (row.input_json, row.output_json, row.validated)
            for row in read_corpus("double", app.path)
        ],
        "live calls": sum(row.source == "model" for row in read_calls(app.path)),
    }


@pytest.mark.parametrize("source", [WRONG, RAISES], ids=["wrong", "raises"])
@pytest.mark.parametrize(("at", "bad"), [("recorded", 7), ("shadowing", 7), ("rebuilt", 9)])
def test_waiting_function_changes_nothing_of_the_table(tmp_path, at, bad, source):
    _, without = _run(tmp_path / "without")
    app, beside = _run(tmp_path / "with", at, source.format(bad=bad))
    for expected, found in zip(without, beside, strict=True):
        assert found == expected

    assert {row[3].value for row in without[-1]["history"]} >= {"replacement", "canary_diff"}
    assert len(without[-1]["tables"]) >= 4
    window = candidate_window(app.path, "double", app.waiting().identity)
    assert window.diffs
    rows = [outcome for outcome, candidate in app.shadowed() if candidate == window.candidate]
    first_bad = next(i for i, outcome in enumerate(rows) if outcome != "match")
    assert first_bad < 20


def test_generating_changes_neither_the_table_nor_the_route(tmp_path):
    for stage, numbers in (("shadowing", FIRST * 4), ("serving", [*FIRST * 4, 1])):
        app = App(tmp_path / stage)
        app.call(*numbers)
        assert app.state().stage == stage
        table, before = app.current(), app.state()
        function = app.generate()
        assert app.current() is table
        assert app.waiting() is function
        assert app.state() == before


def test_each_candidate_is_counted_on_its_own_and_no_live_call_is_added(tmp_path):
    app = App(tmp_path)
    app.call(*FIRST * 4)
    table, function = app.current().identity, app.generate().identity
    before = app.live_calls
    app.call(9)
    assert app.shadowed() == [("match", function), ("miss", table)]  # the table's row is last
    app.call(1)
    assert app.shadowed()[2:] == [("match", function), ("match", table)]
    assert app.live_calls == before + 2
    assert app.state().promoted_candidate == table

    assert app.call(1) == ("crystal", "table")
    assert app.live_calls == before + 2
    app.draw = 0.0
    assert app.call(1) == ("crystal", "table")
    assert app.live_calls == before + 3  # the canary's
    assert len(app.shadowed()) == 4
    app.call(9)
    assert app.live_calls == before + 4
    assert app.shadowed()[4:] == [("match", function)]
    assert candidate_window(app.path, "double", function).matches == 3
    assert candidate_window(app.path, "double", table).matches == 1


def test_function_beside_a_table_is_accepted_at_its_20th_match(tmp_path):
    app = _serving(App(tmp_path, error_limit=0))
    table, function = app.current(), app.generate()
    for _ in range(25):
        assert app.call(1) == ("crystal", "table")
    assert candidate_window(app.path, "double", function.identity).matches == 0
    for n in range(100, 119):
        assert app.call(n) == ("model", None)
    before = app.state()
    assert candidate_window(app.path, "double", function.identity).matches == 19
    assert (before.promoted_candidate, before.accepted_function) == (table.identity, None)
    app.call(119)
    assert app.state() == replace(before, accepted_function=function.identity)
    assert (app.current(), app.waiting()) == (table, function)
    assert app.call(500) == ("crystal", "model_written")


def test_function_alone_is_promoted_at_its_20th_match(tmp_path):
    app = App(tmp_path, error_limit=0)
    app.call(*FIRST)
    function = app.generate().identity
    app.call(*range(100, 119))
    assert app.state() is None
    assert len(read_corpus("double", app.path)) == 24
    app.call(119)
    assert app.state().promoted_candidate == function
    assert [row.to for row in app.state().history] == ["shadowing", "serving"]
    assert app.call(999) == ("crystal", "model_written")

    app.draw, app.said = 0.0, {500: 7}
    app.call(500)
    assert (app.state().stage, app.state().promoted_candidate) == ("shadowing", None)
    app.call(*range(200, 225))
    assert app.state().stage == "shadowing"


def test_table_answers_first_then_the_function_then_the_model(tmp_path):
    app = App(tmp_path, error_limit=0)
    _both(app)
    before = app.live_calls
    assert app.call(1) == ("crystal", "table")
    assert app.call(500) == ("crystal", "model_written")
    assert app.call(501) == ("crystal", "model_written")
    assert app.live_calls == before
    assert app.call(950) == ("model", None)

    [report] = crystallization_report(state_path=app.path)
    assert (report.table_calls, report.model_written_calls) == (1, 2)
    [line] = [
        line for line in render_report([report]).splitlines() if line.startswith("answers by")
    ]
    assert line == (
        f"answers by source: double 1 table, 2 model-written function, {report.model_calls} model"
    )


def test_table_learns_what_the_accepted_function_declines(tmp_path):
    app = App(tmp_path, error_limit=0)
    table, function = _both(app)
    app.call(*[950] * 4)
    assert app.state().promoted_candidate == app.current().identity != table
    assert app.state().accepted_function == function
    new = App(tmp_path, error_limit=0)
    for each in (app, new):
        assert each.call(950) == ("crystal", "table")
        assert each.call(500) == ("crystal", "model_written")
    assert new.live_calls == 0


def test_contradicted_function_is_silent_for_good_and_the_table_serves_on(tmp_path):
    app = App(tmp_path, error_limit=0)
    _, function = _both(app)
    before = app.state()
    app.draw, app.said = 0.0, {500: 7}
    assert app.call(500) == ("crystal", "model_written")
    assert app.shadowed()[-1] == ("canary_diff", function)
    assert app.state() == before
    app.draw = 0.99
    for each in (app, App(tmp_path, error_limit=0)):
        assert each.call(1) == ("crystal", "table")
        for n in range(200, 225):
            assert each.call(n) == ("model", None)
    assert candidate_window(app.path, "double", function).matches == 70
    assert app.state() == before


def test_table_disagreement_silences_the_function_until_the_route_serves_again(tmp_path):
    app = App(tmp_path, error_limit=0)
    _both(app)
    app.draw, app.said = 0.0, {1: 77}
    app.call(1)
    app.draw, app.said = 0.99, {}
    state = app.state()
    assert (state.stage, state.promoted_candidate, state.held) == ("shadowing", None, False)
    assert state.history[-1].cause.value == "canary_diff"
    assert app.call(500) == ("model", None)
    app.call(2)
    assert app.state().stage == "serving"
    assert app.call(500) == ("crystal", "model_written")
    assert app.call(2) == ("crystal", "table")


def test_demotion_by_hand_silences_the_function_until_a_promotion_by_hand(tmp_path):
    app = App(tmp_path, error_limit=0)
    table, _ = _both(app)
    demote_persisted(app.store(), "double", Stage.SERVING)
    assert app.call(1) == ("model", None)
    assert app.call(500) == ("model", None)
    window = candidate_window(app.path, "double", table)
    advance_persisted(app.store(), "double", Stage.SHADOWING, window=window)
    assert app.call(500) == ("crystal", "model_written")


def _join(app: App, function: str) -> None:
    """A table is built from what the promoted `function` declines, and takes its place."""
    early = App(app.root, **app.settings)
    assert early.call(500) == ("crystal", "model_written")
    app.call(950, 950, 950)
    assert is_lookup(app.current())
    assert app.state().promoted_candidate == function
    assert app.call(500) == ("crystal", "model_written")
    app.call(950)
    assert app.state().promoted_candidate == app.current().identity
    assert app.state().accepted_function == function
    for each in (app, early, App(app.root, **app.settings)):
        before = each.live_calls
        assert each.call(950) == ("crystal", "table")
        assert each.call(501) == ("crystal", "model_written")
        assert each.live_calls == before


def test_table_built_later_joins_the_function_that_served_alone(tmp_path):
    app = App(tmp_path, error_limit=0)
    app.call(*FIRST)
    function = app.generate(SOME).identity
    app.call(*range(100, 120))
    assert app.state().promoted_candidate == function
    _join(app, function)


def test_function_that_replaced_the_table_in_an_older_store_is_joined_by_a_new_table(tmp_path):
    app = _serving(App(tmp_path))
    function = app.generate(SOME).identity
    store = app.store()
    store.append_candidate(app.stored()[-1].model_copy(update={"version": 3}))
    store.set_promoted_candidate("double", function)
    store.persist()
    with closing(sqlite3.connect(app.path)) as db, db:
        db.execute("ALTER TABLE routes DROP COLUMN accepted_function")

    app = App(tmp_path)
    assert app.call(500) == ("crystal", "model_written")
    assert app.current().identity == function
    _join(app, function)


def test_accepted_function_answers_in_every_process_beside_the_newest_table(tmp_path):
    app = _serving(App(tmp_path, error_limit=0))
    early = App(tmp_path, error_limit=0)  # it never loads the waiting function
    early.call(1)
    function = app.generate().identity
    late = App(tmp_path, error_limit=0)
    late.call(1)
    assert (early.waiting(), late.waiting().identity) == (None, function)
    app.call(6, 6, 6, 6, *range(100, 116))
    assert app.state().accepted_function == function
    assert [row.source is None for row in app.stored()] == [True, False, True]
    for other in (early, late, App(tmp_path, error_limit=0)):
        assert other.call(998) == ("crystal", "model_written")
        assert other.call(999) == ("crystal", "model_written")
        assert other.call(6) == ("crystal", "table")
        assert other.live_calls == 0


def test_waiting_function_and_its_count_survive_a_restart_below_many_tables(tmp_path):
    app = _serving(App(tmp_path, error_limit=0))
    function = app.generate()
    app.call(*range(100, 110))
    [table, _] = app.stored()
    for version in range(3, 5 + RECENT_CANDIDATES):
        app.store().append_candidate(table.model_copy(update={"version": version}))

    app = App(tmp_path, error_limit=0)
    app.call(*range(110, 119))
    assert (app.waiting().identity, app.waiting().version) == (function.identity, 2)
    assert app.state().promoted_candidate == table.identity
    app.call(119)
    assert app.state().accepted_function == function.identity
    assert app.state().promoted_candidate == table.identity


def test_function_that_alone_shadows_in_an_older_store_is_promoted(tmp_path):
    app = App(tmp_path, error_limit=0)
    app.call(*FIRST)
    function = app.generate().identity
    store = app.store()
    store.set_stage("double", Stage.SHADOWING.value)
    store.persist()
    with closing(sqlite3.connect(app.path)) as db, db:
        db.execute("DROP INDEX candidates_kind")

    app = App(tmp_path, error_limit=0)
    app.call(*range(100, 119))
    assert (app.current().identity, app.waiting()) == (function, None)
    assert app.state().stage == "shadowing"
    app.call(119)
    assert app.state().promoted_candidate == function
    with closing(sqlite3.connect(app.path)) as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name = 'candidates_kind'").fetchone()


def _by_hand(payload: In) -> Out:
    return Out(value=payload.n + payload.n)


def test_hand_registered_candidate_and_function_replace_each_other(tmp_path):
    app = App(tmp_path)
    app.call(*FIRST)
    app.generate()
    by_hand = app.crystals.register(Crystal("double", _by_hand))
    assert (app.current(), app.waiting()) == (by_hand, None)

    app = App(tmp_path / "other")
    app.call(*FIRST)
    app.crystals.register(Crystal("double", _by_hand))
    function = app.generate()
    assert (app.current(), app.waiting()) == (function, None)


def test_redacting_route_keeps_one_place(tmp_path):
    app = App(tmp_path, Route("double:redacted", In, Out, "Double n.", redact=lambda value: value))
    app.call(*FIRST)
    function = app.generate()
    assert (app.current(), app.waiting()) == (function, None)


def test_window_set_by_the_caller_counts_for_the_function(tmp_path):
    app = App(tmp_path, error_limit=0, min_window=2)
    app.call(*FIRST)
    function = app.generate().identity
    app.call(100)
    assert app.state() is None
    app.call(101)
    assert app.state().promoted_candidate == function


def test_function_promoted_by_hand_answers(tmp_path):
    app = _serving(App(tmp_path, error_limit=0))
    function = app.generate().identity
    app.settings = {"auto_advance": False, "error_limit": 0}
    app.call(100)
    window = shadow_window(app.path, "double")
    assert (window.candidate, window.matches) == (function, 1)
    store = app.store()
    demote_persisted(store, "double", Stage.SERVING)
    advance_persisted(store, "double", Stage.SHADOWING, window=window, min_window=1, error_limit=0)
    assert app.call(101) == ("crystal", "model_written")


def test_waiting_function_does_not_end_a_demotion_by_hand(tmp_path):
    app = _serving(App(tmp_path, error_limit=0))
    app.settings = {"min_window": 2, "error_limit": 0}
    function = app.generate().identity
    demote_persisted(app.store(), "double", Stage.SERVING)
    app.call(*range(100, 105))

    window = candidate_window(app.path, "double", function)
    assert (window.matches, window.clean) == (5, True)
    assert (app.state().stage, app.state().held) == ("shadowing", True)
    assert app.waiting() is not None

    advance_persisted(
        app.store(), "double", Stage.SHADOWING, window=window, min_window=2, error_limit=0
    )
    assert app.call(105) == ("crystal", "model_written")


def test_the_two_candidates_keep_their_own_verdicts():
    crystals, checked = CrystalRegistry(), []
    current = crystals.register(Crystal("double", _by_hand))
    function = crystals.register(Crystal("double", _by_hand), store=lambda _: None, waiting=True)
    for crystal in (current, function) * 2:
        assert crystals.admits(crystal, lambda: checked.append(crystal) is None)
    assert checked == [current, function]
