"""`error_limit`: a model-written function comes on at one of four looks, is switched off when its
last 20 comparisons differ too often, and may differ from the record as often (hermetic)."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    GenerateResult,
    Route,
    Stage,
    cli,
    crystallize,
    generate_candidate,
    read_calls,
    serve,
    wait_for_comparisons,
)
from ai_crystallization.build import (
    ShadowEntryRefused,
    _from_source,
    enter_shadow,
    may_shadow,
    open_candidates,
)
from ai_crystallization.corpus import CorpusRow
from ai_crystallization.lifecycle import advance_persisted, candidate_window, demote_persisted
from ai_crystallization.replay import replay_corpus
from ai_crystallization.shadow import ShadowRow, append_row
from ai_crystallization.state import (
    LARGEST_LIMIT,
    MAX_TRIES,
    SMALLEST_LIMIT,
    RouteState,
    StateStore,
    error_limit_looks,
)

pytestmark = pytest.mark.unit


class In(BaseModel):
    n: int


class Out(BaseModel):
    value: int


ROUTE = Route("double", In, Out, "Double n.")
# Declines above 900: a call with such a number adds no comparison, but the route is advanced.
RULE = (
    'def answer(data):\n    if data["n"] > 900:\n        return None\n'
    '    return {"value": data["n"] * 2}\n'
)
OTHER_RULE = RULE.replace('data["n"] * 2', '2 * data["n"]')
FIRST = [1, 2, 3, 4, 5]


class App:
    """One process. Another App on the same root is another process, or a restart."""

    def __init__(self, root: Path, **settings) -> None:
        self.root, self.settings = root, settings
        self.path = root / "state.db"
        self.crystals = CrystalRegistry()
        self.draw = 0.99
        self.said: dict[int, int] = {}  # live answers that are not n * 2
        self.answered, self.declined = itertools.count(100), itertools.count(1000)
        self.rule = ""

    def call(self, *numbers: int) -> str | None:
        """Call once per number, and give the kind on the last call row; None is the model."""
        for n in numbers:
            self.ask(n)
            wait_for_comparisons()
        return read_calls(self.path)[-1].crystal_kind

    def ask(self, n: int) -> None:
        serve(
            ROUTE,
            In(n=n),
            state_path=self.path,
            crystals=self.crystals,
            live=lambda payload: Out(value=self.said.get(payload.n, payload.n * 2)),
            canary_rng=lambda: self.draw,
            **self.settings,
        )

    def write(self, source: str) -> GenerateResult:
        return generate_candidate(
            ROUTE,
            state_path=self.path,
            crystals=self.crystals,
            model=lambda *, system, prompt: source,
            error_limit=self.settings.get("error_limit"),
        )

    def generate(self, source: str = RULE) -> App:
        result = self.write(source)
        assert result.crystal is not None, result.reason
        self.rule = result.crystal.identity
        self.advance()  # the comparisons are counted from the first call on
        return self

    def advance(self) -> None:
        self.call(next(self.declined))

    def on(self) -> bool:
        state = self.state()
        return state is not None and self.rule in (
            state.accepted_function,
            state.promoted_candidate,
        )

    def record(self, marks: str) -> None:
        """Comparisons of the rule, "x" for a difference, made by calls that do not advance."""
        for mark in marks:
            append_row(
                self.path,
                ShadowRow(
                    0.0, "double", "diff" if mark == "x" else "match", [], candidate=self.rule
                ),
            )

    def judged(self, marks: str) -> bool:
        """Is the rule on after these comparisons?"""
        self.record(marks)
        self.advance()
        return self.on()

    def check(self, marks: str) -> None:
        """Canary comparisons of the rule: matches in bulk, each difference from a call."""
        for mark in marks:
            if mark == ".":
                row = ShadowRow(0.0, "double", "canary_match", [], candidate=self.rule)
                append_row(self.path, row, "serving")
                continue
            n = next(self.answered)
            self.draw, self.said[n] = 0.0, 7
            assert self.call(n) == "model_written"
            self.draw = 0.99

    def store(self) -> StateStore:
        store = StateStore(self.path)
        store.load()
        return store

    def state(self) -> RouteState | None:
        return self.store().get_route("double")

    def attempt(self) -> tuple[int, int, str] | None:
        found = self.store().rule_attempt("double", self.rule)
        return found and (found.compared, found.differed, found.marks)


class Decorated(App):
    """The same route as a function decorated with `@crystallize`."""

    def __init__(self, root: Path, **settings) -> None:
        super().__init__(root, **settings)

        @crystallize(
            crystals=self.crystals,
            root=root,
            name="double",
            canary_rng=lambda: self.draw,
            **settings,
        )
        def double(n: int) -> int:
            return self.said.get(n, n * 2)

        self.double = double

    def ask(self, n: int) -> None:
        self.double(n)

    def write(self, source: str) -> GenerateResult:
        reply = source.replace('"value"', '"result"')
        return generate_candidate(self.double, model=lambda *, system, prompt: reply)


BOTH = pytest.mark.parametrize("kind", [App, Decorated], ids=["serve", "crystallize"])


def _beside(root: Path, kind: type[App] = App, **settings) -> App:
    """The table of 1 to 5 serves, and a rule waits beside it."""
    app = kind(root, **settings)
    app.call(*FIRST * 4, 1)
    assert app.state().stage == "serving"
    return app.generate()


def _alone(root: Path, kind: type[App] = App, **settings) -> App:
    """A rule waits, and no table is built."""
    app = kind(root, **settings)
    app.call(*FIRST)
    return app.generate()


# The looks.


def test_the_four_looks():
    assert error_limit_looks(0.05) == ((72, 0), (114, 1), (204, 3), (306, 6))
    assert error_limit_looks(0.02) == ((180, 0), (285, 1), (510, 3), (765, 6))
    assert error_limit_looks(0.03) == ((120, 0), (190, 1), (340, 3), (510, 6))
    assert error_limit_looks(0.1) == ((36, 0), (57, 1), (102, 3), (153, 6))


@pytest.mark.parametrize(
    ("max_tries", "comparisons"),
    [
        (1, (72, 114, 204, 306)),
        (2, (87, 137, 245, 368)),
        (3, (94, 149, 266, 398)),
        (4, (98, 154, 276, 414)),
        (5, (101, 160, 286, 429)),
    ],
)
def test_a_higher_cap_on_writing_tries_makes_every_look_longer(max_tries, comparisons):
    assert error_limit_looks(0.05, max_tries) == tuple(zip(comparisons, (0, 1, 3, 6)))


def test_a_stretched_look_that_is_a_whole_number_is_not_rounded_up():
    assert 180 * 1.35 > 243  # floats would give 244
    assert error_limit_looks(0.02, 4) == ((243, 0), (385, 1), (689, 3), (1033, 6))
    assert error_limit_looks(0.02, 5) == ((252, 0), (399, 1), (714, 3), (1071, 6))


@pytest.mark.parametrize("bad", [0, 6, -1, 1.5, None])
def test_a_cap_outside_1_to_5_is_refused(bad):
    with pytest.raises(ValueError, match=f"max_tries must be from 1 to 5, not {bad}"):
        error_limit_looks(0.05, bad)


def _chance_to_come_on(limit, max_tries: int = 1) -> float:
    """The exact chance that a rule which differs in `limit` of its comparisons passes a look."""
    looks, share = error_limit_looks(limit, max_tries), float(limit)
    still_off, chance, before = {0: 1.0}, 0.0, 0  # differences so far -> chance
    for n, allowed in looks:
        step, after = n - before, {}
        for differed, weight in still_off.items():
            for more in range(min(step, looks[-1][1] - differed) + 1):
                p = math.comb(step, more) * share**more * (1 - share) ** (step - more)
                after[differed + more] = after.get(differed + more, 0.0) + weight * p
        chance += sum(weight for differed, weight in after.items() if differed <= allowed)
        still_off = {differed: weight for differed, weight in after.items() if differed > allowed}
        before = n
    return chance


def test_a_rule_at_its_limit_comes_on_with_a_chance_below_five_percent():
    """Between two limits at which a look moves, the looks stay and the chance only falls as the
    limit rises. So the limits at which a look moves, and the smallest, stand for all of them."""
    smallest, largest = Fraction(str(SMALLEST_LIMIT)), Fraction(str(LARGEST_LIMIT))
    assert (smallest, largest) == (Fraction(1, 200), Fraction(3, 10))
    moves = {
        Fraction(comparisons) / n
        for comparisons in ("3.6", "5.7", "10.2", "15.3")
        for n in range(1, math.ceil(Fraction(comparisons) / smallest) + 1)
    }
    limits = {smallest, largest, *(at for at in moves if smallest <= at <= largest)}
    assert len(limits) > 5000
    worst = max(limits, key=_chance_to_come_on)
    assert _chance_to_come_on(worst) < 0.05, worst


@pytest.mark.parametrize("max_tries", [1, 2, 3, 4, 5])
def test_all_tries_together_are_no_riskier_than_one_unstretched_try(max_tries):
    """Each try is a rule that differs exactly as often as the limit, judged on comparisons of its
    own. The grid is every limit from 0.5% to 30% in steps of 0.05%, both ends included."""
    limits = [Fraction(step, 2000) for step in range(10, 601)]
    assert (limits[0], limits[-1]) == (Fraction(str(SMALLEST_LIMIT)), Fraction(str(LARGEST_LIMIT)))
    for limit in limits:
        all_stay_off = (1 - _chance_to_come_on(limit, max_tries)) ** max_tries
        assert all_stay_off >= 1 - _chance_to_come_on(limit), limit


@pytest.mark.parametrize("min_window", [None, 1, 500])
def test_with_one_difference_the_rule_comes_on_after_160_comparisons(tmp_path, min_window):
    app = _beside(tmp_path, error_limit=0.05)
    app.settings["min_window"] = min_window
    assert not app.judged("x" + "." * 99)
    assert not app.judged(".")
    assert not app.judged("." * 58)
    assert app.attempt()[:2] == (159, 1)
    assert app.judged(".")
    assert app.call(next(app.answered)) == "model_written"


def test_without_a_difference_the_rule_comes_on_after_101_comparisons(tmp_path):
    app = _beside(tmp_path, error_limit=0.05)
    assert not app.judged("." * 100)
    assert app.judged(".")


def test_a_look_judges_its_own_comparisons_when_later_ones_are_recorded(tmp_path):
    late = _beside(tmp_path, error_limit=0.05)
    assert not late.judged("." * 100 + "x" * 2 + "." * 60)


@pytest.mark.parametrize("setup", [_beside, _alone])
def test_differences_before_the_rule_came_on_do_not_switch_it_off(tmp_path, setup):
    app = setup(tmp_path, error_limit=0.05)
    assert app.judged("." * 101 + "x" * 5)
    app.check("x")
    assert app.on()


def test_over_every_allowance_the_rule_stays_off_and_a_new_reply_starts_at_zero(tmp_path):
    app = _beside(tmp_path, error_limit=0.05)
    for marks in (
        "x" + "." * 100,
        "x" + "." * 58,
        "xx" + "." * 124,
        "xxx" + "." * 140,
        "." * 94,
    ):
        assert not app.judged(marks)
    assert app.attempt()[:2] == (523, 7)

    app.generate(OTHER_RULE)
    assert app.attempt() == (0, 0, "")
    assert not app.judged("." * 100)
    assert app.judged(".")


def test_a_failure_blocks_the_rule_at_every_limit(tmp_path):
    app = _beside(tmp_path, error_limit=0.3)
    row = ShadowRow(0.0, "double", "candidate_failure", [], "raised", candidate=app.rule)
    append_row(app.path, row)
    assert not app.judged("." * 60)


def test_a_failure_silences_a_rule_that_is_on(tmp_path):
    app = _beside(tmp_path, error_limit=0.3)
    assert app.judged("." * 17)
    row = ShadowRow(0.0, "double", "candidate_failure", [], "raised", candidate=app.rule)
    append_row(app.path, row)
    assert app.call(next(app.answered)) is None


@BOTH
def test_at_limit_0_the_rule_needs_20_matches_and_one_difference_stops_it(tmp_path, kind):
    app = _beside(tmp_path, kind, error_limit=0)
    assert not app.judged("." * 19)
    assert app.judged(".")
    app.check("x")
    app.record("." * 80)
    assert app.call(next(app.answered)) is None
    assert app.attempt() is None


def test_at_the_smallest_limit_the_last_look_can_still_be_passed(tmp_path):
    app = _beside(tmp_path, error_limit=SMALLEST_LIMIT)
    last, allowed = error_limit_looks(SMALLEST_LIMIT, MAX_TRIES)[-1]
    store = app.store()
    with store.transaction():  # one commit for thousands of rows
        for i in range(last - 1):
            outcome = "diff" if i < allowed else "match"
            store.append_ledger(
                "shadow", "double", "", outcome, "[]", None, None, app.rule, None, None, None
            )
    app.advance()
    assert not app.on()
    assert app.judged(".")


def test_a_rule_registered_by_hand_still_needs_20_matches(tmp_path):
    app = App(tmp_path)
    app.crystals.register(Crystal("double", lambda payload: Out(value=payload.n * 2)))
    app.call(*range(100, 120))  # the first call only starts shadowing
    assert app.state().stage != "serving"
    app.call(120)
    assert app.state().stage == "serving"


# The writing tries.


def _tries_left(app: App) -> int:
    """Spend the tries the route has left on wrong rules, and count them."""
    prompts = []

    def writer(*, system: str, prompt: str) -> str:
        prompts.append(prompt)
        return RULE.replace("* 2", "* 3")

    def outcome() -> str:
        return generate_candidate(
            ROUTE, state_path=app.path, crystals=app.crystals, model=writer, error_limit=0.05
        ).outcome

    outcome()
    assert outcome() == "tries_spent"
    return len(prompts)


def test_a_rule_that_does_not_come_on_gives_no_new_tries(tmp_path):
    app = _alone(tmp_path, error_limit=0.05)
    assert not app.judged("." * 50)
    app.call(*FIRST * 4, 1)
    assert app.state().stage == "serving"  # the table
    assert not app.on()
    row = ShadowRow(0.0, "double", "candidate_failure", [], "raised", candidate=app.rule)
    append_row(app.path, row)
    app.advance()
    assert not app.on()
    assert _tries_left(app) == MAX_TRIES - 1


@pytest.mark.parametrize("setup", [_beside, _alone])
@pytest.mark.parametrize(("limit", "needed"), [(0, 20), (0.05, 101)])
def test_a_rule_that_comes_on_gives_new_tries(tmp_path, setup, limit, needed):
    app = setup(tmp_path, error_limit=limit)
    assert app.judged("." * needed)
    assert _tries_left(app) == MAX_TRIES


# The default limit, which these tests never pass.


@BOTH
@pytest.mark.parametrize(("look", "differences"), [(101, 0), (160, 1), (286, 3), (429, 6)])
def test_at_the_default_the_rule_comes_on_at_each_look(tmp_path, kind, look, differences):
    app = _alone(tmp_path, kind)
    assert not app.judged("x" * differences + "." * (look - differences - 1))
    assert app.attempt()[:2] == (look - 1, differences)
    assert app.judged(".")
    assert app.call(next(app.answered)) == "model_written"


@BOTH
def test_at_the_default_the_second_difference_in_20_switches_the_rule_off(tmp_path, kind):
    app = _beside(tmp_path, kind)
    assert app.judged("." * 101)
    app.check("x" + "." * 19 + "x")
    assert app.on()
    app.check("." * 18 + "x")
    assert not app.on()
    assert app.call(next(app.answered)) is None
    assert app.call(1) == "table"


def test_the_life_of_a_rule_at_the_default(tmp_path):
    app, prompts = App(tmp_path), []
    app.call(*range(1, 62))
    app.said = {61: 7}
    app.call(61)

    def writer(*, system: str, prompt: str) -> str:
        prompts.append(prompt)
        return RULE.replace('data["n"] * 2', '0 if data["n"] == 60 else data["n"] * 2')

    result = generate_candidate(ROUTE, state_path=app.path, crystals=app.crystals, model=writer)
    [prompt] = prompts
    assert prompt.count("\nInput: {") == 30
    assert _json(60) not in prompt
    assert _json(61) not in prompt
    assert result.outcome == "registered"
    assert "60 answered" in result.reason
    assert "1 mismatches" in result.reason
    app.rule = result.crystal.identity

    app.call(*range(100, 200))
    assert (app.on(), app.attempt()) == (False, (100, 0, "." * 100))
    app.call(200)
    assert app.on()
    assert app.call(201) == "model_written"
    app.check("x")
    assert app.on()
    app.check("x")
    assert (app.on(), app.attempt()) == (False, (0, 0, ""))
    app.call(*range(300, 400))
    assert not app.on()
    app.call(400)
    assert app.on()
    assert app.call(401) == "model_written"


# The switch-off.


@pytest.mark.parametrize(
    ("limit", "clean", "stops_at"), [(0.02, 252, 1), (0.05, 101, 2), (0.1, 51, 3)]
)
def test_too_many_differences_switch_the_rule_off(tmp_path, limit, clean, stops_at):
    app = _beside(tmp_path, error_limit=limit)
    assert app.judged("." * clean)
    before = app.state()
    app.check("x" * (stops_at - 1))
    assert app.on()
    app.check("x")
    assert not app.on()
    assert app.attempt() == (0, 0, "")
    assert app.call(next(app.answered)) is None
    assert app.call(1) == "table"
    assert app.state().history == before.history


def test_only_the_last_20_comparisons_count(tmp_path):
    app = _beside(tmp_path, error_limit=0.05)
    app.judged("." * 101)
    app.check("x" + "." * 19 + "x")
    assert app.on()
    app.check("." * 18 + "x")
    assert not app.on()


def test_a_canary_comparison_that_ends_after_the_switch_off_does_not_count(tmp_path):
    app = _beside(tmp_path, error_limit=0.05)
    app.judged("." * 101)
    app.check("xx" + "." * 3)
    assert app.attempt() == (0, 0, "")


def test_differences_in_shadow_comparisons_switch_the_rule_off_too(tmp_path):
    app = _beside(tmp_path, error_limit=0.05)
    app.judged("." * 101)
    assert app.judged("x")
    assert not app.judged("x")


def test_a_new_attempt_after_the_switch_off_and_a_restart(tmp_path):
    app = _beside(tmp_path, error_limit=0.05)
    app.judged("." * 101)
    app.check("xx")
    again = App(tmp_path, error_limit=0.05)
    again.rule, again.declined = app.rule, itertools.count(2000)
    assert not again.judged("." * 100)
    assert again.judged(".")
    assert again.call(next(again.answered)) == "model_written"


def test_a_rule_stopped_at_limit_0_gets_a_new_attempt_above_it(tmp_path):
    early = App(tmp_path, error_limit=0.05)  # it never loads the waiting rule
    early.call(*FIRST * 4, 1, 1)
    app = App(tmp_path, error_limit=0)
    app.generate()
    assert app.judged("." * 20)
    app.check("x")
    assert early.call(200) is None
    app.settings = {"error_limit": 0.05}
    app.advance()
    assert (app.on(), app.attempt()) == (False, (0, 0, ""))
    assert app.judged("." * 101)


def test_a_rule_that_serves_alone(tmp_path):
    app = _alone(tmp_path, error_limit=0.05)
    assert not app.judged("." * 100)
    assert app.judged(".")
    assert (app.state().stage, app.state().promoted_candidate) == ("serving", app.rule)
    first, stored = app.store().read_candidates("double")
    assert first.shown is not None
    assert stored.shown == first.shown
    app.check("x")
    assert app.state().stage == "serving"
    app.check("x")
    assert (app.state().stage, app.state().promoted_candidate) == ("shadowing", None)
    assert app.state().history[-1].cause.value == "canary_diff"
    assert app.attempt() == (0, 0, "")
    assert not app.judged("." * 100)
    assert app.judged(".")


def test_a_table_that_joins_the_rule_keeps_its_last_checks(tmp_path):
    app = _alone(tmp_path, error_limit=0.05, min_rows=1)
    app.judged("." * 101)
    app.check("x")
    app.call(*[950] * 4)
    assert app.state().accepted_function == app.rule != app.state().promoted_candidate
    assert app.call(950) == "table"
    app.check("x")
    assert not app.on()


def test_a_passed_look_does_not_end_a_demotion_by_hand(tmp_path):
    app = _alone(tmp_path, error_limit=0.05)
    app.judged("." * 101)
    demote_persisted(app.store(), "double", Stage.SERVING)
    assert app.attempt() == (0, 0, "")
    assert not app.judged("." * 101)
    assert (app.state().stage, app.state().held) == ("shadowing", True)
    window = candidate_window(app.path, "double", app.rule)
    advance_persisted(app.store(), "double", Stage.SHADOWING, window=window, error_limit=0.05)
    assert app.on()


@pytest.mark.parametrize(("settings", "needed"), [({"error_limit": 0}, 20), ({}, 101)])
def test_the_promote_command_follows_the_limit_of_the_route(tmp_path, capsys, settings, needed):
    app = _alone(tmp_path, **settings)
    assert app.judged("." * needed)
    assert cli.main(["demote", "double", "--state", str(app.path)]) == 0
    app.record("." * (needed - 1))
    assert cli.main(["promote", "double", "--state", str(app.path)]) == 1
    app.record(".")
    assert cli.main(["promote", "double", "--state", str(app.path)]) == 0
    assert app.on()


# The table.


def _table_run(root: Path, limit: float) -> list[tuple]:
    """What a route shows of its table, call by call, while a rule waits beside it. The record
    holds an input with two answers, and at the end the model contradicts the table."""
    root.mkdir()
    app, seen = App(root, error_limit=limit), []
    for n in [9, "9 changes", 9, *FIRST * 4, "rule", 1, 6, 6, 6, 6, 1, "1 changes", 1, 2, 2, 6, 6]:
        if n == "rule":
            app.crystals.register(_from_source(ROUTE, RULE), store=lambda _: None, waiting=True)
        elif n == "9 changes":
            app.said = {9: 7}
        elif n == "1 changes":
            app.draw, app.said = 0.0, {1: 77}
        else:
            kind = app.call(n)
            state = app.state()
            tables = [row.table for row in app.store().read_candidates("double")]
            seen.append(
                (n, kind, state and state.stage, state and state.promoted_candidate, tables)
            )
            if app.said.get(1):
                app.draw = 0.99
    return seen


def test_the_limit_changes_nothing_of_the_table(tmp_path):
    at_0, at_5, at_30 = (_table_run(tmp_path / str(limit), limit) for limit in (0, 0.05, 0.3))
    assert at_0 == at_5 == at_30
    assert at_0[-1][:3] == (6, "table", "serving")
    stages = [stage for _, _, stage, _, _ in at_0]
    assert "shadowing" in stages[stages.index("serving") :]
    inputs = {given for *_, tables in at_0 for table in tables for given, _ in table}
    assert '{"n":6}' in inputs
    assert '{"n":9}' not in inputs


# The status.


def _status(app: App, capsys) -> str:
    assert cli.main(["status", "--state", str(app.path)]) == 0
    return capsys.readouterr().out.splitlines()[0]


def test_status_shows_how_often_the_table_and_the_rule_differed(tmp_path, capsys):
    app = _beside(tmp_path, error_limit=0.05)
    assert _status(app, capsys) == (
        "double: serving, differences: table 0.0%, written rule no comparisons yet, "
        "model calls: 22, writing calls: 1"
    )
    app.record("x" + "." * 39)
    assert _status(app, capsys) == (
        "double: serving, differences: table 0.0%, written rule 2.5%, "
        "model calls: 22, writing calls: 1"
    )


def test_status_shows_no_shares_at_limit_0(tmp_path, capsys):
    app = _beside(tmp_path, error_limit=0)
    app.record("x")
    assert _status(app, capsys) == (
        "double: serving, model calls: 22, writing calls: 1, the newest written rule can no longer "
        "come on; generate_candidate() can write a new one"
    )


# The setting.


def _live_answer(n: int) -> int:
    return 7 if n == 100 else n * 2  # one difference


def test_serve_and_crystallize_come_on_at_the_same_comparison(tmp_path):
    served, decorated = tmp_path / "serve", tmp_path / "decorated"
    crystals = CrystalRegistry()

    def by_serve(n: int) -> None:
        serve(
            ROUTE,
            In(n=n),
            state_path=served / "state.db",
            crystals=crystals,
            live=lambda payload: Out(value=_live_answer(payload.n)),
            canary_rng=lambda: 0.99,
            error_limit=0.3,
        )

    @crystallize(
        crystals=CrystalRegistry(),
        root=decorated,
        name="double",
        canary_rng=lambda: 0.99,
        error_limit=0.3,
    )
    def double(n: int) -> int:
        return _live_answer(n)

    for call in (by_serve, double):
        for n in FIRST:
            call(n)
    generate_candidate(
        ROUTE,
        state_path=served / "state.db",
        crystals=crystals,
        model=lambda *, system, prompt: RULE,
        error_limit=0.3,
    )
    reply = RULE.replace("value", "result")
    generate_candidate(double, model=lambda *, system, prompt: reply)
    came_on = []
    for call, root in ((by_serve, served), (double, decorated)):
        for n in range(100, 130):
            call(n)
            store = StateStore(root / "state.db")
            store.load()
            state = store.get_route("double")
            if state is not None and state.stage == "serving":
                came_on.append(n - 99)
                break
    assert came_on == [27, 27]
    with pytest.raises(TypeError, match="brings its own"):
        generate_candidate(double, error_limit=0.3)


@pytest.mark.parametrize("bad", [True, None, "0.05", -0.1, 0.0049, 0.31, 1, math.nan])
def test_bad_limits_are_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="error_limit must be 0 or a number from 0.005 to 0.3"):
        App(tmp_path, error_limit=bad).call(1)
    with pytest.raises(ValueError, match="error_limit must be 0 or a number from 0.005 to 0.3"):
        crystallize(crystals=CrystalRegistry(), root=tmp_path, error_limit=bad)
    assert not list(tmp_path.iterdir())


# The check against the record.


def _json(n: int) -> str:
    return In(n=n).model_dump_json()


RECORD = [
    CorpusRow(
        ts="",
        route_key="double",
        input_json=_json(n),
        output_json=Out(value=n * 2).model_dump_json(),
        validated=True,
    )
    for n in range(1, 61)
]
SHOWN = tuple(row.input_json for row in RECORD[:30])


def _checked(limit: float, wrong=(), declined=(), shown=SHOWN) -> bool:
    source = (
        f'def answer(data):\n    if data["n"] in {list(declined)}:\n        return None\n'
        f'    return {{"value": 0 if data["n"] in {list(wrong)} else data["n"] * 2}}\n'
    )
    return replay_corpus(ROUTE, _from_source(ROUTE, source, shown=shown), RECORD, limit).passed


def test_the_limit_allows_a_share_of_the_answered_inputs_that_were_not_shown():
    assert _checked(0.05, wrong=[60])
    assert not _checked(0, wrong=[60])
    assert not _checked(0.05, wrong=[59, 60])
    assert not _checked(0.05, wrong=[30])  # a shown one
    assert _checked(0.05, wrong=[60], declined=range(31, 41))
    assert not _checked(0.05, wrong=[60], declined=range(31, 42))  # 19 answered
    assert not _checked(0.3, wrong=[60], shown=None)


@pytest.mark.parametrize("limit", [0, 0.3])
@pytest.mark.parametrize("answer", ["raised", "malformed"])
def test_a_raising_or_malformed_answer_fails_at_every_limit(limit, answer):
    def impl(payload: In) -> BaseModel:
        if payload.n < 60:
            return Out(value=payload.n * 2)
        if answer == "raised":
            raise RuntimeError
        return payload

    result = replay_corpus(ROUTE, Crystal("double", impl, shown=SHOWN), RECORD, limit)
    assert [found.kind for found in result.mismatches] == [answer]
    assert not result.passed


def test_inputs_with_two_answers_are_left_out_above_limit_0(tmp_path):
    app, prompts = App(tmp_path), []
    app.call(*FIRST)
    app.said = {2: 7}
    app.call(2)

    def writer(*, system: str, prompt: str) -> str:
        prompts.append(prompt)
        return RULE

    def outcome(limit: float, path: Path = app.path) -> str:
        return generate_candidate(
            ROUTE,
            state_path=path,
            crystals=CrystalRegistry(),
            model=writer,
            error_limit=limit,
        ).outcome

    assert (outcome(0), prompts) == ("conflicting_corpus", [])
    assert outcome(0.05) == "registered"
    [prompt] = prompts
    assert _json(1) in prompt
    assert _json(2) not in prompt

    every = App(tmp_path / "all")
    every.call(*FIRST)
    every.said = {n: 7 for n in FIRST}
    every.call(*FIRST)
    assert (outcome(0.05, every.path), len(prompts)) == ("conflicting_corpus", 1)


@pytest.mark.parametrize(
    ("limit", "wrong", "second_answer", "passes"),
    [
        (0.05, [60], None, True),
        (0, [60], None, False),
        (0.05, [59, 60], None, False),
        (0.05, [59, 60], 60, True),
        (0.05, [], 10, True),
        (0, [], 10, False),
    ],
)
def test_every_check_gives_the_same_verdict(tmp_path, limit, wrong, second_answer, passes):
    path = tmp_path / "state.db"
    store = StateStore(path)
    with store.transaction():
        for row in RECORD:
            store.append_corpus("double", "", row.input_json, row.output_json, True)
        if second_answer is not None:
            store.append_corpus("double", "", _json(second_answer), '{"value":7}', True)
    source = (
        f'def answer(data):\n    return {{"value": 0 if data["n"] in {wrong} else data["n"] * 2}}\n'
    )
    shown = tuple(_json(n) for n in range(1, 41) if n % 4)  # as generate_candidate picks them
    crystals = CrystalRegistry()
    crystal = crystals.register(_from_source(ROUTE, source, shown=shown), store=lambda _: None)
    verdicts = [may_shadow(ROUTE, crystal, crystals, state_path=path, error_limit=limit)]

    result = generate_candidate(
        ROUTE,
        state_path=path,
        crystals=CrystalRegistry(),
        model=lambda *, system, prompt: source,
        error_limit=limit,
    )
    verdicts.append(result.outcome == "registered")
    if passes:  # and after a restart
        restarted = CrystalRegistry()
        open_candidates(ROUTE, store, restarted)
        again = restarted.waiting("double")
        assert again is not None
        verdicts.append(may_shadow(ROUTE, again, restarted, state_path=path, error_limit=limit))
    for recent in (True, False):
        try:
            enter_shadow(
                ROUTE,
                state_path=path,
                crystals=crystals,
                unscouted=True,
                recent=recent,
                error_limit=limit,
            )
        except ShadowEntryRefused:
            verdicts.append(False)
        else:
            verdicts.append(True)
            back = StateStore(path)
            back.set_stage("double", Stage.RECORDED.value)
            back.persist()
    assert set(verdicts) == {passes}
