"""Promotion counts only fresh, agreeing rows of the current candidate (hermetic)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from ai_crystallization import ShadowRow, Stage, TransitionRefused, read_ledger, shadow_window
from ai_crystallization.canary import canary_compare
from ai_crystallization.lifecycle import advance_persisted, demote_persisted
from ai_crystallization.shadow import append_row
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit

OLD, NEW = "m.f@old", "m.f@new"
WINDOW = 20  # the default min_window


class Out(BaseModel):
    value: str


class Lab:
    def __init__(self, root) -> None:
        self.ledger = root / "shadow.jsonl"
        self.state = root / "state.json"

    def store(self) -> StateStore:
        store = StateStore(self.state)
        store.load()
        return store

    def rows(self, outcome: str, count: int = 1, candidate: str | None = NEW) -> None:
        for _ in range(count):
            append_row(self.ledger, ShadowRow(1.0, "r", outcome, [], candidate=candidate))

    def promote(self) -> Stage:
        return advance_persisted(
            self.store(), "r", Stage.SHADOWING, window=shadow_window(self.ledger, "r")
        )

    def demote(self, route: str = "r") -> None:
        demote_persisted(self.store(), route, Stage.SERVING)


@pytest.fixture
def lab(tmp_path) -> Lab:
    return Lab(tmp_path)


def test_clean_window_of_the_default_size_promotes(lab):
    lab.rows("match", WINDOW)
    assert lab.promote() is Stage.SERVING
    assert lab.store().get_route("r").promoted_candidate == NEW


def test_canary_diff_demotion_is_not_undone_by_the_old_rows(lab):
    lab.rows("match", WINDOW * 2)
    lab.promote()
    row = canary_compare(
        "r",
        Out(value="x"),
        Out(value="y"),
        rng=lambda: 0.0,
        now=lambda: 2.0,
        identity=NEW,
        ledger_path=lab.ledger,
        demote_route=lab.demote,
    )
    assert read_ledger(lab.ledger)[-1] == row
    assert (row.outcome, row.candidate) == ("canary_diff", NEW)
    assert lab.store().get_route("r").stage == "shadowing"
    with pytest.raises(TransitionRefused, match="1 diff rows"):
        lab.promote()
    assert lab.store().get_route("r").stage == "shadowing"


def test_canary_diff_is_recorded_even_when_the_demotion_is_refused(lab):
    def refuse(route):
        raise TransitionRefused(route)

    with pytest.raises(TransitionRefused):
        canary_compare(
            "r",
            Out(value="x"),
            Out(value="y"),
            rng=lambda: 0.0,
            identity=NEW,
            ledger_path=lab.ledger,
            demote_route=refuse,
        )
    assert [r.outcome for r in read_ledger(lab.ledger)] == ["canary_diff"]


def test_canary_match_is_not_written_as_evidence(lab):
    row = canary_compare(
        "r", Out(value="x"), Out(value="x"), rng=lambda: 0.0, identity=NEW, ledger_path=lab.ledger
    )
    assert (row.outcome, row.candidate) == ("canary_match", NEW)
    assert read_ledger(lab.ledger) == []


@pytest.mark.parametrize("candidate", [NEW, None], ids=["identified", "no-identity"])
def test_after_any_demotion_only_fresh_rows_promote_the_same_candidate(lab, candidate):
    lab.rows("match", WINDOW * 2, candidate)
    for _ in range(2):  # the second round proves the used rows accumulate
        lab.promote()
        lab.demote()
        with pytest.raises(TransitionRefused, match="window 0 < min 20"):
            lab.promote()
        lab.rows("match", WINDOW - 1, candidate)
        with pytest.raises(TransitionRefused, match="window 19 < min 20"):
            lab.promote()
        lab.rows("match", 1, candidate)
    assert lab.promote() is Stage.SERVING


def test_route_promoted_before_counts_were_recorded_also_needs_fresh_rows(lab):
    store = lab.store()
    store.set_stage("r", Stage.SERVING.value)
    store.set_promoted_candidate("r", NEW)
    store.persist()
    lab.rows("match", WINDOW)
    lab.demote()
    with pytest.raises(TransitionRefused, match="from now on"):
        lab.promote()
    with pytest.raises(TransitionRefused, match="window 0 < min 20"):
        lab.promote()
    lab.rows("match", WINDOW)
    assert lab.promote() is Stage.SERVING


@pytest.mark.parametrize("earlier", [OLD, None], ids=["earlier-version", "no-version"])
def test_rows_of_another_version_do_not_count(lab, earlier):
    lab.rows("match", WINDOW * 2, earlier)
    lab.rows("match", WINDOW - 1)
    with pytest.raises(TransitionRefused, match="window 19 < min 20"):
        lab.promote()
    lab.rows("match")
    assert lab.promote() is Stage.SERVING


@pytest.mark.parametrize("outcome", ["candidate_failure", "canary_diff"])
def test_one_disagreement_among_matches_blocks_promotion(lab, outcome):
    lab.rows("match", WINDOW)
    lab.rows(outcome)
    lab.rows("match", WINDOW)
    window = shadow_window(lab.ledger, "r")
    assert (window.total, window.matches, window.diffs) == (WINDOW * 2 + 1, WINDOW * 2, 1)
    with pytest.raises(TransitionRefused, match="1 diff rows"):
        lab.promote()


def test_misses_do_not_block_a_clean_candidate(lab):
    lab.rows("match", WINDOW)
    lab.rows("miss", WINDOW * 3)
    assert shadow_window(lab.ledger, "r").coverage == 0.25
    assert lab.promote() is Stage.SERVING
    lab.demote()
    lab.rows("miss", WINDOW)
    with pytest.raises(TransitionRefused, match="window 0 < min 20 matches"):
        lab.promote()
    lab.rows("match", WINDOW)
    assert lab.promote() is Stage.SERVING


@pytest.mark.parametrize("outcome", ["diff", "candidate_failure", "unrecognised"])
def test_one_blocking_row_is_not_hidden_by_misses(lab, outcome):
    lab.rows(outcome)
    lab.rows("match", WINDOW)
    lab.rows("miss", WINDOW * 3)
    with pytest.raises(TransitionRefused, match="1 diff rows"):
        lab.promote()


@pytest.mark.parametrize("matches, misses", [(WINDOW - 1, 0), (WINDOW - 1, 100), (0, 100)])
def test_too_few_matches_refuse_whatever_the_misses(lab, matches, misses):
    lab.rows("match", matches)
    lab.rows("miss", misses)
    with pytest.raises(TransitionRefused, match=f"window {matches} < min 20 matches"):
        lab.promote()


def test_an_earlier_version_neither_blocks_nor_helps(lab):
    for outcome, count in (("match", WINDOW), ("diff", 1), ("candidate_failure", 1)):
        lab.rows(outcome, count, OLD)
    lab.rows("match", WINDOW - 1)
    lab.rows("miss", WINDOW)
    with pytest.raises(TransitionRefused, match="window 19 < min 20 matches"):
        lab.promote()
    lab.rows("match")
    assert shadow_window(lab.ledger, "r").coverage == 0.5
    assert lab.promote() is Stage.SERVING


def test_coverage_counts_diffs_as_answers_but_not_failures(lab):
    for outcome, count in (("match", 2), ("diff", 1), ("candidate_failure", 1), ("miss", 4)):
        lab.rows(outcome, count)
    assert shadow_window(lab.ledger, "r").coverage == 0.375
