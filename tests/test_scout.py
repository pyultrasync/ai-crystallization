import json

import pytest

import ai_crystallization.scout as scout
from ai_crystallization.corpus import CorpusRecorder, read_corpus

pytestmark = pytest.mark.unit


def _record(tmp_path, pairs, *, route="r1", validated=True):
    recorder = CorpusRecorder(tmp_path / "state.db", clock=lambda: "2026-01-01T00:00:00")
    for inp, out in pairs:
        recorder.append(route, json.dumps({"a": inp}), json.dumps({"b": out}), validated)
    return read_corpus(route, tmp_path / "state.db")


def test_accepts_repeated_agreeing_inputs(tmp_path):
    rows = _record(tmp_path, [(i % 4, i % 4) for i in range(20)])
    score = scout.score_route(rows, "r1")
    assert score.verdict == "accepted"
    assert score.accepted is True
    assert score.reason is None
    assert score.repetition == 20
    assert score.schema_bound == 1.0
    assert score.determinism == 1.0
    assert score.fitness == 20.0


def test_rejects_corpus_thin(tmp_path):
    rows = _record(tmp_path, [(1, 2)] * 19)
    score = scout.score_route(rows, "r1")
    assert score.verdict == "rejected"
    assert score.accepted is False
    assert score.reason == "corpus_thin"
    assert score.repetition == 19


def test_rejects_repeated_inputs_with_differing_outputs(tmp_path):
    rows = _record(tmp_path, [(i % 3, i) for i in range(30)])
    score = scout.score_route(rows, "r1")
    assert score.verdict == "rejected"
    assert score.accepted is False
    assert score.reason == "determinism_below_threshold"
    assert score.determinism == 0.0
    assert score.determinism < scout._MIN_DETERMINISM


def test_rejects_when_only_some_repeated_inputs_agree(tmp_path):
    rows = _record(tmp_path, [(1, 2)] * 20 + [(2, 3), (2, 4), (3, 5), (3, 6)])
    score = scout.score_route(rows, "r1")
    assert score.verdict == "rejected"
    assert score.determinism == pytest.approx(1 / 3)


def test_one_answer_leaves_out_the_inputs_with_two_outputs(tmp_path):
    rows = _record(tmp_path, [(1, 2)] * 20 + [(2, 3), (2, 4)])
    score = scout.score_route(rows, "r1", one_answer=True)
    assert (score.verdict, score.repetition, score.determinism) == ("accepted", 20, 1.0)
    assert scout.score_route(rows, "r1").verdict == "rejected"


def test_unmeasured_without_repeated_inputs(tmp_path):
    rows = _record(tmp_path, [(i, i) for i in range(30)])
    score = scout.score_route(rows, "r1")
    assert score.verdict == "unmeasured"
    assert score.accepted is False
    assert score.reason == "no_repeated_inputs"
    assert score.determinism is None
    assert score.fitness == 0.0
    assert score.repetition == 30


def test_unrepeated_inputs_add_no_determinism_credit(tmp_path):
    repeated = [(1, 2), (1, 2), (2, 3), (2, 4)]
    unrepeated = [(i, i) for i in range(100, 126)]
    rows = _record(tmp_path, repeated + unrepeated)
    score = scout.score_route(rows, "r1")
    assert score.repetition == 30
    assert score.determinism == pytest.approx(0.5)
    assert score.verdict == "rejected"


def test_filters_other_routes_and_invalid(tmp_path):
    other = _record(tmp_path, [(1, 9)] * 20, route="other")
    _record(tmp_path, [(1, 2)] * 20)
    rows = _record(tmp_path, [(1, 9)], validated=False)
    score = scout.score_route(rows, "r1")
    assert score.verdict == "accepted"
    assert score.repetition == 20
    assert score.determinism == 1.0
    assert scout.score_route(other, "r1").repetition == 0


def test_reads_rows_containing_unicode_line_separator(tmp_path):
    recorder = CorpusRecorder(tmp_path / "state.db", clock=lambda: "2026-01-01T00:00:00")
    for _ in range(20):
        recorder.append("r1", '"q\u2028?"', '"yes\u2028"', True)
    score = scout.score_route(read_corpus("r1", tmp_path / "state.db"), "r1")
    assert score.verdict == "accepted"
    assert score.repetition == 20
