"""Processes that share one state database lose no update and commit each transition once.

Hermetic: spawned processes meet at a barrier; no network, no model, no sleeps.
"""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CorpusRecorder,
    CrystalRegistry,
    Route,
    Stage,
    StageCause,
    TransitionLost,
    build,
    build_candidate,
    read_corpus,
    serve,
)
from ai_crystallization.calls import CallRow, TokenUsage, append_call, read_calls
from ai_crystallization.lifecycle import ShadowWindow, advance_persisted, demote_persisted
from ai_crystallization.shadow import ShadowRow, append_row, read_ledger
from ai_crystallization.state import HistoryRow, RouteState, StateStore

pytestmark = pytest.mark.unit

CTX = multiprocessing.get_context("spawn")
TIMEOUT_S = 60
KILLED = 9
NAMES = ("a", "b")
SHARED = ("s1", "s2", "s3")
WINDOW = ShadowWindow(total=25, matches=25, diffs=0, misses=0, candidate="c")


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


def _route(key: str) -> Route:
    return Route(key=key, input_schema=GreetIn, output_schema=GreetOut, instructions="Greet.")


def _store(root: Path) -> StateStore:
    store = StateStore(root / "state.db")
    store.load()
    return store


def _record(corpus: CorpusRecorder, greeting: str) -> None:
    for _ in range(3):
        corpus.append(
            "r",
            GreetIn(name="Amir").model_dump_json(),
            GreetOut(greeting=greeting).model_dump_json(),
            True,
        )


def _run(worker, root: Path, names=NAMES, exitcode: int = 0) -> dict[str, object]:
    """Run `worker` once per name, each in its own process, and return what each one reported."""
    barrier, results = CTX.Barrier(len(names)), CTX.Queue()
    processes = [CTX.Process(target=worker, args=(root, n, barrier, results)) for n in names]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=TIMEOUT_S)
        assert [process.exitcode for process in processes] == [exitcode] * len(names)
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
    return {} if exitcode else dict(results.get(timeout=TIMEOUT_S) for _ in names)


def _add_routes(root, name, barrier, results) -> None:
    store = _store(root)
    barrier.wait(timeout=TIMEOUT_S)
    for i in range(20):
        advance_persisted(store, f"{name}{i}", Stage.RECORDED, evidence=name)
    results.put((name, None))


def test_routes_added_by_two_processes_are_all_kept(tmp_path):
    _run(_add_routes, tmp_path)
    store = _store(tmp_path)
    for name in NAMES:
        for i in range(20):
            state = store.get_route(f"{name}{i}")
            assert state.stage == "scouted"
            assert [row.evidence for row in state.history] == [name]


def _promote(root, name, barrier, results) -> None:
    store = _store(root)
    assert store.get_route("r").stage == "shadowing"
    barrier.wait(timeout=TIMEOUT_S)
    try:
        advance_persisted(store, "r", Stage.SHADOWING, window=WINDOW, evidence=name)
        results.put((name, "won"))
    except Exception as exc:
        results.put((name, type(exc).__name__))


def test_one_of_two_processes_makes_a_transition_and_the_other_is_told(tmp_path):
    store = _store(tmp_path)
    store.set_stage("r", Stage.SHADOWING.value)
    store.persist()

    outcomes = _run(_promote, tmp_path)

    assert sorted(outcomes.values()) == ["TransitionLost", "won"]
    [winner] = [name for name, outcome in outcomes.items() if outcome == "won"]
    assert _store(tmp_path).get_route("r") == RouteState(
        "r",
        "serving",
        history=[HistoryRow("", "shadowing", "serving", winner, StageCause.ADVANCEMENT)],
        promoted_candidate="c",
        spent_evidence={"c": {"total": 25, "matches": 25, "misses": 0}},
    )


def _write_evidence(root, name, barrier, results) -> None:
    store = _store(root)
    barrier.wait(timeout=TIMEOUT_S)
    for i in range(20):
        store.set_spent_evidence("r", f"{name}{i}", {"total": i})
        store.append_history("r", HistoryRow(str(i), "x", "y", name, StageCause.MANUAL))
        store.persist()
    results.put((name, None))


def test_evidence_written_by_two_processes_to_one_route_is_all_kept(tmp_path):
    _run(_write_evidence, tmp_path)
    state = _store(tmp_path).get_route("r")
    assert state.spent_evidence == {f"{n}{i}": {"total": i} for n in NAMES for i in range(20)}
    for name in NAMES:
        assert [row.ts for row in state.history if row.evidence == name] == [
            str(i) for i in range(20)
        ]
    assert len(state.history) == 40


def _record_rows(root, name, barrier, results) -> None:
    corpus = CorpusRecorder(root / "state.db")
    barrier.wait(timeout=TIMEOUT_S)
    for i in range(50):
        corpus.append("r", f'"{name}{i}"', f'"{name}"', True)
    results.put((name, None))


def test_corpus_rows_of_two_processes_are_all_kept_once_in_a_new_store(tmp_path):
    _run(_record_rows, tmp_path)  # the two processes also create the store together
    rows = read_corpus("r", tmp_path / "state.db")
    assert len(rows) == 100
    for name in NAMES:
        assert [row.input_json for row in rows if row.output_json == f'"{name}"'] == [
            f'"{name}{i}"' for i in range(50)
        ]


def _append_ledger_rows(root, name, barrier, results) -> None:
    barrier.wait(timeout=TIMEOUT_S)
    for i in range(50):
        for ledger in ("shadow", "serving"):
            row = ShadowRow(float(i), "r", "match", [], crystal=name)
            append_row(root / "state.db", row, ledger)
    results.put((name, None))


def test_ledger_rows_of_two_processes_are_all_kept_once_in_a_new_store(tmp_path):
    _run(_append_ledger_rows, tmp_path)
    for ledger in ("shadow", "serving"):
        rows = read_ledger(tmp_path / "state.db", ledger)
        assert len(rows) == 100
        for name in NAMES:
            assert [row.ts for row in rows if row.crystal == name] == [float(i) for i in range(50)]


def _append_calls(root, name, barrier, results) -> None:
    barrier.wait(timeout=TIMEOUT_S)
    for i in range(50):
        append_call(root / "state.db", _call(name, i))
    results.put((name, None))


def _call(name: str, i: int) -> CallRow:
    usage = TokenUsage(input_tokens=i, output_tokens=NAMES.index(name))
    return CallRow(ts=float(i), route_key="r", source="model", latency_s=i / 8, usage=usage)


def test_call_rows_of_two_processes_are_all_kept_once_in_a_new_store(tmp_path):
    _run(_append_calls, tmp_path)
    rows = read_calls(tmp_path / "state.db")
    assert len(rows) == 100
    for tag, name in enumerate(NAMES):
        own = [row for row in rows if row.usage.output_tokens == tag]
        assert own == [_call(name, i) for i in range(50)]


def _die_before_commit() -> None:
    persist = StateStore.persist

    def persist_and_die(store: StateStore) -> None:
        persist(store)
        os._exit(KILLED)

    StateStore.persist = persist_and_die


def _demote_and_die(root, name, barrier, results) -> None:
    store = _store(root)
    _die_before_commit()
    demote_persisted(store, "r", Stage.SERVING)


def test_interrupted_transition_keeps_the_stage_and_its_evidence(tmp_path):
    advance_persisted(_store(tmp_path), "r", Stage.SHADOWING, window=WINDOW)
    before = _store(tmp_path).get_route("r")
    assert before.promoted_candidate == "c"

    _run(_demote_and_die, tmp_path, names=("a",), exitcode=KILLED)

    assert _store(tmp_path).get_route("r") == before
    assert demote_persisted(_store(tmp_path), "r", Stage.SERVING) is Stage.SHADOWING


def _build(root: Path, crystals: CrystalRegistry):
    return build_candidate(
        _route("r"),
        state_path=root / "state.db",
        crystals=crystals,
        move_ts="t",
    ).crystal


def _build_and_die(root, name, barrier, results) -> None:
    _die_before_commit()
    _build(root, CrystalRegistry())


def test_interrupted_build_leaves_neither_the_candidate_nor_the_move(tmp_path):
    _record(CorpusRecorder(tmp_path / "state.db"), "hello")
    advance_persisted(_store(tmp_path), "r", Stage.RECORDED)

    _run(_build_and_die, tmp_path, names=("a",), exitcode=KILLED)

    assert _store(tmp_path).read_candidates("r") == []
    assert _store(tmp_path).get_route("r").stage == "scouted"
    assert _build(tmp_path, CrystalRegistry()).version == 1
    assert _store(tmp_path).get_route("r").stage == "built"


def _build_own_answer(root, name, barrier, results) -> None:
    _record(CorpusRecorder(root / "state.db"), f"hello from {name}")
    store_candidate = build._store_candidate

    def store_together(*args, **kwargs) -> None:
        barrier.wait(timeout=TIMEOUT_S)
        store_candidate(*args, **kwargs)

    def own_rows(route_key, store_path):
        """Without the other process's rows, so that the two candidates differ."""
        rows = read_corpus(route_key, store_path)
        return [row for row in rows if f"from {name}" in row.output_json]

    build._store_candidate = store_together
    build.read_corpus = own_rows
    crystals = CrystalRegistry()
    try:
        _build(root, crystals)
        outcome = "won"
    except TransitionLost:
        outcome = "lost"
    current = crystals.get("r")
    results.put((name, (outcome, current and current.identity)))


def test_only_the_process_that_moves_the_route_stores_its_candidate(tmp_path):
    advance_persisted(_store(tmp_path), "r", Stage.RECORDED)

    lost, won = sorted(_run(_build_own_answer, tmp_path).values())

    assert lost == ("lost", None)
    assert won[0] == "won"
    [stored] = _store(tmp_path).read_candidates("r")
    assert (stored.version, stored.identity) == (1, won[1])
    state = _store(tmp_path).get_route("r")
    assert [(row.from_stage, row.to) for row in state.history] == [
        ("recorded", "scouted"),
        ("scouted", "built"),
    ]


def _serve_rounds(root, name, barrier, results) -> None:
    crystals = CrystalRegistry()
    barrier.wait(timeout=TIMEOUT_S)
    for _ in range(45):
        for key in (*SHARED, name):
            answer = serve(
                _route(key),
                GreetIn(name="Amir"),
                state_path=root / "state.db",
                crystals=crystals,
                live=lambda payload: GreetOut(greeting=f"hello {payload.name}"),
            )
            assert answer.greeting == "hello Amir"
    held = {key: crystals.get(key) for key in (*SHARED, name)}
    results.put((name, {key: crystal and crystal.identity for key, crystal in held.items()}))


def test_two_processes_advance_their_own_and_shared_routes_through_serve(tmp_path):
    held = _run(_serve_rounds, tmp_path)

    store = _store(tmp_path)
    for key in (*SHARED, *NAMES):
        state = store.get_route(key)
        assert [(row.from_stage, row.to) for row in state.history] == [
            ("recorded", "scouted"),
            ("scouted", "built"),
            ("built", "shadowing"),
            ("shadowing", "serving"),
        ]
        [stored] = store.read_candidates(key)
        assert (stored.version, stored.identity) == (1, state.promoted_candidate)
        for name in NAMES if key in SHARED else (key,):
            assert held[name][key] == state.promoted_candidate
