import pytest

from ai_crystallization import StageCause
from ai_crystallization.state import HistoryRow, RouteState, StateStore

pytestmark = pytest.mark.unit


def test_roundtrip(tmp_path):
    store = StateStore(tmp_path / "state.json")
    store.set_stage("r1", "scouted")
    store.append_history(
        "r1",
        HistoryRow(
            ts="t1",
            from_stage="recorded",
            to="scouted",
            evidence="e",
            cause=StageCause.ADVANCEMENT,
        ),
    )
    store.persist()

    store2 = StateStore(tmp_path / "state.json")
    store2.load()

    route = store2.get_route("r1")
    assert route is not None
    assert route.stage == "scouted"
    assert len(route.history) == 1
    assert route.history[0].ts == "t1"
    assert route.history[0].from_stage == "recorded"
    assert route.history[0].to == "scouted"
    assert route.history[0].evidence == "e"
    assert route.history[0].cause is StageCause.ADVANCEMENT


def test_load_missing_file(tmp_path):
    store = StateStore(tmp_path / "absent.json")
    store.load()
    assert store.get_route("any") is None


def test_failed_transaction_changes_neither_the_file_nor_the_store(tmp_path):
    path = tmp_path / "state.db"
    store = StateStore(path)
    store.set_stage("r1", "built")
    store.persist()
    before = path.read_bytes()

    with pytest.raises(RuntimeError, match="injected"):
        with store.transaction():
            store.set_stage("r1", "shadowing")
            store.append_history(
                "r1", HistoryRow("t", "built", "shadowing", "e", StageCause.ADVANCEMENT)
            )
            store.set_spent_evidence("r1", "c", {"total": 1})
            store.set_stage("r2", "scouted")
            store.persist()
            raise RuntimeError("injected")

    assert store.get_route("r1") == RouteState("r1", "built")
    assert store.get_route("r2") is None
    store.persist()
    assert path.read_bytes() == before


def test_a_stale_store_writes_only_what_it_changed(tmp_path):
    path = tmp_path / "state.db"
    first = StateStore(path)
    first.set_stage("r1", "shadowing")
    first.set_stage("r2", "recorded")
    first.persist()
    stale = StateStore(path)
    stale.load()

    first.set_stage("r1", "serving")
    first.set_promoted_candidate("r1", "c")
    first.set_stage("r2", "scouted")
    first.persist()
    stale.set_spent_evidence("r1", "c", None)
    stale.persist()

    fresh = StateStore(path)
    fresh.load()
    assert fresh.get_route("r1") == RouteState(
        "r1", "serving", promoted_candidate="c", spent_evidence={"c": None}
    )
    assert fresh.get_route("r2").stage == "scouted"
    assert stale.get_route("r1") == fresh.get_route("r1")


def test_history_row_dict_roundtrip():
    row = HistoryRow(
        ts="t", from_stage="built", to="shadowing", evidence="ok", cause=StageCause.ADVANCEMENT
    )
    d = row.to_dict()

    assert "from" in d
    assert d["from"] == "built"
    assert d["ts"] == "t"
    assert d["to"] == "shadowing"
    assert d["evidence"] == "ok"
    assert d["cause"] == "advancement"

    row2 = HistoryRow.from_dict(d)
    assert row2 == row
