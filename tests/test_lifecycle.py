import pytest

from ai_crystallization.lifecycle import (
    ShadowWindow,
    Stage,
    TransitionLost,
    TransitionRefused,
    advance_persisted,
    demote_persisted,
)
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit


def test_advance_persisted_success(tmp_path):
    store = StateStore(tmp_path / "s.json")
    result = advance_persisted(store, "r1", Stage.RECORDED, ts="2026-01-01", evidence="scout-done")
    assert result is Stage.SCOUTED
    assert store.get_route("r1").stage == "scouted"
    assert len(store.get_route("r1").history) == 1
    assert store.get_route("r1").history[0].ts == "2026-01-01"
    assert store.get_route("r1").history[0].from_stage == "recorded"
    assert store.get_route("r1").history[0].to == "scouted"
    assert store.get_route("r1").history[0].evidence == "scout-done"
    assert (tmp_path / "s.json").exists() is True


def test_advance_persisted_refused_leaves_store_untouched(tmp_path):
    store = StateStore(tmp_path / "s.json")
    with pytest.raises(TransitionRefused):
        advance_persisted(store, "r1", Stage.SHADOWING, ts="t")
    assert store.get_route("r1") is None
    assert (tmp_path / "s.json").exists() is False


def test_demote_persisted_success(tmp_path):
    store = StateStore(tmp_path / "s.json")
    result = demote_persisted(store, "r1", Stage.SERVING, ts="2026-02-01", evidence="canary-fail")
    assert result is Stage.SHADOWING
    assert store.get_route("r1").stage == "shadowing"
    assert len(store.get_route("r1").history) == 1
    assert store.get_route("r1").history[0].ts == "2026-02-01"
    assert store.get_route("r1").history[0].from_stage == "serving"
    assert store.get_route("r1").history[0].to == "shadowing"
    assert store.get_route("r1").history[0].evidence == "canary-fail"


def test_demote_persisted_refused_leaves_store_untouched(tmp_path):
    store = StateStore(tmp_path / "s.json")
    with pytest.raises(TransitionRefused):
        demote_persisted(store, "r1", Stage.RECORDED, ts="t")
    assert store.get_route("r1") is None
    assert (tmp_path / "s.json").exists() is False


def test_advance_persisted_delegates_window(tmp_path):
    store = StateStore(tmp_path / "s.json")
    fake_window = ShadowWindow(total=25, matches=23, diffs=0, misses=2)
    result = advance_persisted(
        store,
        "r1",
        Stage.SHADOWING,
        ts="t2",
        window=fake_window,
        min_window=20,
    )
    assert result is Stage.SERVING
    assert store.get_route("r1").history[0].to == "serving"


def test_misses_alone_never_promote_even_with_a_zero_minimum(tmp_path):
    store = StateStore(tmp_path / "s.json")
    only_misses = ShadowWindow(total=5, matches=0, diffs=0, misses=5)
    with pytest.raises(TransitionRefused, match="window 0 < min 1 matches"):
        advance_persisted(store, "r1", Stage.SHADOWING, window=only_misses, min_window=0)


@pytest.mark.parametrize("stored", ["polishing", ""])
@pytest.mark.parametrize(
    ("move", "stage"),
    [(advance_persisted, Stage.RECORDED), (demote_persisted, Stage.SERVING)],
)
def test_move_never_replaces_a_stage_it_does_not_know(tmp_path, move, stage, stored):
    store = StateStore(tmp_path / "s.json")
    store.set_stage("r1", stored)
    store.set_promoted_candidate("r1", "c1")
    store.persist()
    with pytest.raises(TransitionLost) as lost:
        move(store, "r1", stage, ts="t")
    assert len(str(lost.value).splitlines()) == 1
    store.load()
    state = store.get_route("r1")
    assert (state.stage, state.promoted_candidate, state.history) == (stored, "c1", [])
