"""Candidate versions in the in-memory CrystalRegistry. No network, no files."""

from __future__ import annotations

import functools
import threading

import pytest
from pydantic import BaseModel

from ai_crystallization import Crystal, CrystalMiss, CrystalRegistry
from ai_crystallization.crystal import crystal_id

pytestmark = pytest.mark.unit


class Text(BaseModel):
    text: str


def _first(payload: BaseModel) -> BaseModel:
    return Text(text="first")


def _second(payload: BaseModel) -> BaseModel:
    return Text(text="second")


def test_successive_registrations_get_increasing_versions():
    crystals = CrystalRegistry()
    first = crystals.register(Crystal(route_key="greet", impl=_first))
    second = crystals.register(Crystal(route_key="greet", impl=_second))
    assert (first.version, second.version) == (1, 2)


def test_current_version_is_the_most_recent_registration():
    crystals = CrystalRegistry()
    for impl in (_first, _second, _first):
        registered = crystals.register(Crystal(route_key="greet", impl=impl))
        assert crystals.current_version("greet") == registered.version
    assert crystals.current_version("greet") == 3


def test_route_resolves_to_the_second_candidate():
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_first))
    second = crystals.register(Crystal(route_key="greet", impl=_second))
    assert crystals.get("greet") is second
    assert second.impl is _second
    assert crystals.dispatch("greet", Text(text="x")) == Text(text="second")


def test_routes_are_versioned_independently():
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_first))
    crystals.register(Crystal(route_key="shout", impl=_first))
    crystals.register(Crystal(route_key="shout", impl=_second))
    assert crystals.current_version("greet") == 1
    assert crystals.current_version("shout") == 2


def test_unregistered_route_has_no_version():
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_first))
    assert crystals.get("absent") is None
    assert crystals.current_version("absent") is None
    with pytest.raises(CrystalMiss):
        crystals.dispatch("absent", Text(text="x"))


def test_candidate_built_without_a_version_reads_as_one_and_the_next_is_greater():
    """The registry is in memory only, so the existing format is a Crystal built without a
    version and held by a registry that never assigned it one."""
    unversioned = Crystal("greet", _first)
    crystals = CrystalRegistry({"greet": unversioned})
    assert crystals.get("greet") is unversioned
    assert crystals.dispatch("greet", Text(text="x")) == Text(text="first")
    assert crystals.current_version("greet") == 1
    assert crystals.register(Crystal("greet", _second)).version == 2


def test_version_set_by_the_caller_is_ignored():
    crystals = CrystalRegistry()
    supplied = Crystal(route_key="greet", impl=_first, version=9)
    assert crystals.register(supplied).version == 1
    assert crystals.register(supplied).version == 2
    assert supplied.version == 9


class _Callable:
    def __call__(self, payload: BaseModel) -> BaseModel:
        return Text(text="object")


@pytest.mark.parametrize(
    ("impl", "name"),
    [
        (_first, "_first"),
        (functools.partial(_first), "_first"),
        (functools.lru_cache(_first), "_first"),
        (_Callable(), "_Callable"),
    ],
    ids=["function", "partial", "wrapped", "object"],
)
def test_crystal_id_names_the_code(impl, name):
    assert crystal_id(Crystal("greet", impl)) == f"{__name__}.{name}"


def test_concurrent_registrations_never_share_a_version():
    both_reading = threading.Barrier(2)

    class MeetingDict(dict):
        """Holds each read until the other thread reads too, or the wait times out."""

        def get(self, key, default=None):
            value = super().get(key, default)
            try:
                both_reading.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass  # the lock kept the other thread out
            return value

    crystals = CrystalRegistry(MeetingDict())
    versions: list[int] = []

    def register() -> None:
        versions.append(crystals.register(Crystal(route_key="greet", impl=_first)).version)

    threads = [threading.Thread(target=register) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(versions) == [1, 2]
