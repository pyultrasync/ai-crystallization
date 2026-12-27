from typing import Any

import pytest
from pydantic import BaseModel

from ai_crystallization.canary import canary_compare

pytestmark = pytest.mark.unit


class FakeModel(BaseModel):
    value: str


class FakeCrystal(BaseModel):
    value: str


def test_sampled_match():
    calls = []

    def fake_rng():
        calls.append(1)
        return 0.0

    row = canary_compare(
        "route-a",
        FakeModel(value="x"),
        FakeCrystal(value="x"),
        rng=fake_rng,
        now=lambda: 0.0,
    )
    assert row is not None
    assert row.outcome == "canary_match"
    assert row.route_key == "route-a"
    assert row.diff_fields == []
    assert calls == [1]


def test_sampled_diff_demotes():
    demoted = []

    def fake_rng():
        return 0.0

    row = canary_compare(
        "route-a",
        FakeModel(value="x"),
        FakeCrystal(value="y"),
        rng=fake_rng,
        now=lambda: 0.0,
        demote_route=demoted.append,
    )
    assert row is not None
    assert row.outcome == "canary_diff"
    assert row.route_key == "route-a"
    assert row.diff_fields == ["value"]
    assert demoted == ["route-a"]


def test_unsampled_no_row():
    def fake_rng():
        return 1.0

    row = canary_compare(
        "route-a",
        FakeModel(value="x"),
        FakeCrystal(value="y"),
        rng=fake_rng,
        now=lambda: 0.0,
    )
    assert row is None


class AnyValue(BaseModel):
    value: Any


def test_sampled_type_difference_is_a_diff():
    demoted = []
    row = canary_compare(
        "route-a",
        AnyValue(value=[1]),
        AnyValue(value=[1.0]),
        rng=lambda: 0.0,
        now=lambda: 0.0,
        demote_route=demoted.append,
    )
    assert (row.outcome, row.diff_fields, demoted) == ("canary_diff", ["value"], ["route-a"])
