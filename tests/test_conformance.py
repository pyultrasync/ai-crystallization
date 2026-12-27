"""An answer conforms only when its values match the schema without coercion (hermetic)."""

from __future__ import annotations

import math
from datetime import date

import pytest
from pydantic import BaseModel, ConfigDict, Field, RootModel, field_serializer

from ai_crystallization.conformance import conforms

pytestmark = pytest.mark.unit


class Label(BaseModel):
    team: str = Field(max_length=5)


class Ticket(BaseModel):
    count: int
    label: Label
    more: list[Label] = []


class Awkward(BaseModel):
    """Valid instances of this do not survive a dump and re-parse."""

    model_config = ConfigDict(frozen=True)
    renamed: int = Field(validation_alias="in", serialization_alias="out")
    hidden: str = Field(exclude=True)
    day: date
    ratio: float
    sloppy_default: int = None

    @field_serializer("day")
    def _day(self, value: date) -> str:
        return value.strftime("%d/%m")


class Labels(RootModel[list[Label]]):
    pass


OK = Label(team="ops")


def _mutated() -> Label:
    label = Label(team="ops")
    label.team = 5
    return label


@pytest.mark.parametrize(
    "answer",
    [
        OK,
        Label.model_construct(team="ops"),
        Ticket(count=1, label=OK, more=[OK]),
        Awkward(**{"in": 1}, hidden="x", day=date(2026, 1, 2), ratio=math.nan),
        Labels([OK]),
    ],
    ids=["plain", "constructed", "nested", "awkward", "root"],
)
def test_valid_answers_conform(answer):
    assert conforms(answer, type(answer)) is True


@pytest.mark.parametrize(
    "answer",
    [
        _mutated(),
        Label.model_construct(team=None),
        Label.model_construct(team="too long"),
        Label.model_construct(),
        Ticket.model_construct(count="1", label=OK),
        Ticket.model_construct(count=1, label={"team": "ops"}),
        Ticket(count=1, label=Label.model_construct(team=None)),
        Ticket(count=1, label=OK, more=[Label.model_construct(team=None)]),
        Labels.model_construct([Label.model_construct(team=None)]),
    ],
    ids=[
        "mutated",
        "none",
        "constraint",
        "missing",
        "coercible",
        "dict-for-model",
        "nested",
        "in-list",
        "root",
    ],
)
def test_instances_with_unvalidated_values_do_not_conform(answer):
    assert conforms(answer, type(answer)) is False


@pytest.mark.parametrize(
    "answer", [None, {"team": "ops"}, Labels([OK])], ids=["none", "dict", "other-model"]
)
def test_other_types_do_not_conform(answer):
    assert conforms(answer, Label) is False
