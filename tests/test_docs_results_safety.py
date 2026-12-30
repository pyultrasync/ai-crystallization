"""docs/results.md and docs/safety.md agree with the code, the recorded evidence and each other."""

from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path

import pytest

from ai_crystallization import crystallize
from ai_crystallization.build import _IDENTICAL_ANSWERS
from ai_crystallization.canary import DEFAULT_CANARY_RATE
from ai_crystallization.lifecycle import DEFAULT_MIN_WINDOW
from ai_crystallization.state import (
    DEFAULT_ERROR_LIMIT,
    LAST_CHECKS,
    MAX_TRIES,
    RECENT_INPUTS,
    STORE_FILE,
    error_limit_looks,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results.md"
SAFETY = ROOT / "docs" / "safety.md"


def _text(page: Path) -> str:
    return " ".join(page.read_text(encoding="utf-8").split())


def _section(page: Path, title: str) -> str:
    return page.read_text(encoding="utf-8").partition(f"\n## {title}\n")[2].partition("\n## ")[0]


def _numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)]


def _row(section: str, label: str) -> list[float]:
    """The numbers in the one table row whose first cell is `label`."""
    [cells] = re.findall(rf"^\| {re.escape(label)} \|(.+)\|$", section, flags=re.MULTILINE)
    return _numbers(cells)


def _without_a_test(guarantees: list[str]) -> list[str]:
    """The guarantees that name no test, or a test that does not exist."""
    found = []
    for guarantee in guarantees:
        named = re.findall(r"`(tests/test_\w+\.py)::(test_\w+)`", guarantee)
        if not named or not all(_exists(file, name) for file, name in named):
            found.append(guarantee)
    return found


def _exists(file: str, name: str) -> bool:
    path = ROOT / file
    if not path.is_file():
        return False
    body = ast.parse(path.read_text(encoding="utf-8")).body
    return name in {node.name for node in body if isinstance(node, ast.FunctionDef)}


def test_each_guarantee_names_existing_tests():
    guarantees = _section(SAFETY, "Safety guarantees").split("\n- ")[1:]
    assert guarantees
    assert _without_a_test(guarantees) == []


@pytest.mark.parametrize(
    "guarantee",
    [
        "Names no test.",
        "`tests/test_decorator.py::test_that_is_not_there`",
        "`tests/test_not_there.py::test_x`",
    ],
)
def test_a_guarantee_without_a_real_test_is_found(guarantee):
    assert _without_a_test([guarantee]) == [guarantee]


@pytest.mark.parametrize(
    ("page", "pattern", "value"),
    [
        (RESULTS, r"1 code answer in (\d+)", 1 / DEFAULT_CANARY_RATE),
        (RESULTS, r"canary rate was the default, (\d\.\d+)", DEFAULT_CANARY_RATE),
        (RESULTS, r"(\d+)% (?:error )?limit", 100 * DEFAULT_ERROR_LIMIT),
        (SAFETY, r"1 code answer in (\d+)", 1 / DEFAULT_CANARY_RATE),
        (SAFETY, r"last (\d+) comparisons", LAST_CHECKS),
        (SAFETY, r"the (\d+) comparisons lower", DEFAULT_MIN_WINDOW),
        (SAFETY, r"the (\d+) inputs recorded last", RECENT_INPUTS),
    ],
)
def test_numbers_that_come_from_the_code_are_its_own(page, pattern, value):
    stated = re.findall(pattern, _text(page))
    assert stated
    assert [float(number) for number in stated] == pytest.approx([value] * len(stated))


def test_settings_and_looks_are_those_of_the_code():
    safety = _text(SAFETY)
    for name in ("error_limit", "min_rows", "min_window"):
        assert f"`{name}`" in safety
        assert name in inspect.signature(crystallize).parameters
    assert f"`{STORE_FILE}`" in safety
    limits = " ".join(_section(SAFETY, "Known limits").split())
    assert re.findall(r"(\w+) identical answers", limits) == [{3: "three"}[_IDENTICAL_ANSWERS]]
    [(allowed, needed)] = re.findall(
        r"With (\d+) differences it needed (\d+) comparisons", _text(RESULTS)
    )
    assert (int(needed), int(allowed)) in error_limit_looks(DEFAULT_ERROR_LIMIT, MAX_TRIES)


def test_holiday_figures_are_those_recorded():
    evidence = json.loads((ROOT / "evidence" / "evidence.json").read_text(encoding="utf-8"))
    phases, cost = evidence["phases"], evidence["cost"]
    calls = phases["record"]["calls"]
    shadow, serve = phases["shadow"], phases["serve"]
    [unseen] = re.findall(r"(\d+) of the answered", phases["build"]["attempts"][0]["reason"])
    section = _section(RESULTS, "Holiday dates")
    assert _row(section, "Record") == [calls]
    assert _row(section, "Offline check") == [calls, calls, int(unseen)]
    assert _row(section, "Shadow") == [shadow[key] for key in ("matches", "diffs", "misses")]
    assert _row(section, "Serving") == [
        serve["answered_by_function"],
        serve["calls"],
        serve["model_calls_made_by_the_canary_or_fallback"],
    ]
    assert _row(section, "Forced demotion") == [
        phases["demotion"]["serve_calls_until_the_canary_sampled"]
    ]
    assert {
        cost["model_calls"],
        evidence["run"]["seconds"],
        cost["input_tokens"],
        cost["output_tokens"],
        cost["price_usd_per_million_input"],
        cost["price_usd_per_million_output"],
        round(cost["estimated_usd"], 2),
        evidence["cli_reported_usd"],
    } <= set(_row(section, "Cost"))


def test_every_data_credit_links_its_licence():
    credits = re.findall(r"^Data: .+$", RESULTS.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert credits
    for credit in credits:
        assert re.search(r"\]\(https?://[^)]*licenses/[^)]+\)", credit), credit


def _links(page: Path) -> list[str]:
    links = re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8"))
    return [link for link in links if not link.startswith(("https://", "http://"))]


def _anchors(page: Path) -> set[str]:
    """The anchors GitHub gives the headings of `page`."""
    headings = re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("page", [RESULTS, SAFETY], ids=lambda page: page.name)
def test_every_relative_link_and_anchor_resolves(page):
    links = _links(page)
    assert links
    for link in links:
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.exists(), link
        assert not anchor or anchor in _anchors(target), link


def test_the_safety_page_links_to_sections_of_the_results():
    assert [link for link in _links(SAFETY) if link.startswith("results.md#")]
