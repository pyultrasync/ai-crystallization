"""docs/guide.md: its examples run, its links resolve and the values it states are the code's."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import random
import re
import tomllib
from typing import Any

import pytest

import ai_crystallization
from ai_crystallization import RouteStatus, Stage, StageCause, StageChange, cli
from ai_crystallization.agent import DEFAULT_MAX_ATTEMPTS, DEFAULT_MODEL
from ai_crystallization.build import _IDENTICAL_ANSWERS
from ai_crystallization.canary import DEFAULT_CANARY_RATE
from ai_crystallization.generate import _MAX_EXAMPLES
from ai_crystallization.lifecycle import DEFAULT_MIN_WINDOW
from ai_crystallization.state import (
    DEFAULT_ERROR_LIMIT,
    LARGEST_LIMIT,
    LAST_CHECKS,
    MAX_TRIES,
    SMALLEST_LIMIT,
    error_limit_looks,
)
from test_loop import FakeModel
from test_readme import ROOT, _addresses, _anchors, _fences, _run

pytestmark = pytest.mark.unit

PAGE = ROOT / "docs" / "guide.md"
GUIDE = PAGE.read_text(encoding="utf-8")
TEXT = " ".join(GUIDE.split())
NEEDS_PROVIDER = "# Needs a real model provider."  # the first line of an example that is not run
SKILL = ROOT / ".claude/skills/ai-crystallization/SKILL.md"
EXAMPLES = [(code, line) for language, code, line in _fences(GUIDE) if language == "python"]
STABLE = {"crystallize", "serve", "CrystalRegistry", "Route", "Crystal", "CrystalMiss"}


def _part(title: str) -> str:
    [part] = re.findall(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", GUIDE, flags=re.M | re.S)
    return part


def _first_cells(title: str) -> list[str]:
    return re.findall(r"^\| `(\w+)` \|", _part(title), flags=re.M)


def test_the_guide_has_examples():
    assert [code for code, _ in EXAMPLES if not code.startswith(NEEDS_PROVIDER)]


@pytest.mark.parametrize("code", [pytest.param(c, id=f"line-{n}") for c, n in EXAMPLES])
def test_example_runs_as_written_or_is_marked(code, tmp_path):
    if NEEDS_PROVIDER in code:
        assert code.startswith(NEEDS_PROVIDER)
        imports = [n for n in ast.parse(code).body if isinstance(n, (ast.Import, ast.ImportFrom))]
        exec("\n".join(map(ast.unparse, imports)), {})
        return
    done = _run(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert [path.name for path in (tmp_path / "work").iterdir()] == ["example.py"]


def test_quick_start_prints_the_output_shown(tmp_path):
    [(_, code, _), (language, shown, _)] = _fences(_part("Quick start"))
    done = _run(code, tmp_path)
    assert (language, done.stdout) == ("text", shown), done.stderr


def test_links_and_headings_resolve():
    links, images = _addresses(GUIDE)
    local = [a for a in links + images if not a.startswith(("https://", "http://"))]
    assert local
    for address in local:
        file, _, anchor = address.partition("#")
        target = (PAGE.parent / file).resolve() if file else PAGE
        assert target.exists(), address
        if anchor:
            assert _anchors(target.read_text(encoding="utf-8")).count(anchor) == 1, address


def test_settings_and_defaults_are_those_of_both_entry_points():
    rows = re.findall(r"^\| `(\w+)` \| `?([^|`]+?)`? \|", _part("Settings"), flags=re.M)
    given = inspect.signature(ai_crystallization.crystallize).parameters
    served = inspect.signature(ai_crystallization.serve).parameters
    defaults = {
        name: setting.default
        for name, setting in given.items()
        if name in served and setting.default is not inspect.Parameter.empty
    }
    assert defaults == {name: served[name].default for name in defaults}
    assert defaults["canary_rng"] is random.random and defaults["min_window"] is None
    in_words = {"canary_rng": "random.random", "min_window": f"1 or {DEFAULT_MIN_WINDOW}"}
    assert dict(rows) == {name: str(value) for name, value in defaults.items()} | in_words


def test_stage_tables_are_complete():
    stages = re.findall(r"^\| (`\w+`(?:, `\w+`)*) \|", _part("How it works"), flags=re.M)
    assert re.findall(r"\w+", " ".join(stages)) == [stage.value for stage in Stage]
    fields = [field.name for field in dataclasses.fields(StageChange)]
    assert _first_cells("Stage changes") == fields + [cause.value for cause in StageCause]


def test_the_stage_change_example_alerts_on_a_canary_difference_only(capsys):
    [(_, code, _)] = _fences(_part("Stage changes"))
    example: dict[str, Any] = {}
    exec(code, example)
    alerted = []
    for cause in StageCause:
        example["watch"](StageChange("triage", "serving", "shadowing", "same text", "", cause))
        if capsys.readouterr().out:
            alerted.append(cause)
    assert alerted == [StageCause.CANARY_DIFF]


def test_commands_are_those_installed():
    installed = [*cli._COMMANDS, *cli._ACTIONS, "loop"]
    assert _first_cells("Commands") == installed
    assert set(re.findall(r"^ai-crystallization (\w+)", GUIDE, flags=re.M)) == set(installed)


def test_version_python_and_stable_names():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    stable = _part("Version and stable names")
    assert re.findall(r"Version (\d+\.\d+\.\d+)", stable) == [project["version"]]
    lowest = project["requires-python"].removeprefix(">=")
    assert set(re.findall(r"Python (\d+\.\d+)", GUIDE)) == {lowest}
    assert set(re.findall(r"`@?(\w+)(?:\(\))?`", stable)) == STABLE
    assert STABLE <= set(ai_crystallization.__all__)


@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        (r"(\d+) (?:writing calls|writing tries|new tries)", MAX_TRIES),
        (r"cannot be set above (\d+)", MAX_TRIES),
        (r"up to (\d+) recorded inputs", _MAX_EXAMPLES),
        (r"last (\d+)", LAST_CHECKS),
        (r"(\d+)% by default", round(DEFAULT_ERROR_LIMIT * 100)),
        (r"from ([\d.]+\d) to", SMALLEST_LIMIT),
        (r"from 0\.\d+ to ([\d.]*\d)", LARGEST_LIMIT),
        (r"1 (?:code )?answers? in (\d+)|1 in (\d+)", round(1 / DEFAULT_CANARY_RATE)),
        (r"needs (\d+) matches", DEFAULT_MIN_WINDOW),
        (r"(\d+) for (?:any other|a candidate)", DEFAULT_MIN_WINDOW),
        (r"tried (\d+) times", DEFAULT_MAX_ATTEMPTS),
        (r"\((\d+) by default\)", cli._LOOP_CALLS),
    ],
)
def test_stated_numbers_are_those_of_the_code(pattern, value):
    stated = {float("".join(found.groups(""))) for found in re.finditer(pattern, TEXT)}
    assert stated == {value}


@pytest.mark.parametrize("page", [PAGE, SKILL], ids=lambda page: page.name)
def test_the_stated_limit_and_looks_are_those_of_the_code(page):
    text = " ".join(page.read_text(encoding="utf-8").split())
    looks = re.findall(r"(\d+) (?:comparisons without a difference|with at most (\d+))", text)
    stated = tuple((int(count), int(allowed or 0)) for count, allowed in looks)
    assert stated == error_limit_looks(DEFAULT_ERROR_LIMIT, MAX_TRIES)
    [percent] = re.findall(r"is (\d+)% by default \(`error_limit`\)", text)
    assert int(percent) == round(DEFAULT_ERROR_LIMIT * 100)
    assert set(re.findall(r"(\d+) (?:writing tries|new tries)", text)) == {str(MAX_TRIES)}


def test_other_stated_values_are_those_of_the_code():
    word = {3: "three"}[_IDENTICAL_ANSWERS]
    assert set(re.findall(r"(\w+) identical (?:recorded )?answers", TEXT)) == {word}
    assert f"`{DEFAULT_MODEL}`" in _part("Which model answers")
    route = RouteStatus("triage", Stage.SHADOWING, (), rule_failed=True, rewrite_possible=True)
    printed = cli._status([route]).removeprefix("triage: shadowing, ").split("; ")
    assert [words for words in printed if f"`{words}`" not in TEXT] == []


def test_the_whole_loop_needs_the_stated_number_of_calls(tmp_path):
    [least] = map(int, re.findall(r"at least (\d+) to finish", TEXT))
    enough = ai_crystallization.run_loop(FakeModel(), tmp_path / "a.md", max_calls=least)
    short = ai_crystallization.run_loop(FakeModel(), tmp_path / "b.md", max_calls=least - 1)
    assert enough.stopped is None and short.stopped is not None
