"""The Python examples in README.md run exactly as written, offline and without a key."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import os
import re
import subprocess
import sys
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

import ai_crystallization
from ai_crystallization import RouteStatus, Stage, StageCause, StageChange, cli
from ai_crystallization.state import MAX_TRIES, error_limit_looks

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
NEEDS_PROVIDER = "# Needs a real model provider."  # the first line of an example that is not run

# Runs the file argv[1] with every use of a socket refused, then writes to argv[2] what the quick
# start's own variables hold.
RUNNER = """
import json, runpy, sys

def refuse(event, args):
    if event.startswith("socket."):
        raise RuntimeError(f"network access: {event}")

sys.addaudithook(refuse)
left = runpy.run_path(sys.argv[1], run_name="__main__")
if "checks" in left:
    found = {
        "route": left["route"].route_key,
        "stage": left["route"].stage.value,
        "crystal_calls": left["route"].crystal_calls,
        "checks": [[row.route_key, row.outcome] for row in left["checks"]],
    }
    with open(sys.argv[2], "w", encoding="utf-8") as file:
        json.dump(found, file)
"""


def _fences(text: str) -> list[tuple[str, str, int]]:
    """(language, code, line number) of each fenced block. A block in any other form fails here,
    so that no example is passed over."""
    found: list[tuple[str, str, int]] = []
    language, code, start = "", [], 0
    for number, line in enumerate(text.splitlines(), start=1):
        if "```" not in line and "~~~" not in line:
            if start:
                code.append(line)
        elif start:
            assert line == "```", f"README.md:{number}: unexpected fence {line!r}"
            found.append((language, "\n".join(code) + "\n", start))
            start = 0
        else:
            language, code, start = line.removeprefix("```"), [], number
            assert language in ("python", "bash", "text"), f"README.md:{number}: {line!r}"
    assert not start, f"README.md:{start}: fence is not closed"
    return found


FENCES = _fences(README)
EXAMPLES = [(code, line) for language, code, line in FENCES if language == "python"]
OFFLINE = [
    pytest.param(code, id=f"line-{line}")
    for code, line in EXAMPLES
    if code.splitlines()[0] != NEEDS_PROVIDER
]
WITH_PROVIDER = [
    pytest.param(code, id=f"line-{line}")
    for code, line in EXAMPLES
    if code.splitlines()[0] == NEEDS_PROVIDER
]


def _section(title: str) -> str:
    return README.partition(f"\n## {title}\n")[2].partition("\n## ")[0]


def _run(code: str, folder: Path) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run `code` in a fresh interpreter whose working, home and temporary folders are in
    `folder`, with no provider setting or key."""
    work = folder / "work"
    work.mkdir()
    (work / "example.py").write_text(code, encoding="utf-8")
    result = folder / "result.json"
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("ANTHROPIC_", "OPENAI_", "AI_CRYSTALLIZATION_"))
    }
    env |= {name: str(work) for name in ("HOME", "TMPDIR", "TEMP", "TMP")}
    env |= {"PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-c", RUNNER, "example.py", str(result)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    return done, result


@pytest.mark.parametrize("code", OFFLINE)
def test_example_runs_as_written_and_leaves_no_file(code, tmp_path):
    done, _ = _run(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert [path.name for path in (tmp_path / "work").iterdir()] == ["example.py"]


def test_quick_start_ends_on_the_serving_stage_with_the_canary_sampling(tmp_path):
    blocks = _fences(_section("Quick start"))
    assert [language for language, _, _ in blocks] == ["python", "text"]
    (_, code, _), (_, shown, _) = blocks
    done, result = _run(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == shown

    found = json.loads(result.read_text(encoding="utf-8"))
    assert (found["route"], found["stage"]) == ("triage", "serving")
    assert set(map(tuple, found["checks"])) == {("triage", "canary_match")}
    assert 0 < len(found["checks"]) < found["crystal_calls"]  # a sample, not every answer


def test_the_candidate_example_says_which_candidate_can_never_answer():
    assert (
        "A candidate with no stable identity, such as a function that captures a dictionary or a "
        "list, can never answer, because a promotion belongs to one exact candidate and this one "
        "cannot be recognised as the one that earned it."
    ) in " ".join(_section("Bring your own candidate").split())


def test_stage_change_section_is_complete_and_its_callback_tells_the_causes_apart(capsys):
    section = _section("Stage changes")
    fields = [field.name for field in dataclasses.fields(StageChange)]
    listed = re.findall(r"^\| `(\w+)` \|", section, flags=re.MULTILINE)
    assert listed == fields + [cause.value for cause in StageCause]

    [(_, code, _)] = _fences(section)
    example: dict[str, Any] = {}
    exec(code, example)
    alerted = []
    for cause in StageCause:
        example["watch"](StageChange("triage", "serving", "shadowing", "same text", "", cause))
        if capsys.readouterr().out:
            alerted.append(cause)
    assert alerted == [StageCause.CANARY_DIFF]


def test_an_example_cannot_reach_the_network(tmp_path):
    done, _ = _run("import socket\nsocket.create_connection(('127.0.0.1', 9))\n", tmp_path)
    assert done.returncode != 0
    assert "network access: socket." in done.stderr


@pytest.mark.parametrize("code", WITH_PROVIDER)
def test_provider_example_is_valid_and_its_imports_exist(code):
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                importlib.import_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = importlib.import_module(node.module or "")
            assert [a.name for a in node.names if not hasattr(module, a.name)] == []


def test_every_example_is_python_that_is_run_or_marked():
    assert OFFLINE
    assert len(OFFLINE) + len(WITH_PROVIDER) == len(EXAMPLES)
    for code, line in EXAMPLES:
        marked = code.splitlines()[0] == NEEDS_PROVIDER
        assert (NEEDS_PROVIDER in code) == marked, f"README.md:{line}: the mark is not first"
    for language, code, line in FENCES:
        if language != "python":
            assert "ai_crystallization import" not in code, f"README.md:{line}: mark it python"


def test_only_public_names_are_used():
    public = set(ai_crystallization.__all__)
    for code, line in EXAMPLES:
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.Import):
                names = {alias.name for alias in node.names}
                assert not any(n.startswith("ai_crystallization") for n in names), line
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, line
                if (node.module or "").partition(".")[0] == "ai_crystallization":
                    assert node.module == "ai_crystallization", line
                    assert {alias.name for alias in node.names} <= public, line
    # In the text, a call is written `name()` and a decorator `@name`.
    prose = re.sub(r"^```.*?^```$", "", README, flags=re.DOTALL | re.MULTILINE)
    spans = re.findall(r"`([^`\n]+)`", prose)
    called = {s.partition("(")[0].removeprefix("@") for s in spans if "(" in s or s[0] == "@"}
    assert called
    assert called <= public


def test_the_stated_cap_and_look_counts_are_those_of_the_code():
    # A measured run states its own counts, which are not the cap.
    text = " ".join(README.replace(_section("Measured results"), "").split())
    caps = re.findall(r"(\d+) (?:writing calls|writing tries|new tries)", text)
    assert set(caps) == {str(MAX_TRIES)}
    [percent] = re.findall(r"is (\d+)% by default \(`error_limit`\)", text)
    looks = re.findall(r"(\d+) (?:comparisons without a difference|with at most (\d+))", text)
    stated = tuple((int(count), int(allowed or 0)) for count, allowed in looks)
    assert stated == error_limit_looks(int(percent) / 100, int(caps[0]))


def test_the_status_words_for_a_rule_that_can_no_longer_come_on_are_those_printed():
    route = RouteStatus("triage", Stage.SHADOWING, (), rule_failed=True, rewrite_possible=True)
    printed = cli._status([route]).removeprefix("triage: shadowing, ").split("; ")
    assert len(printed) == 2
    assert [words for words in printed if f"`{words}`" not in README] == []


def test_stated_python_version_is_the_supported_one():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lowest = project["requires-python"].removeprefix(">=")
    assert re.findall(r"Python (\d[\d.]*\d) or newer", README) == [lowest]


def test_each_guarantee_names_an_existing_test():
    guarantees = _section("Safety guarantees").split("\n- ")[1:]
    assert guarantees
    for guarantee in guarantees:
        [(file, name)] = re.findall(r"`(tests/test_\w+\.py)::(test_\w+)`", guarantee)
        tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
        assert name in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}, name


PUBLIC = "https://github.com/pyultrasync/ai-crystallization/"


def _addresses(text: str) -> tuple[list[str], list[str]]:
    """(links, image sources) outside the fenced blocks, in Markdown and in HTML."""
    prose = re.sub(r"^```.*?^```$", "", text, flags=re.DOTALL | re.MULTILINE)
    by_reference = re.findall(r"!\[[^\]]*\](?!\()", prose)
    assert not by_reference, f"write the address of an image inline: {by_reference}"
    images = re.findall(r"!\[[^\]]*\]\(\s*<?([^)>\s]*)", prose)
    without_images = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", prose)
    links = re.findall(r"\]\(\s*<?([^)>\s]*)", without_images)
    links += re.findall(r"^ {0,3}\[[^\]]+\]:\s*<?([^>\s]+)", prose, flags=re.MULTILINE)

    class Tags(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for name, value in attrs:
                if name == "href":
                    links.append(value or "")
                elif name == "src":
                    images.append(value or "")
                elif name == "srcset":
                    images.extend(part.split()[0] for part in (value or "").split(","))

    Tags().feed(prose)
    return links, images


def _relative(text: str) -> list[str]:
    """The addresses that work only next to the repository's files. A link to a heading of the
    same page (`#...`) is not one; an image has no such form."""
    links, images = _addresses(text)
    return [a for a in links if not a.startswith(("https://", "http://", "#"))] + [
        a for a in images if not a.startswith("https://")
    ]


def test_every_link_and_image_is_absolute_or_a_heading_of_the_page():
    links, images = _addresses(README)
    assert links and images
    assert _relative(README) == []


@pytest.mark.parametrize(
    "text",
    [
        "[a](x.md)",
        "[a](<x.md>)",
        '[a](x.md "title")',
        "[a][b]\n\n[b]: x.md",
        "![a](x.md)",
        "[![a](x.md)](https://example.com)",
        "[![a](https://example.com/a.png)](x.md)",
        '<a href="x.md">a</a>',
        "<img src='x.md'>",
        '<source srcset="https://example.com/a.png 1x, x.md 2x">',
    ],
)
def test_a_relative_address_is_found_in_each_form(text):
    assert _relative(text) == ["x.md"]


def test_every_image_of_the_project_is_a_file_in_assets():
    ours = [a.removeprefix(PUBLIC) for a in _addresses(README)[1] if a.startswith(PUBLIC)]
    assert ours
    files = {path.name for path in (ROOT / "assets").iterdir()}  # exact case on every system
    for address in ours:
        found = re.fullmatch(r"raw/[^/]+/assets/([^/]+)", address)
        assert found and found[1] in files, address


def test_the_setup_prompt_names_the_skill_file_and_the_skill_is_named_after_its_folder():
    [prompt] = [code for _, code, _ in FENCES if code.startswith("Set up ai-crystallization")]
    [path] = re.findall(r"/main/(\S+/SKILL\.md)$", prompt, flags=re.MULTILINE)
    assert path == ".claude/skills/ai-crystallization/SKILL.md"
    skill = ROOT / path
    front_matter = skill.read_text(encoding="utf-8").split("---\n")[1]
    assert re.findall(r"^name: (.+)$", front_matter, flags=re.MULTILINE) == [skill.parent.name]
