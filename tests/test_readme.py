"""README.md: its example runs, its addresses resolve and the values it states are the code's."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tomllib
from html.parser import HTMLParser
from pathlib import Path

import pytest

import ai_crystallization
from ai_crystallization.build import _IDENTICAL_ANSWERS
from ai_crystallization.canary import DEFAULT_CANARY_RATE
from ai_crystallization.lifecycle import DEFAULT_MIN_WINDOW
from ai_crystallization.state import (
    DEFAULT_ERROR_LIMIT,
    LAST_CHECKS,
    MAX_TRIES,
    error_limit_looks,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
TEXT = " ".join(README.split())

# Runs the file argv[1] with every use of a socket refused.
RUNNER = """
import runpy, sys

def refuse(event, args):
    if event.startswith("socket."):
        raise RuntimeError(f"network access: {event}")

sys.addaudithook(refuse)
runpy.run_path(sys.argv[1], run_name="__main__")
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


def _section(title: str) -> str:
    return README.partition(f"\n## {title}\n")[2].partition("\n## ")[0]


def _run(code: str, folder: Path) -> subprocess.CompletedProcess[str]:
    """Run `code` in a fresh interpreter whose working, home and temporary folders are in
    `folder`, with no provider setting or key."""
    work = folder / "work"
    work.mkdir()
    (work / "example.py").write_text(code, encoding="utf-8")
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("ANTHROPIC_", "OPENAI_", "AI_CRYSTALLIZATION_"))
    }
    env |= {name: str(work) for name in ("HOME", "TMPDIR", "TEMP", "TMP")}
    env |= {"PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, "-c", RUNNER, "example.py"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


def test_the_example_prints_the_stages_shown_and_leaves_no_file(tmp_path):
    [(_, code, _), (_, shown, _)] = _fences(_section("Example"))
    assert [code] == [code for language, code, _ in FENCES if language == "python"]
    done = _run(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == shown
    assert [path.name for path in (tmp_path / "work").iterdir()] == ["example.py"]


def test_an_example_cannot_reach_the_network(tmp_path):
    done = _run("import socket\nsocket.create_connection(('127.0.0.1', 9))\n", tmp_path)
    assert done.returncode != 0
    assert "network access: socket." in done.stderr


@pytest.mark.parametrize("page", ["README.md", "docs/guide.md"])
def test_only_public_names_are_used(page):
    public = set(ai_crystallization.__all__)
    text = (ROOT / page).read_text(encoding="utf-8")
    for language, code, line in _fences(text):
        if language != "python":
            assert "ai_crystallization import" not in code, f"{page}:{line}: mark it python"
            continue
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
    prose = re.sub(r"^```.*?^```$", "", text, flags=re.DOTALL | re.MULTILINE)
    spans = re.findall(r"`([^`\n]+)`", prose)
    called = {s.partition("(")[0].removeprefix("@") for s in spans if "(" in s or s[0] == "@"}
    assert called
    assert called <= public


@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        (r"your own rule (\d+)", DEFAULT_MIN_WINDOW),
        (r"wrote at least (\d+)", error_limit_looks(DEFAULT_ERROR_LIMIT, MAX_TRIES)[0][0]),
        (r"1 code answer in (\d+)", round(1 / DEFAULT_CANARY_RATE)),
        (r"last (\d+) checks", LAST_CHECKS),
        (r"in (\d+)% or more", round(DEFAULT_ERROR_LIMIT * 100)),
        (r"at least (\w+) times", {3: "three"}[_IDENTICAL_ANSWERS]),
    ],
)
def test_stated_numbers_are_those_of_the_code(pattern, value):
    assert re.findall(pattern, TEXT) == [str(value)]


def test_the_results_are_those_of_the_results_page():
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    measured = re.findall(
        r"^\| \w+ \|.+\| (\d+) \| \d+ \| (\d+) \| (\d+) \|$", page, flags=re.MULTILINE
    )
    shown = re.findall(r"^\|.+\| (\d+) \| (\d+) \| (\d+) \|$", README, flags=re.MULTILINE)
    assert len(shown) == 4
    assert shown == measured
    [(calls, writing)] = re.findall(r"(\d+) calls each.+ in (\d+) more calls", TEXT)
    text = " ".join(page.split())
    assert f"Each job had {calls} calls" in text
    assert f"in {writing} writing calls in all" in text


def test_stated_python_version_is_the_supported_one():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lowest = project["requires-python"].removeprefix(">=")
    assert re.findall(r"Python (\d[\d.]*\d) or newer", README) == [lowest]
    assert set(re.findall(r"[Pp]ython[- ](\d+\.\d+)", README)) == {lowest}  # the badge too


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


def _anchors(markdown: str) -> list[str]:
    """The address GitHub gives each heading."""
    prose = re.sub(r"^```.*?^```$", "", markdown, flags=re.M | re.S)
    headings = re.findall(r"^#+ (.+)$", prose, flags=re.M)
    return [re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-") for text in headings]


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
    "page",
    [
        "README.md",
        "CHANGELOG.md",
        "SECURITY.md",
        ".claude/skills/ai-crystallization/README.md",
        ".claude/skills/ai-crystallization/SKILL.md",
    ],
)
def test_every_full_address_of_a_project_file_names_a_file_and_a_heading_of_it(page):
    links, _ = _addresses((ROOT / page).read_text(encoding="utf-8"))
    assert [a for a in links if a.startswith(PUBLIC.rstrip("/") + "#")] == []
    ours = [a.removeprefix(PUBLIC) for a in links if a.startswith(PUBLIC)]
    files = [a.removeprefix("blob/main/") for a in ours if a.startswith("blob/main/")]
    assert files
    for address in files:
        file, _, anchor = address.partition("#")
        assert (ROOT / file).is_file(), address
        if anchor:
            assert anchor in _anchors((ROOT / file).read_text(encoding="utf-8")), address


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
