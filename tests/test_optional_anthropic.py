"""The Anthropic SDK is an optional extra: the base install imports and serves without it.

Absence is simulated in a fresh interpreter, so these tests pass with or without the SDK."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]

BLOCK_SDK = 'import sys\nsys.modules["anthropic"] = None\n'

SERVE = """
from pathlib import Path
from pydantic import BaseModel
from ai_crystallization import CrystalRegistry, Route, fake_model, serve

class GreetIn(BaseModel):
    name: str

class GreetOut(BaseModel):
    greeting: str

def ask(model):
    return serve(
        Route("greet", GreetIn, GreetOut, "Greet."),
        GreetIn(name="Amir"),
        state_path=Path("state.db"),
        crystals=CrystalRegistry(),
        model=model,
    )
"""

ASK_BUILT_IN = """
try:
    ask(None)
except ModuleNotFoundError as exc:
    print(exc.name, exc, sep="|")
"""


def _run(code: str, cwd: Path) -> str:
    """Run `code` in a fresh interpreter in `cwd`, without an API key, and return its output."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env["PYTHONPATH"] = os.pathsep.join([str(cwd), str(ROOT / "src")])
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_only_the_extra_requires_the_sdk():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"]: package for package in lock["package"]}

    required = {Requirement(text).name for text in project["dependencies"]}
    own = locked[project["name"]]
    assert {dep["name"] for dep in own["dependencies"]} == required  # the lock file is current

    # Everything a base install brings in, so a package that itself requires the SDK is caught.
    installed: set[str] = set()
    pending = list(own["dependencies"])
    while pending:
        dep = pending.pop()
        package = locked[dep["name"]]
        extras = package.get("optional-dependencies", {})
        found = [*package.get("dependencies", [])]
        for extra in dep.get("extra", []):
            found += extras.get(extra, [])
        pending += [new for new in found if new["name"] not in installed]
        installed.add(dep["name"])
    assert "pydantic-core" in installed
    assert "anthropic" not in installed

    assert project["optional-dependencies"]["anthropic"] == ["anthropic>=0.40"]
    assert [dep["name"] for dep in own["optional-dependencies"]["anthropic"]] == ["anthropic"]


def test_a_supplied_model_serves_without_the_sdk(tmp_path):
    ask = """print(ask(fake_model(['{"greeting": "hello Amir"}'])).greeting)"""
    assert _run(BLOCK_SDK + SERVE + ask, tmp_path) == "hello Amir"


def test_the_built_in_model_without_the_sdk_names_the_extra(tmp_path):
    name, _, message = _run(BLOCK_SDK + SERVE + ASK_BUILT_IN, tmp_path).partition("|")
    assert name == "anthropic"
    assert "ai-crystallization[anthropic]" in message


def test_a_broken_sdk_install_is_not_reported_as_a_missing_extra(tmp_path):
    (tmp_path / "anthropic.py").write_text("import sdk_dependency_that_is_missing\n")
    name, _, message = _run(SERVE + ASK_BUILT_IN, tmp_path).partition("|")
    assert name == "sdk_dependency_that_is_missing"
    assert "ai-crystallization[anthropic]" not in message
