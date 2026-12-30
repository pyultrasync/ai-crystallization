"""The model-written builder on a function decorated with @crystallize (hermetic)."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Route,
    crystallize,
    generate_candidate,
    read_ledger,
)
from ai_crystallization.__main__ import main
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit

GOOD = 'def answer(data):\n    return {"result": data["text"].upper()}\n'
ROUTE = Route(key="r", input_schema=BaseModel, output_schema=BaseModel, instructions="")
MODULE = """
from pathlib import Path
from ai_crystallization import CrystalRegistry, crystallize

@crystallize(crystals=CrystalRegistry(), root=Path({root!r}), name="shout")
def shout(text: str) -> str:
    return text.upper()

def plain(text: str) -> str:
    return text
"""


class Model:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, *, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return GOOD


class App:
    """One process: a decorated function and its registry on the state under `root`."""

    def __init__(self, root: Path, prefix: str = "", **settings) -> None:
        self.root = root
        self.live: list[str] = []
        self.crystals = CrystalRegistry()

        @crystallize(
            crystals=self.crystals,
            root=root,
            name="shout",
            canary_rng=lambda: 0.99,
            min_window=2,
            **settings,
        )
        def shout(text: str) -> str:
            """Upper-case the text."""
            self.live.append(text)
            return prefix + text.upper()

        self.shout = shout

    def record(self) -> None:
        for text in "abcde":
            self.shout(text)

    def state(self):
        store = StateStore(self.root / "state.db")
        store.load()
        return store.get_route("shout")

    def shadowed(self) -> list[tuple[str, str | None]]:
        return [(r.outcome, r.candidate) for r in read_ledger(self.root / "state.db")]


@pytest.fixture
def model() -> Model:
    return Model()


def test_built_candidate_is_shadowed_promoted_and_serves_after_a_restart(tmp_path, model):
    app = App(tmp_path, error_limit=0)
    app.record()
    result = generate_candidate(app.shout, model=model)
    assert (result.route_key, result.outcome) == ("shout", "registered")
    [prompt] = model.prompts
    assert "Task: Upper-case the text." in prompt
    assert 'Input: {"text":"a"}\nOutput: {"result":"A"}' in prompt
    identity = result.crystal.identity
    assert identity.startswith("ai_crystallization.pure_source.source_output@")

    app.shout("f")  # compared; the route stays where it is
    assert app.state() is None
    assert app.shadowed() == [("match", identity)]
    assert app.shout("g") == "G"
    assert app.shadowed() == [("match", identity)] * 2
    assert (app.state().stage, app.state().promoted_candidate) == ("serving", identity)

    restarted = App(tmp_path, prefix="live ", error_limit=0)
    assert restarted.shout("never recorded") == "NEVER RECORDED"
    assert restarted.live == []
    assert len(model.prompts) == 1


def test_the_last_registered_or_built_candidate_is_current(tmp_path, model):
    def by_hand(payload):
        return payload.text.upper()

    def by_hand_later(payload):
        return payload.text.upper() + ""

    app = App(tmp_path)
    first = app.crystals.register(Crystal(route_key="shout", impl=by_hand))
    app.record()
    built = generate_candidate(app.shout, model=model).crystal
    app.shout("x")
    later = app.crystals.register(Crystal(route_key="shout", impl=by_hand_later))
    app.shout("y")
    used = [candidate for _, candidate in app.shadowed()]
    assert (used[0], used[-2:]) == (first.identity, [built.identity, later.identity])


def test_only_the_developer_starts_the_builder(tmp_path, model, monkeypatch):
    monkeypatch.setattr("ai_crystallization.generate.configured_model", lambda: model)
    app = App(tmp_path)
    for _ in range(50):
        app.shout("a")
    assert app.state().stage == "serving"
    assert model.prompts == []

    other = App(tmp_path / "other")
    other.record()
    assert model.prompts == []
    assert generate_candidate(other.shout).outcome == "registered"
    assert len(model.prompts) == 1


def test_bad_targets_are_refused_before_a_model_call(tmp_path, model):
    app = App(tmp_path)
    app.record()
    with pytest.raises(TypeError, match="not a Route or a function decorated with @crystallize"):
        generate_candidate(lambda text: text, model=model)
    with pytest.raises(TypeError, match="brings its own"):
        generate_candidate(app.shout, state_path=tmp_path / "state.db", model=model)
    with pytest.raises(TypeError, match="needs state_path and crystals"):
        generate_candidate(ROUTE, model=model)
    assert model.prompts == []


@pytest.fixture
def module(tmp_path, monkeypatch) -> str:
    """An importable module with a decorated function that has recorded calls."""
    name = f"decorated_app_{tmp_path.name}"
    (tmp_path / f"{name}.py").write_text(MODULE.format(root=str(tmp_path / "root")))
    monkeypatch.syspath_prepend(tmp_path)
    App(tmp_path / "root").record()
    return name


def test_command_builds_for_a_decorated_function(tmp_path, module, model, capsys):
    assert main([f"{module}:shout"], model=model) == 0
    assert "shout: registered: version 1" in capsys.readouterr().out
    assert len(model.prompts) == 1

    app = App(tmp_path / "root")  # the app's next start
    app.shout("f")
    app.shout("g")
    [(outcome, candidate), second] = app.shadowed()
    assert second == (outcome, candidate)
    assert outcome == "match"
    assert candidate.startswith("ai_crystallization.pure_source.source_output@")


@pytest.mark.parametrize(
    ("argv", "reason"),
    [
        (["{module}:plain"], "is not a Route or a function decorated with @crystallize"),
        (["{module}:missing"], "cannot resolve"),
        (["no_such_module_here:shout"], "cannot resolve"),
        (["not a reference"], "cannot resolve"),
        (["{module}:shout", "--state", "s.db"], "leave out --state"),
        ([f"{__name__}:ROUTE"], "a Route needs --state"),
    ],
)
def test_command_refuses_a_bad_target_before_a_model_call(module, model, capsys, argv, reason):
    with pytest.raises(SystemExit) as stopped:
        main([arg.format(module=module) for arg in argv], model=model)
    assert stopped.value.code == 2
    assert reason in capsys.readouterr().err
    assert model.prompts == []


def test_python_m_still_runs_the_builder(module, model, monkeypatch, capsys):
    monkeypatch.setattr("ai_crystallization.generate.configured_model", lambda: model)
    monkeypatch.setattr(sys, "argv", ["ai_crystallization", f"{module}:shout"])
    monkeypatch.delitem(sys.modules, "ai_crystallization.__main__")
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("ai_crystallization", run_name="__main__")
    assert stopped.value.code == 0
    assert "shout: registered: version 1" in capsys.readouterr().out
    assert len(model.prompts) == 1
