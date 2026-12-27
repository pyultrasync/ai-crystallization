"""Hermetic scaffold tests: registry, serving with fake model, shadow ledger,
lifecycle evidence gates. No network anywhere."""

from __future__ import annotations

import ast
import pathlib

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    ModelReplyInvalid,
    Route,
    RouteExists,
    RouteRegistry,
    Stage,
    TransitionRefused,
    advance,
    demote,
    fake_model,
    serve_route,
    serve_with_shadow,
    shadow_window,
)

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


def _route() -> Route:
    return Route(
        key="greet",
        input_schema=GreetIn,
        output_schema=GreetOut,
        instructions="Return a greeting for the given name.",
    )


def test_route_registry_rejects_duplicate_keys():
    reg = RouteRegistry()
    reg.register(_route())
    with pytest.raises(RouteExists):
        reg.register(_route())


def test_serve_route_validates_against_schema():
    out = serve_route(
        _route(), GreetIn(name="Amir"), model=fake_model(['{"greeting": "hello Amir"}'])
    )
    assert out == GreetOut(greeting="hello Amir")


def test_serve_route_retries_once_with_error_feedback_then_fails_loud():
    ok_second = serve_route(
        _route(), GreetIn(name="A"), model=fake_model(["not json", '{"greeting": "hi A"}'])
    )
    assert ok_second.greeting == "hi A"
    with pytest.raises(ModelReplyInvalid):
        serve_route(_route(), GreetIn(name="A"), model=fake_model(["not json", "still not json"]))


def _crystal_greet(payload: BaseModel) -> BaseModel:
    if not isinstance(payload, GreetIn) or not payload.name.isalpha():
        raise CrystalMiss("unrecognized input")
    return GreetOut(greeting=f"hello {payload.name}")


def test_shadow_match_diff_and_miss_rows(tmp_path):
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_crystal_greet))
    ledger = tmp_path / "shadow.jsonl"
    clock = iter(range(100))

    live = serve_with_shadow(
        _route(),
        GreetIn(name="Amir"),
        crystals,
        ledger,
        model=fake_model(['{"greeting": "hello Amir"}']),
        now=lambda: float(next(clock)),
    )
    assert live.greeting == "hello Amir"

    serve_with_shadow(
        _route(),
        GreetIn(name="Bea"),
        crystals,
        ledger,
        model=fake_model(['{"greeting": "yo Bea"}']),
        now=lambda: float(next(clock)),
    )
    serve_with_shadow(
        _route(),
        GreetIn(name="X9"),
        crystals,
        ledger,
        model=fake_model(['{"greeting": "hello X9"}']),
        now=lambda: float(next(clock)),
    )

    win = shadow_window(ledger, "greet")
    assert (win.total, win.matches, win.diffs, win.misses) == (3, 1, 1, 1)


def test_promotion_requires_clean_sufficient_window(tmp_path):
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_crystal_greet))
    ledger = tmp_path / "shadow.jsonl"
    for i in range(25):
        serve_with_shadow(
            _route(),
            GreetIn(name="Amir"),
            crystals,
            ledger,
            model=fake_model(['{"greeting": "hello Amir"}']),
            now=lambda i=i: float(i),
        )
    win = shadow_window(ledger, "greet")
    assert advance(Stage.SHADOWING, window=win) is Stage.SERVING


def test_promotion_refused_on_dirty_or_thin_window(tmp_path):
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_crystal_greet))
    ledger = tmp_path / "shadow.jsonl"
    serve_with_shadow(
        _route(),
        GreetIn(name="Bea"),
        crystals,
        ledger,
        model=fake_model(['{"greeting": "yo Bea"}']),
        now=lambda: 0.0,
    )
    win = shadow_window(ledger, "greet")
    with pytest.raises(TransitionRefused):
        advance(Stage.SHADOWING, window=win)


def test_lifecycle_edges():
    assert advance(Stage.RECORDED) is Stage.SCOUTED
    assert advance(Stage.SCOUTED) is Stage.BUILT
    assert advance(Stage.BUILT) is Stage.SHADOWING
    assert demote(Stage.SERVING) is Stage.SHADOWING
    with pytest.raises(TransitionRefused):
        demote(Stage.BUILT)
    with pytest.raises(TransitionRefused):
        advance(Stage.RETIRED)


def test_seam_scan_only_agent_constructs_clients():
    """Scan src/ for direct SDK/HTTP-client construction; only agent.py may contain them."""
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "ai_crystallization"
    allowed = {"agent.py"}
    forbidden_patterns = [
        "anthropic.",
        "httpx.",
        "requests.",
        "aiohttp.",
        "openai.",
    ]
    violations = []

    for py_file in src_root.glob("*.py"):
        if py_file.name in allowed:
            continue
        source = py_file.read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if any(module.startswith(p.strip(".")) for p in forbidden_patterns):
                    violations.append(f"{py_file.name}:{node.lineno}: import from {module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name.startswith(p.strip(".")) for p in forbidden_patterns):
                        violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
        # Also scan attribute access like anthropic.Anthropic(...)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                for p in forbidden_patterns:
                    base = p.strip(".")
                    if node.value.id == base.split(".")[0]:
                        violations.append(
                            f"{py_file.name}:{node.lineno}: attribute {node.value.id}.{node.attr}"
                        )

    assert not violations, "Direct model-client construction outside agent.py:\n" + "\n".join(
        violations
    )
