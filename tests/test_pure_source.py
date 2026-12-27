"""Model-written source: what is refused, what runs, and the step limit (hermetic)."""

from __future__ import annotations

import json

import pytest

from ai_crystallization import CrystalMiss
from ai_crystallization.pure_source import SourceRefused, check_source, source_output

pytestmark = pytest.mark.unit

ONE_FUNCTION = "exactly one function"


def _body(*lines: str) -> str:
    return "def answer(data):\n" + "".join(f"    {line}\n" for line in lines)


def _run(source: str, data: object = None) -> object:
    return json.loads(source_output(source, "", json.dumps(data)))


@pytest.mark.parametrize(
    ("source", "cause"),
    [
        ("import os\n" + _body("return 1"), "line 1: Import "),
        (_body("from os import path", "return 1"), "line 2: ImportFrom "),
        (_body("return open('x')"), "open"),
        (_body("print(data)", "return 1"), "print"),
        (_body("return eval('1')"), "eval"),
        (_body("exec('1')"), "exec"),
        (_body("return getattr(data, 'x')"), "getattr"),
        (_body("return __import__('os')"), "__import__"),
        (_body("return data.__class__"), ".__class__"),
        (_body("return '{0.real}'.format(1)"), ".format"),
        (_body("return f'{data.__class__}'"), ".__class__"),
        (_body("data.copy = 1"), "assigning to .copy"),
        (_body("_step = len", "return 1"), "_step"),
        (_body("global x", "x = 1"), "Global"),
        (_body("yield 1"), "Yield"),
        (_body("try:", "    return 1", "except:", "    pass"), "Try"),
        (_body("class A:", "    pass"), "ClassDef"),
        ("async def answer(data):\n    return 1\n", "AsyncFunctionDef"),
        (_body("return (x async for x in data)"), "async"),
        ("x = 1\n" + _body("return x"), ONE_FUNCTION),
        ("def answer(data, x=1):\n    return x\n", ONE_FUNCTION),
        ("def reply(data):\n    return 1\n", ONE_FUNCTION),
        ("", ONE_FUNCTION),
        ("return 1", ONE_FUNCTION),
        ("Here is the function you asked for.", "SyntaxError"),
        (_body("return 1") + "\0", "not usable Python source"),
    ],
)
def test_refused_source_never_runs(monkeypatch, source, cause):
    ran = []
    monkeypatch.setattr(
        "ai_crystallization.pure_source.exec", lambda *args: ran.append(args), raising=False
    )
    for use in (check_source, lambda text: source_output(text, "", "1")):
        with pytest.raises(SourceRefused) as caught:
            use(source)
        assert cause in str(caught.value)
    assert ran == []


def test_ordinary_code_runs():
    source = _body(
        '"""Longest words first."""',
        "def clean(word: str) -> str:",
        "    return word.strip().lower()",
        "words = [clean(w) for w in data['words'] if w]",
        "words.sort(key=lambda w: (-len(w), w))",
        "while len(words) > 2:",
        "    words.pop()",
        "return f'{len(words):02d} {words}'",
    )
    assert _run(source, {"words": ["b ", "", "Abc", "a"]}) == "02 ['abc', 'a']"


def test_none_is_a_miss():
    with pytest.raises(CrystalMiss):
        _run(_body("return None"))


@pytest.mark.parametrize(
    "lines",
    [
        ["while True:", "    pass"],
        ["seen = [1]", "for x in seen:", "    seen.append(x)"],
        ["seen = [1]", "return [seen.append(x) for x in seen]"],
        ["f = lambda n: n and f(n - 1) + f(n - 1)", "return f(40)"],
        ["def f(n):", "    return n and f(n - 1) + f(n - 1)", "return f(40)"],
    ],
    ids=["while", "for", "comprehension", "lambda", "function"],
)
def test_endless_work_hits_the_step_limit(lines):
    with pytest.raises(RuntimeError, match="steps"):
        _run(_body(*lines))


def test_steps_are_counted_per_answer():
    source = _body("return sum(1 for _ in range(60000))")
    assert [_run(source), _run(source)] == [60000, 60000]
