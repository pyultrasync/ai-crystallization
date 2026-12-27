"""Timeouts and bounded retries of the built-in providers (no network, no real sleep)."""

from __future__ import annotations

import http.client
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
import urllib.response
from email.message import Message
from pathlib import Path

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CrystalRegistry,
    ModelCallFailed,
    Route,
    TokenUsage,
    agent,
    configured_model,
    read_calls,
    read_corpus,
    serve,
)

pytestmark = pytest.mark.unit

TEXT = '{"greeting":"hi"}'
ANTHROPIC_REPLY = {
    "id": "m",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": TEXT}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 11, "output_tokens": 7},
}
OPENAI_REPLY = {
    "choices": [{"message": {"content": TEXT}}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
}


class Greet(BaseModel):
    greeting: str


class Wire:
    """Gives each request the next outcome, a status or an exception; the last one repeats."""

    def __init__(self) -> None:
        self.outcomes: list[int | Exception] = [200]
        self.timeouts: list[float] = []  # one per request sent

    def next(self, timeout: float) -> int:
        self.timeouts.append(timeout)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def waits(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(agent, "_sleep", waited.append)
    return waited


@pytest.fixture(params=["anthropic", "openai-compatible"])
def provider(request):
    return request.param


@pytest.fixture
def wire(monkeypatch, provider, waits):
    """Replaces the transport below the real Anthropic SDK and the real urllib client."""
    wire = Wire()

    def send(client, request, **_):
        [timeout] = set(request.extensions["timeout"].values())
        return httpx2.Response(wire.next(timeout), json=ANTHROPIC_REPLY, request=request)

    def http_open(handler, request):
        status = wire.next(request.timeout)
        body = io.BytesIO(json.dumps(OPENAI_REPLY).encode())
        reply = urllib.response.addinfourl(body, Message(), request.full_url, status)
        reply.msg = "status text"
        return reply

    monkeypatch.setattr(httpx2.Client, "send", send)
    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", http_open)
    monkeypatch.setattr(urllib.request, "getproxies", dict)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setenv("AI_CRYSTALLIZATION_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://caller.test/v1")
    return wire


def _outcome(failure: int | str, provider: str) -> int | Exception:
    if isinstance(failure, int):
        return failure
    if provider == "anthropic":
        return {"timeout": httpx2.ReadTimeout, "refused": httpx2.ConnectError}[failure](failure)
    return TimeoutError() if failure == "timeout" else urllib.error.URLError(failure)


@pytest.mark.parametrize("failure", [408, 429, 500, 503, 529, "timeout", "refused"])
def test_one_transient_failure_is_retried(wire, waits, provider, failure):
    wire.outcomes = [_outcome(failure, provider), 200]
    assert configured_model()(system="s", prompt="p").text == TEXT
    assert wire.timeouts == [agent.DEFAULT_TIMEOUT_S] * 2
    assert waits == [1.0]


@pytest.mark.parametrize("failure", [529, "timeout"])
def test_exhausted_attempts_raise_the_typed_error(wire, waits, provider, failure):
    wire.outcomes = [_outcome(failure, provider)]
    with pytest.raises(ModelCallFailed, match="after 3 attempts") as caught:
        configured_model()(system="s", prompt="p")
    assert caught.value.attempts == len(wire.timeouts) == agent.DEFAULT_MAX_ATTEMPTS == 3
    assert waits == [1.0, 2.0]
    cause = caught.value.__cause__
    if failure == "timeout":
        assert isinstance(cause, (anthropic.APITimeoutError, TimeoutError))
    else:
        assert isinstance(cause, (anthropic.APIStatusError, urllib.error.HTTPError))


def test_one_attempt_makes_one_request(wire, waits):
    wire.outcomes = [503]
    with pytest.raises(ModelCallFailed):
        configured_model(max_attempts=1)(system="s", prompt="p")
    assert len(wire.timeouts) == 1
    assert waits == []


@pytest.mark.parametrize("status", [400, 401, 404])
def test_other_provider_errors_are_raised_at_once_unchanged(wire, waits, status):
    wire.outcomes = [status]
    with pytest.raises((anthropic.APIStatusError, urllib.error.HTTPError)):
        configured_model()(system="s", prompt="p")
    assert len(wire.timeouts) == 1
    assert waits == []


def test_a_retried_call_is_recorded_once_and_a_failed_one_not_at_all(tmp_path, wire):
    route = Route(key="greet", input_schema=Greet, output_schema=Greet, instructions="Greet.")

    def ask():
        return serve(
            route,
            Greet(greeting="?"),
            state_path=tmp_path / "state.db",
            crystals=CrystalRegistry(),
        )

    wire.outcomes = [503, 200]
    assert ask() == Greet(greeting="hi")
    wire.outcomes = [503]
    with pytest.raises(ModelCallFailed):
        ask()
    [row] = read_calls(tmp_path / "state.db")
    assert row.usage == TokenUsage(input_tokens=11, output_tokens=7)
    assert len(read_corpus("greet", tmp_path / "state.db")) == 1


@pytest.mark.parametrize(
    ("error", "raised", "attempts"),
    [
        (ConnectionResetError(), ModelCallFailed, 3),
        (http.client.IncompleteRead(b""), ModelCallFailed, 3),
        (RuntimeError(), RuntimeError, 1),
    ],
    ids=["reset", "cut-off", "unknown"],
)
def test_a_supplied_client_is_retried_on_known_errors_only(waits, error, raised, attempts):
    calls = []

    def client(url, *, headers, body):
        calls.append(url)
        raise error

    model = configured_model(
        "openai-compatible", model="m", base_url="http://x.test", client=client
    )
    with pytest.raises(raised):
        model(system="s", prompt="p")
    assert len(calls) == attempts


def test_the_error_is_caught_without_the_anthropic_extra():
    code = """
import sys
sys.modules["anthropic"] = None
from ai_crystallization import ModelCallFailed, agent, configured_model
agent._sleep = lambda seconds: None
def client(url, *, headers, body):
    raise TimeoutError
try:
    configured_model("openai-compatible", model="m", base_url="http://x.test", client=client)(
        system="s", prompt="p"
    )
except ModelCallFailed as exc:
    print(exc.attempts)
"""
    src = Path(agent.__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=src, capture_output=True, text=True, timeout=60
    )
    assert (done.returncode, done.stdout.strip()) == (0, "3"), done.stderr
