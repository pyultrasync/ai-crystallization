"""Choosing the built-in model's provider, and the chat completions client (hermetic)."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request
import urllib.response
from email.message import Message
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from ai_crystallization import (
    CrystalRegistry,
    ModelReplyInvalid,
    Route,
    TokenUsage,
    agent,
    configured_model,
    read_calls,
    serve,
)

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route(
    key="greet",
    input_schema=GreetIn,
    output_schema=GreetOut,
    instructions="Return a greeting for the given name.",
)
TEXT = '{"greeting":"hi"}'
ANSWER = GreetOut(greeting="hi")
USAGE = TokenUsage(input_tokens=11, output_tokens=7)
WIRE_USAGE = {"prompt_tokens": 11, "completion_tokens": 7}
BASE = "http://caller.test/v1"
KEY = "sk-secret-value"


class FakeClient:
    def __init__(self, content=TEXT, **extra):
        self.reply = {"choices": [{"message": {"content": content}}], **extra}
        self.calls = []

    def __call__(self, url, *, headers, body):
        self.calls.append(SimpleNamespace(url=url, headers=headers, body=body))
        return self.reply


@pytest.fixture
def http(monkeypatch):
    """Stands in for the built-in HTTP client."""
    client = FakeClient(usage=WIRE_USAGE)
    monkeypatch.setattr(agent, "_post_json", client)
    return client


@pytest.fixture
def anthropic_models(monkeypatch):
    """The model names a fake Anthropic SDK was asked for."""
    asked = []

    def create(*, model, **_):
        asked.append(model)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=TEXT)])

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **_: client))
    return asked


def _openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.test/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)


def _serve(root, model=None):
    answer = serve(
        ROUTE,
        GreetIn(name="Amir"),
        state_path=root / "state.db",
        crystals=CrystalRegistry(),
        model=model,
    )
    [row] = read_calls(root / "state.db")
    return answer, row.usage


def _with_client(client):
    return configured_model("openai-compatible", model="m", base_url=BASE, client=client)


def test_chosen_in_code_with_a_client(tmp_path):
    client = FakeClient(usage=WIRE_USAGE)
    assert _serve(tmp_path, _with_client(client)) == (ANSWER, USAGE)
    [call] = client.calls
    assert call.url == f"{BASE}/chat/completions"
    assert "Authorization" not in call.headers
    assert call.body["model"] == "m"
    assert [message["role"] for message in call.body["messages"]] == ["system", "user"]


def test_chosen_by_environment(tmp_path, monkeypatch, http):
    _openai_env(monkeypatch)
    monkeypatch.setenv("AI_CRYSTALLIZATION_PROVIDER", "openai-compatible")
    assert _serve(tmp_path) == (ANSWER, USAGE)
    [call] = http.calls
    assert call.url == "https://env.test/v1/chat/completions"
    assert call.body["model"] == "env-model"
    assert call.headers["Authorization"] == f"Bearer {KEY}"


def test_caller_choice_wins_and_the_env_key_stays_home(
    tmp_path, monkeypatch, http, anthropic_models
):
    _openai_env(monkeypatch)
    monkeypatch.setenv("AI_CRYSTALLIZATION_PROVIDER", "anthropic")
    model = configured_model("openai-compatible", model="caller-model", base_url=BASE)
    assert _serve(tmp_path, model) == (ANSWER, USAGE)
    [call] = http.calls
    assert call.url == f"{BASE}/chat/completions"
    assert call.body["model"] == "caller-model"
    assert "Authorization" not in call.headers
    assert anthropic_models == []


def test_caller_picks_anthropic_over_the_environment(tmp_path, monkeypatch, http, anthropic_models):
    _openai_env(monkeypatch)
    monkeypatch.setenv("AI_CRYSTALLIZATION_PROVIDER", "openai-compatible")
    answer, _ = _serve(tmp_path, configured_model("anthropic", model="claude-x"))
    assert answer == ANSWER
    assert anthropic_models == ["claude-x"]
    assert http.calls == []


@pytest.mark.parametrize("env_model", [None, "claude-env"])
def test_openai_settings_alone_do_not_change_the_default(
    tmp_path, monkeypatch, http, anthropic_models, env_model
):
    _openai_env(monkeypatch)
    if env_model is not None:
        monkeypatch.setenv("ANTHROPIC_MODEL", env_model)
    answer, _ = _serve(tmp_path)
    assert answer == ANSWER
    assert anthropic_models == [env_model or agent.DEFAULT_MODEL]
    assert http.calls == []


@pytest.mark.parametrize("by_env", [False, True], ids=["code", "environment"])
@pytest.mark.parametrize("value", ["opnai", ""])
def test_unknown_provider_is_refused(monkeypatch, http, value, by_env):
    _openai_env(monkeypatch)
    if by_env:
        monkeypatch.setenv("AI_CRYSTALLIZATION_PROVIDER", value)
    with pytest.raises(ValueError) as caught:
        configured_model(None if by_env else value)
    for part in (repr(value), "anthropic", "openai-compatible"):
        assert part in str(caught.value)
    assert http.calls == []


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
@pytest.mark.parametrize("name", ["OPENAI_MODEL", "OPENAI_BASE_URL"])
def test_missing_setting_is_named(monkeypatch, http, name, value):
    _openai_env(monkeypatch)
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name) as caught:
        configured_model("openai-compatible")
    assert KEY not in str(caught.value)
    assert http.calls == []


@pytest.mark.parametrize(
    ("provider", "settings", "named"),
    [
        ("openai-compatible", {"base_url": "file:///etc/x", "api_key": KEY}, "base_url"),
        ("openai-compatible", {"base_url": BASE, "api_key": f"{KEY}\n"}, "api_key"),
        ("anthropic", {"api_key": KEY}, "api_key"),
    ],
    ids=["file-url", "newline-in-key", "key-with-anthropic"],
)
def test_unusable_setting_is_named_without_the_key(http, provider, settings, named):
    with pytest.raises(ValueError, match=named) as caught:
        configured_model(provider, model="m", **settings)
    assert KEY not in str(caught.value)
    assert http.calls == []


@pytest.mark.parametrize(
    "extra",
    [{}, {"usage": None}, {"usage": {"prompt_tokens": 11}}],
    ids=["absent", "null", "partial"],
)
def test_unreported_usage_is_none(tmp_path, extra):
    assert _serve(tmp_path, _with_client(FakeClient(**extra))) == (ANSWER, None)


@pytest.mark.parametrize(
    "reply",
    [
        {"error": {"message": "no such model"}},
        {"choices": []},
        [],
        {"choices": [{"message": {"content": [{"type": "text", "text": TEXT}]}}]},
    ],
    ids=["error-object", "empty-choices", "list", "non-text"],
)
def test_reply_without_text_is_invalid(reply):
    model = _with_client(lambda url, *, headers, body: reply)
    with pytest.raises(ModelReplyInvalid):
        model(system="s", prompt="p")


def test_null_content_is_empty_text():
    assert _with_client(FakeClient(content=None))(system="s", prompt="p").text == ""


@pytest.mark.parametrize("status", [200, 302, 307])
def test_builtin_client_sends_one_post_and_follows_no_redirect(monkeypatch, status):
    sent = []

    def http_open(handler, request):
        sent.append(request)
        headers = Message()
        if status != 200:
            headers["Location"] = "http://elsewhere.test/"
        payload = json.dumps(FakeClient().reply).encode()
        reply = urllib.response.addinfourl(io.BytesIO(payload), headers, request.full_url, status)
        reply.msg = "status text"
        return reply

    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", http_open)
    monkeypatch.setattr(urllib.request, "getproxies", dict)
    model = configured_model("openai-compatible", model="m", base_url=BASE, api_key=KEY)
    if status == 200:
        assert model(system="s", prompt="p").text == TEXT
    else:
        with pytest.raises(urllib.error.HTTPError) as caught:
            model(system="s", prompt="p")
        assert caught.value.code == status
        caught.value.close()
    [request] = sent
    assert request.full_url == f"{BASE}/chat/completions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    assert json.loads(request.data) == {
        "model": "m",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "p"}],
    }
