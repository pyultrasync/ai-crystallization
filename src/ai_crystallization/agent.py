"""LLM serving for routes — the live path every route starts on.

The model is injectable: production uses the Anthropic API (default model
claude-sonnet-5, override via ANTHROPIC_MODEL) or, when chosen, an
OpenAI-compatible endpoint (see `configured_model`); tests inject a fake callable
and never touch the network. Output is validated against the route's output
schema; a reply that fails validation after one retry-with-error-feedback is a
typed failure, never a silently-accepted blob.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from pydantic import BaseModel, ValidationError

from .calls import TokenUsage
from .routes import Route

DEFAULT_MODEL = "claude-sonnet-5"
_PROVIDERS = ("anthropic", "openai-compatible")
DEFAULT_TIMEOUT_S = 300.0  # how long one attempt waits for the provider to send data
DEFAULT_MAX_ATTEMPTS = 3
_BACKOFF_S = 1.0  # before the second attempt; doubles for each one after it
_sleep = time.sleep


class ModelReplyInvalid(Exception):
    """The model's reply failed schema validation after the bounded retry."""


class ModelCallFailed(Exception):
    """Every attempt of one model call hit a transient provider error. `attempts` is how many
    were made; `__cause__` is the last provider error."""

    def __init__(self, attempts: int) -> None:
        super().__init__(attempts)
        self.attempts = attempts

    def __str__(self) -> str:
        return f"the model provider did not answer after {self.attempts} attempts"


@dataclass(frozen=True)
class ModelReply:
    """Reply text plus the usage the provider reported. Plain text is equally valid."""

    text: str
    usage: TokenUsage | None = None


class ModelCallable(Protocol):
    def __call__(self, *, system: str, prompt: str) -> str | ModelReply: ...


def _reported_usage(usage: Any) -> TokenUsage | None:
    """The provider's own counts, or None when they are absent or unreadable."""
    try:
        return TokenUsage.model_validate(usage, from_attributes=True)
    except ValidationError:  # a lost measurement must not cost the caller the answer
        return None


def _with_retries[T](
    request: Callable[[], T],
    transient: Callable[[Exception], bool],
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> T:
    """Make one provider request, repeating it only after an error that `transient` accepts.
    Any other error reaches the caller unchanged."""
    for attempt in range(1, max_attempts + 1):
        try:
            return request()
        except Exception as exc:
            if not transient(exc):
                raise
            if attempt == max_attempts:
                raise ModelCallFailed(attempt) from exc
        _sleep(_BACKOFF_S * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


def _transient_status(status: int) -> bool:
    """Request timeout, rate limit, or a server error (529, overloaded, included)."""
    return status in (408, 429) or status >= 500


def _anthropic_model(model_name: str, max_attempts: int) -> ModelCallable:
    """Real serving path (requires the `anthropic` extra and ANTHROPIC_API_KEY). Imported
    lazily so that a caller who supplies a model never needs the SDK."""
    try:
        import anthropic
    except ModuleNotFoundError as exc:
        if exc.name != "anthropic":  # the SDK is installed but one of its own imports is missing
            raise
        raise ModuleNotFoundError(
            "The built-in Anthropic model needs the 'anthropic' extra: install "
            "ai-crystallization[anthropic], or supply your own model.",
            name="anthropic",
        ) from exc

    # The SDK's own retries are off: they would multiply the attempts made here.
    client = anthropic.Anthropic(timeout=DEFAULT_TIMEOUT_S, max_retries=0)

    def transient(exc: Exception) -> bool:
        if isinstance(exc, anthropic.APIStatusError):
            return _transient_status(exc.status_code)
        return isinstance(exc, anthropic.APIConnectionError)  # a timeout is one of these

    def call(*, system: str, prompt: str) -> ModelReply:
        reply = _with_retries(
            lambda: client.messages.create(
                model=model_name,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            ),
            transient,
            max_attempts,
        )
        text = "".join(block.text for block in reply.content if block.type == "text")
        return ModelReply(text, _reported_usage(getattr(reply, "usage", None)))

    return call


class ChatClient(Protocol):
    """Posts `body` as JSON to `url` and returns the parsed JSON reply. It sets its own timeout.
    Its errors are retried only if they are ones the built-in client raises, such as
    TimeoutError, ConnectionError, or urllib.error.HTTPError with a transient status."""

    def __call__(self, url: str, *, headers: dict[str, str], body: dict[str, Any]) -> Any: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an HTTPError: following it would send the API key to another address."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _post_json(url: str, *, headers: dict[str, str], body: dict[str, Any]) -> Any:
    request = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirect)
    with opener.open(request, timeout=DEFAULT_TIMEOUT_S) as reply:
        return json.load(reply)


def _transient_http_error(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return _transient_status(exc.code)
    return isinstance(
        exc, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead)
    )


def _openai_compatible_model(
    model_name: str | None,
    base_url: str | None,
    api_key: str | None,
    client: ChatClient | None,
    max_attempts: int,
) -> ModelCallable:
    """A chat completions endpoint. Settings not given come from OPENAI_MODEL, OPENAI_BASE_URL
    and OPENAI_API_KEY; that key is used only with the endpoint from the environment."""
    if model_name is None:
        model_name = os.environ.get("OPENAI_MODEL")
    if base_url is None:
        base_url = os.environ.get("OPENAI_BASE_URL")
        if api_key is None:
            api_key = os.environ.get("OPENAI_API_KEY")
    if not model_name:
        raise ValueError("the openai-compatible provider needs a model: model= or OPENAI_MODEL")
    if not base_url:
        raise ValueError(
            "the openai-compatible provider needs an endpoint: base_url= or OPENAI_BASE_URL"
        )
    # The two messages below leave the value out: it may hold a credential.
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("base_url (OPENAI_BASE_URL) must start with http:// or https://")
    headers = {"Content-Type": "application/json", "User-Agent": "ai-crystallization"}
    if api_key:
        if not (api_key.isascii() and api_key.isprintable()):
            raise ValueError("api_key (OPENAI_API_KEY) has a character not allowed in a header")
        headers["Authorization"] = f"Bearer {api_key}"
    url = f"{base_url.rstrip('/')}/chat/completions"
    post = client if client is not None else _post_json

    def call(*, system: str, prompt: str) -> ModelReply:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        body = {"model": model_name, "messages": messages}
        reply = _with_retries(
            lambda: post(url, headers=headers, body=body), _transient_http_error, max_attempts
        )
        try:
            text = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelReplyInvalid("the endpoint's reply has no message") from exc
        if text is not None and not isinstance(text, str):
            raise ModelReplyInvalid("the endpoint's message content is not text")
        usage = reply.get("usage")
        if isinstance(usage, dict):
            usage = {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
            }
        return ModelReply(text or "", _reported_usage(usage))

    return call


def configured_model(
    provider: str | None = None,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    client: ChatClient | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> ModelCallable:
    """The built-in model of `provider`: "anthropic" or "openai-compatible".

    Without arguments this is the model used when none is injected. To choose in code, pass the
    result as `model` to `serve`, `serve_route`, `serve_with_shadow` or `generate_candidate`.
    An argument wins over the environment: AI_CRYSTALLIZATION_PROVIDER, else "anthropic".

    - anthropic: `model`, else ANTHROPIC_MODEL, else DEFAULT_MODEL. Takes no other setting.
    - openai-compatible: `model` and `base_url` (such as `http://localhost:11434/v1`) are
      required, here or as OPENAI_MODEL and OPENAI_BASE_URL. `api_key` is optional;
      OPENAI_API_KEY is used only when the endpoint also comes from the environment.
      `client` replaces the HTTP client.

    An unknown provider, or a missing or unusable setting, raises ValueError before any call.

    A request that times out, cannot connect or is answered with status 408, 429 or 5xx is made
    again after a short wait, up to `max_attempts` (at least 1) in all; then ModelCallFailed is
    raised. Any other provider error is raised at once, unchanged.
    """
    if provider is None:
        provider = os.environ.get("AI_CRYSTALLIZATION_PROVIDER", "anthropic")
    if provider not in _PROVIDERS:
        accepted = ", ".join(map(repr, _PROVIDERS))
        raise ValueError(f"unknown model provider {provider!r}; accepted: {accepted}")
    if provider == "openai-compatible":
        return _openai_compatible_model(model, base_url, api_key, client, max_attempts)
    if base_url is not None or api_key is not None or client is not None:
        raise ValueError("base_url, api_key and client need the openai-compatible provider")
    return _anthropic_model(
        model if model is not None else os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL),
        max_attempts,
    )


def _prompt_for(route: Route, payload: BaseModel) -> tuple[str, str]:
    system = (
        "You implement one typed route of an application workflow. "
        "Reply with a single JSON object matching the output schema exactly — "
        "no prose, no code fences."
    )
    prompt = (
        f"Route: {route.key}\n"
        f"Task: {route.instructions}\n"
        f"Output JSON schema: {json.dumps(route.output_schema.model_json_schema())}\n"
        f"Input: {payload.model_dump_json()}"
    )
    return system, prompt


def serve_route(
    route: Route,
    payload: BaseModel,
    *,
    model: ModelCallable | None = None,
    on_usage: Callable[[TokenUsage], None] | None = None,
) -> BaseModel:
    """Serve one route call via the model, validating output against the
    route's schema with one bounded retry-with-error-feedback. `on_usage` is called
    once for each model call that reported token usage, the retry included."""
    call: ModelCallable = model if model is not None else configured_model()
    system, prompt = _prompt_for(route, payload)

    def ask(text: str) -> str:
        reply = call(system=system, prompt=text)
        if not isinstance(reply, ModelReply):
            return reply
        if reply.usage is not None and on_usage is not None:
            on_usage(reply.usage)
        return reply.text

    raw = ask(prompt)
    for attempt in (1, 2):
        try:
            return route.output_schema.model_validate_json(raw)
        except ValidationError as exc:
            if attempt == 2:
                raise ModelReplyInvalid(str(exc)[:500]) from exc
            raw = ask(
                f"{prompt}\n\nYour previous reply failed validation:\n"
                f"{str(exc)[:800]}\nReply again with ONLY the corrected JSON."
            )
    raise AssertionError("unreachable")


def fake_model(replies: list[str]) -> Callable[..., str]:
    """Test helper: a ModelCallable returning canned replies in order."""
    queue = list(replies)

    def call(*, system: str, prompt: str) -> str:
        return queue.pop(0)

    return call
