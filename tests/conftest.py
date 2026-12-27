"""serve() and @crystallize sample the canary at random by default, so a test in which a crystal
answers passes `canary_rng`.

No test reaches the network: an attempt raises. This covers the test process, not its children."""

import sys

import pytest

_OUTBOUND = frozenset(
    {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}
)


def _refuse_network(event, args):
    if event in _OUTBOUND:
        raise RuntimeError(f"network access: {event}")


sys.addaudithook(_refuse_network)


@pytest.fixture(autouse=True)
def _no_provider_settings(monkeypatch):
    """The developer's own shell settings must not choose the model a test runs."""
    for name in (
        "AI_CRYSTALLIZATION_PROVIDER",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
