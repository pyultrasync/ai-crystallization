"""serve() and @crystallize sample the canary at random by default, so a test in which a crystal
answers passes `canary_rng`.

No test reaches the network: an attempt raises. This covers the test process, not its children."""

import sys

import pytest

from ai_crystallization import build
from ai_crystallization.corpus import read_corpus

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


def check_first_table(route, store, table):
    """Fail unless every input of a route's first table has three identical recorded answers.

    `_three_identical_answers` runs this in every test, when the table is built, except in the
    tests listed here by file and name.

    The test counts the rows a call reads, and this check reads the whole record.
    test_bounded_reads.py::test_first_lookup_covers_the_recent_inputs_and_learns_older_ones

    The subject is the default window of 20.
    test_advancement.py::test_repeated_calls_alone_take_a_route_to_serving
    test_e2e_crystallize_flow.py::test_route_travels_the_whole_loop_on_evidence_alone
    test_route_settings.py::test_default_minimums_are_twenty

    The route never serves.
    test_async_decorator.py::test_recording_is_equal_up_to_the_automatic_move_to_shadowing
    test_cli.py::test_build_stores_a_candidate_and_moves_a_scouted_route
    test_corpus.py::test_corpus_and_route_state_times_are_utc_in_that_format
    test_state_processes.py::test_interrupted_build_leaves_neither_the_candidate_nor_the_move
    test_storage_faults.py::test_explicit_build_that_cannot_be_stored_still_raises
    test_storage_names.py::test_hostile_name_is_served_built_and_generated_inside_the_store

    The check does not reach child processes. Those of test_trial_replay.py replay a fixed tape,
    which cannot take more recordings.
    """
    if store.newest_version(route.key):
        return
    said = {given: [] for given, _ in table}
    for row in read_corpus(route.key, store.path):
        if row.validated and row.input_json in said:
            said[row.input_json].append(row.output_json)
    for given, answers in said.items():
        if len(answers) < 3 or len(set(answers)) > 1:
            # Not an Exception, so advance_route does not swallow it.
            pytest.fail(f"first table of {route.key!r}: {given} was recorded with {answers}")


@pytest.fixture(autouse=True)
def _three_identical_answers(request, monkeypatch):
    if f"{request.path.name}::{request.node.originalname}" in check_first_table.__doc__.split():
        return
    register = build._register_lookup

    def checked(route, store, stage, crystals, table, *rest):
        check_first_table(route, store, table)
        return register(route, store, stage, crystals, table, *rest)

    monkeypatch.setattr(build, "_register_lookup", checked)
