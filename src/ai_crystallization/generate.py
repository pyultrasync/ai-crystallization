"""Model-written candidates, for routes whose inputs do not repeat.

This runs only when a developer calls it; `serve` never does. It spends model quota, and it sends
recorded inputs and outputs of the route to the configured model and nowhere else.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .agent import ModelCallable, ModelReply, configured_model
from .build import (
    _from_source,
    _restored,
    _stage,
    _store_candidate,
    _stored_identity,
    open_candidates,
    waits_beside,
)
from .corpus import CorpusRow, read_corpus
from .crystal import Crystal, CrystalRegistry
from .decorator import adoption_of
from .dispatch import check_error_limit
from .lifecycle import (
    _NON_BLOCKING_OUTCOMES,
    Stage,
    TransitionRefused,
    has_failed_for_good,
    rule_answers,
)
from .pure_source import METHODS, PURE_BUILTINS, SourceRefused
from .replay import replay_corpus
from .routes import Route
from .shadow import read_ledger
from .state import DEFAULT_ERROR_LIMIT, MAX_TRIES, StateStore, StoredCandidate
from .storage_names import path_component

__all__ = ["GenerateResult", "generate_candidate"]

_MAX_EXAMPLES = 30
_MAX_EXAMPLE_CHARS = 30_000
_WITHHOLD_EVERY = 4  # every 4th recorded input is kept from the model, to test its rule on

_SYSTEM = (
    "You write one pure Python function that replaces a model call. "
    "Reply with the Python source only: no prose, no code fences."
)

Outcome = Literal[
    "registered",
    "function_kept",
    "no_corpus",
    "not_recorded",
    "conflicting_corpus",
    "examples_too_large",
    "tries_spent",
    "refused_source",
    "failed_corpus_check",
    "same_function",
    "not_general",
]


@dataclass(frozen=True)
class GenerateResult:
    route_key: str
    outcome: Outcome
    reason: str  # may quote recorded data
    crystal: Crystal | None = None  # the registered copy; None when nothing was registered
    source_path: Path | None = None  # the stored reply; None when the model was not called


def _examples(
    recorded: Mapping[str, str], first: Sequence[str], wrong: Collection[str] = ()
) -> dict[str, str]:
    """The recorded input -> output pairs to show to the model: those in `wrong`, then `first`, then
    others in recorded order. All of `first` is shown, or nothing when it alone is over the bound.
    Every fourth input outside `first` is withheld, the same ones whatever is in `wrong`."""
    shown = {input_json: recorded[input_json] for input_json in first}
    room = _MAX_EXAMPLE_CHARS - sum(len(given) + len(answer) for given, answer in shown.items())
    if room < 0 or len(shown) > _MAX_EXAMPLES:
        return {}
    others = [given for given in recorded if given not in shown]
    del others[_WITHHOLD_EVERY - 1 :: _WITHHOLD_EVERY]
    for given in sorted(others, key=lambda given: given not in wrong):
        if len(shown) == _MAX_EXAMPLES:
            break
        size = len(given) + len(recorded[given])
        if size > room:
            continue
        shown[given] = recorded[given]
        room -= size
    return dict(sorted(shown.items(), key=lambda pair: pair[0] not in wrong))


def _prompt(route: Route, shown: Mapping[str, str]) -> str:
    examples = "\n".join(f"Input: {given}\nOutput: {answer}" for given, answer in shown.items())
    return f"""\
Route: {route.key}
Task: {route.instructions}
Input JSON schema: {json.dumps(route.input_schema.model_json_schema())}
Output JSON schema: {json.dumps(route.output_schema.model_json_schema())}

Write exactly one top-level function: def answer(data)
- `data` is the parsed input JSON. Return the output as plain JSON values (dict, list, str, int,
  float, bool), with the types and field names of the examples.
- Write the general rule behind the examples, not a table of them. It is tested on recorded
  inputs that are not shown here.
- Return None for an input the rule does not cover. Never guess.
- The same input must always give the same output. Do not depend on the order of a set.
- Not allowed: import, try, raise, with, class, global, nonlocal, yield, match, async, del,
  decorators or default values on `answer`, names that start with an underscore, str.format.
- The only builtins: {" ".join(sorted(PURE_BUILTINS))}
- The only attributes, all of them methods: {" ".join(sorted(METHODS))}

Recorded examples:
{examples}
"""


def _unfenced(reply: str) -> str:
    lines = reply.strip().split("\n")
    if len(lines) > 1 and lines[0].startswith("```") and lines[-1] == "```":
        lines = lines[1:-1]
    return "\n".join(lines).rstrip() + "\n"


def _store_attempt(state_path: Path, route_key: str, source: str) -> Path:
    """Write `source` to the route's next numbered file, for review. It is never read back."""
    folder = state_path.with_name(f"{state_path.stem}-generated") / path_component(route_key)
    folder.mkdir(parents=True, exist_ok=True)
    numbers = [path.name.partition("-")[0] for path in folder.glob("*-*.py")]
    number = max((int(text) for text in numbers if text.isdecimal()), default=0) + 1
    path = folder / f"{number:04d}-pending.py"
    # A reply that is not valid Unicode is refused later; it must still be stored.
    with path.open("x", encoding="utf-8", errors="backslashreplace") as f:
        f.write(source)
    return path


def _is_on(store: StateStore, route_key: str, function: str, error_limit: float) -> bool:
    state = store.get_route(route_key)
    return (
        state is not None
        and function in (state.promoted_candidate, state.accepted_function)
        and rule_answers(store, route_key, function, error_limit)
    )


def _differed(state_path: Path, route_key: str, function: str) -> list[CorpusRow]:
    """The live answers `function` did not give, newest first, from the shadow ledger: while a
    function shadows alone, the corpus does not get them."""
    return [
        CorpusRow(
            ts="",
            route_key=route_key,
            input_json=row.input_json,
            output_json=row.live_output_json,
            validated=True,
        )
        for row in reversed(read_ledger(state_path, route_key=route_key))
        if row.candidate == function
        and row.outcome not in _NON_BLOCKING_OUTCOMES
        and row.input_json is not None
        and row.live_output_json is not None
    ]


def generate_candidate(
    route: Route | Callable[..., Any],
    *,
    state_path: Path | None = None,
    crystals: CrystalRegistry | None = None,
    model: ModelCallable | None = None,
    error_limit: float | None = None,
    show_first: Sequence[str] = (),
    max_tries: int = MAX_TRIES,
) -> GenerateResult:
    """Ask the model for a pure function that answers the route, and register it as the next version
    if it reproduces the whole recorded corpus. One call makes up to 5 writing calls by default,
    each of which spends model quota; `max_tries=1` makes one.

    `route` is a Route, or a function decorated with `@crystallize`. For a Route, pass the same
    `state_path` and `crystals` as `serve()`. A decorated function brings its own, so
    pass neither. Anything else raises TypeError before the model is called. `model`
    defaults to the one `serve()` uses. The route needs no scouting; a retired one raises
    TransitionRefused.

    `error_limit` is as in `serve()`: pass the same one for a Route, 0.05 when not given. A
    decorated function brings its own. Above 0, inputs recorded with two outputs are neither shown
    to the model nor checked, and `replay_corpus` lets that share of the inputs not shown differ.

    `show_first` names recorded inputs, each as its `input_json` in `read_corpus`, that the model
    is shown ahead of all others. They count toward the at most 30 examples, and none of them is
    held back to test the function on; of the other inputs every fourth still is.

    `max_tries` is the most writing calls, the first included: 1 to 5, else ValueError before the
    model is called. Only after failed_corpus_check is the model asked again. It is then shown the
    inputs the last reply got wrong ahead of `show_first` and the others, as many as fit. The inputs
    held back stay the same and are never shown, also when the reply got them wrong. The result is
    that of the last reply.

    A route has 5 tries in all, over every call of this function and every restart, until a function
    the model wrote comes on; then it has 5 again. Each time the model is asked is one try, counted
    before the model is called, so a failed call uses one up too. A call that starts with fewer
    tries left than `max_tries` stops when they run out.

    A function the model wrote earlier is written again only when it never came on and can no longer
    do so (see `has_failed_for_good`). The inputs it got wrong are then shown ahead of `show_first`,
    the newest that fit, each with your function's answer, and the new function must reproduce them.
    It starts without comparisons. While the earlier one can still come on, or once it was switched
    off, the model is not called. While it is on, a new one may be written.

    Outcomes; the first six come before the model is called:
    - function_kept: the function the model wrote last can still come on, or was switched off
    - no_corpus: the route has no validated recording
    - not_recorded: an input in `show_first` has no validated recording
    - conflicting_corpus: an input was recorded with two outputs, which no function reproduces;
      above limit 0, every input was, or one in `show_first`
    - examples_too_large: no recorded example, or not all of `show_first`, fits into the prompt
    - tries_spent: the route has no try left; your function or model keeps answering
    - refused_source: the reply is not one function of allowed constructs; it was not run
    - failed_corpus_check: an answer differs from the record, or raised, or none was given
    - same_function: the model wrote a function that the route already had
    - not_general: it declines every recorded input that it was not shown
    - registered

    Every reply is stored as `<state stem>-generated/<route>/<number>-<outcome>.py` next to
    `state_path`, where `<route>` is `path_component(route.key)`. The file is for review only:
    editing it changes nothing.

    The route's stage and the corpus are only read. `serve()` moves the route on (see
    `advancement.py`), and promotion still needs its own shadow evidence. On a route that does not
    redact, the function does not replace a table of recorded answers, nor keep one from being
    built: it waits beside it until its own evidence promotes it.
    A running app that uses another registry loads the candidate after a restart.
    """
    adoption = None
    if isinstance(route, Route):
        if state_path is None or crystals is None:
            raise TypeError("a Route needs state_path and crystals")
    else:
        adoption = adoption_of(route)
        if adoption is None:
            raise TypeError(f"{route!r} is not a Route or a function decorated with @crystallize")
        if not (state_path is None and crystals is None and error_limit is None):
            raise TypeError("a decorated function brings its own state_path and crystals")
        route, state_path, crystals = adoption.route, adoption.state_path, adoption.built
        error_limit = adoption.error_limit
    error_limit = check_error_limit(DEFAULT_ERROR_LIMIT if error_limit is None else error_limit)
    if not 1 <= max_tries <= MAX_TRIES:
        raise ValueError(f"max_tries must be from 1 to {MAX_TRIES}, not {max_tries!r}")

    store = StateStore(state_path)
    store.load()
    if _stage(store, route.key) is Stage.RETIRED:
        raise TransitionRefused(f"cannot generate for {route.key!r}: route is retired")

    written = [row for row in store.read_candidates(route.key) if row.source is not None]
    differed: list[CorpusRow] = []
    if (
        written
        and _restored(route, written[-1]) is not None
        and not _is_on(store, route.key, written[-1].identity, error_limit)
    ):
        if not has_failed_for_good(store, route.key, written[-1].identity, error_limit):
            return GenerateResult(
                route.key,
                "function_kept",
                f"version {written[-1].version}, written by the model, can still come on or was on "
                "before",
            )
        differed = _differed(state_path, route.key, written[-1].identity)

    rows = [
        row
        for row in read_corpus(route.key, state_path)
        if row.validated and row.route_key == route.key
    ]
    rows += differed
    if not rows:
        return GenerateResult(route.key, "no_corpus", "no validated recording")
    recorded: dict[str, str] = {}
    conflicting: dict[str, None] = {}  # in recorded order
    for row in rows:
        if recorded.setdefault(row.input_json, row.output_json) != row.output_json:
            conflicting[row.input_json] = None
    for given in show_first:
        if given not in recorded:
            return GenerateResult(
                route.key, "not_recorded", f"input {given} has no validated recording"
            )
    refused = [given for given in show_first if given in conflicting]
    if not error_limit or len(conflicting) == len(recorded):
        refused += conflicting
    if refused:
        return GenerateResult(
            route.key, "conflicting_corpus", f"input {refused[0]} was recorded with two outputs"
        )
    for given in conflicting:
        del recorded[given]
    first = list(show_first)
    for given in dict.fromkeys(row.input_json for row in differed):
        if given in recorded and given not in first and _examples(recorded, [given, *first]):
            first.insert(0, given)
    shown = _examples(recorded, first)
    if not shown:
        reason = f"no example fits into {_MAX_EXAMPLE_CHARS} characters"
        if show_first:
            reason = (
                f"the inputs in show_first do not fit into {_MAX_EXAMPLES} examples "
                f"and {_MAX_EXAMPLE_CHARS} characters"
            )
        return GenerateResult(route.key, "examples_too_large", reason)
    open_candidates(route, store, crystals)
    ask = model or configured_model()

    def finish(outcome: Outcome, reason: str, crystal: Crystal | None = None) -> GenerateResult:
        path = pending.rename(pending.with_name(pending.name.replace("pending", outcome)))
        return GenerateResult(route.key, outcome, reason, crystal, path)

    last = GenerateResult(
        route.key,
        "tries_spent",
        f"all {MAX_TRIES} writing tries of the route are spent; it gets new ones once a function "
        "the model wrote comes on",
    )
    for _ in range(max_tries):
        if not store.take_try(route.key):
            return last
        reply = ask(system=_SYSTEM, prompt=_prompt(route, shown))
        source = _unfenced(reply.text if isinstance(reply, ModelReply) else reply)
        pending = _store_attempt(state_path, route.key, source)
        try:
            candidate = _from_source(route, source, shown=tuple(shown))
        except SourceRefused as exc:
            return finish("refused_source", str(exc))
        result = replay_corpus(route, candidate, rows, error_limit)
        if result.passed:
            break
        last = finish("failed_corpus_check", result.describe())
        shown = _examples(recorded, first, {found.input_json for found in result.mismatches})
    else:
        return last
    if _stored_identity(candidate) in {row.identity for row in written}:
        return finish("same_function", "the model wrote a function the route already had")
    withheld = [row for row in rows if row.input_json not in shown]
    unseen = replay_corpus(route, candidate, withheld, error_limit)
    if unseen.declined and not unseen.answered:
        return finish(
            "not_general", f"it declines all {unseen.declined} recorded inputs it was not shown"
        )
    store.load()  # the model calls took time: number the candidate after what is stored now
    stage = _stage(store, route.key)
    open_candidates(route, store, crystals)
    crystal = crystals.register(
        candidate,
        store=lambda built: _store_candidate(
            store,
            stage,
            StoredCandidate(
                route_key=route.key,
                version=built.version,
                identity=_stored_identity(built),
                table=(),
                source=source,
                shown=tuple(shown),
            ),
        ),
        waiting=waits_beside(route, stage, crystals.get(route.key)),
    )
    if adoption is not None:
        adoption.replace_registered()
    return finish(
        "registered",
        f"version {crystal.version}, offline check {result.counts}, "
        f"{unseen.answered} of the answered inputs not shown to the model",
        crystal,
    )
