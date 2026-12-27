"""Model-written candidates, for routes whose inputs do not repeat.

This runs only when a developer calls it; `serve` never does. It spends model quota, and it sends
recorded inputs and outputs of the route to the configured model and nowhere else.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .agent import ModelCallable, ModelReply, configured_model
from .build import _from_source, _stage, _store_candidate, _stored_identity, open_candidates
from .corpus import read_corpus
from .crystal import Crystal, CrystalRegistry
from .decorator import adoption_of
from .lifecycle import Stage, TransitionRefused
from .pure_source import METHODS, PURE_BUILTINS, SourceRefused
from .replay import replay_corpus
from .routes import Route
from .state import StateStore, StoredCandidate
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
    "no_corpus",
    "conflicting_corpus",
    "examples_too_large",
    "refused_source",
    "failed_corpus_check",
    "not_general",
]


@dataclass(frozen=True)
class GenerateResult:
    route_key: str
    outcome: Outcome
    reason: str  # may quote recorded data
    crystal: Crystal | None = None  # the registered copy; None when nothing was registered
    source_path: Path | None = None  # the stored reply; None when the model was not called


def _examples(recorded: Mapping[str, str]) -> dict[str, str]:
    """The recorded input -> output pairs to show to the model, in recorded order."""
    shown: dict[str, str] = {}
    room = _MAX_EXAMPLE_CHARS
    for number, (input_json, output_json) in enumerate(recorded.items(), start=1):
        size = len(input_json) + len(output_json)
        if number % _WITHHOLD_EVERY == 0 or size > room:
            continue
        shown[input_json] = output_json
        room -= size
        if len(shown) == _MAX_EXAMPLES:
            break
    return shown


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


def generate_candidate(
    route: Route | Callable[..., Any],
    *,
    state_path: Path | None = None,
    crystals: CrystalRegistry | None = None,
    model: ModelCallable | None = None,
) -> GenerateResult:
    """Ask the model once for a pure function that answers the route, and register it as the
    next version if it reproduces the whole recorded corpus.

    `route` is a Route, or a function decorated with `@crystallize`. For a Route, pass the same
    `state_path` and `crystals` as `serve()`. A decorated function brings its own, so
    pass neither. Anything else raises TypeError before the model is called. `model`
    defaults to the one `serve()` uses. The route needs no scouting; a retired one raises
    TransitionRefused.

    Outcomes; the first three come before the model is called:
    - no_corpus: the route has no validated recording
    - conflicting_corpus: an input was recorded with two outputs, which no function reproduces
    - examples_too_large: no recorded example fits into the prompt
    - refused_source: the reply is not one function of allowed constructs; it was not run
    - failed_corpus_check: an answer differs from the record, or raised, or none was given
    - not_general: it declines every recorded input that it was not shown
    - registered

    The reply is stored as `<state stem>-generated/<route>/<number>-<outcome>.py` next to
    `state_path`, where `<route>` is `path_component(route.key)`. The file is for review only:
    editing it changes nothing.

    The route's stage and the corpus are only read. `serve()` moves the route on (see
    `advancement.py`), and promotion still needs its own shadow evidence.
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
        if not (state_path is None and crystals is None):
            raise TypeError("a decorated function brings its own state_path and crystals")
        route, state_path, crystals = adoption.route, adoption.state_path, adoption.built

    store = StateStore(state_path)
    store.load()
    if _stage(store, route.key) is Stage.RETIRED:
        raise TransitionRefused(f"cannot generate for {route.key!r}: route is retired")

    rows = [
        row
        for row in read_corpus(route.key, state_path)
        if row.validated and row.route_key == route.key
    ]
    if not rows:
        return GenerateResult(route.key, "no_corpus", "no validated recording")
    recorded: dict[str, str] = {}
    for row in rows:
        if recorded.setdefault(row.input_json, row.output_json) != row.output_json:
            return GenerateResult(
                route.key,
                "conflicting_corpus",
                f"input {row.input_json} was recorded with two outputs",
            )
    shown = _examples(recorded)
    if not shown:
        return GenerateResult(
            route.key, "examples_too_large", f"no example fits into {_MAX_EXAMPLE_CHARS} characters"
        )
    prompt = _prompt(route, shown)
    open_candidates(route, store, crystals)

    reply = (model or configured_model())(system=_SYSTEM, prompt=prompt)
    source = _unfenced(reply.text if isinstance(reply, ModelReply) else reply)
    pending = _store_attempt(state_path, route.key, source)

    def finish(outcome: Outcome, reason: str, crystal: Crystal | None = None) -> GenerateResult:
        path = pending.rename(pending.with_name(pending.name.replace("pending", outcome)))
        return GenerateResult(route.key, outcome, reason, crystal, path)

    try:
        candidate = _from_source(route, source)
    except SourceRefused as exc:
        return finish("refused_source", str(exc))
    result = replay_corpus(route, candidate, rows)
    if not result.passed:
        return finish("failed_corpus_check", result.describe())
    unseen = replay_corpus(route, candidate, [r for r in rows if r.input_json not in shown])
    if unseen.declined and not unseen.answered:
        return finish(
            "not_general", f"it declines all {unseen.declined} recorded inputs it was not shown"
        )
    store.load()  # the model call took time: number the candidate after what is stored now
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
            ),
        ),
    )
    if adoption is not None:
        adoption.replace_registered()
    return finish(
        "registered",
        f"version {crystal.version}, offline check {result.counts}, "
        f"{unseen.answered} of the answered inputs not shown to the model",
        crystal,
    )
