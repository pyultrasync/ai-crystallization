"""One run of the whole loop over example inputs, with a limit on the model calls and a report.

Every step is the library's own: `serve` records and shadows, the scout judges the record,
`generate_candidate` asks the model for a candidate and checks it offline, and the evidence promotes
it. The demotion at the end is forced: the canary compares the crystal with an answer that is wrong
on purpose. No threshold is lowered, so a run can end without a promotion, and the report says so.
"""

from __future__ import annotations

import functools
import tempfile
import textwrap
import time
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import cycle, islice
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from .agent import ModelCallable, ModelCallFailed, ModelReply, ModelReplyInvalid, _with_retries
from .build import enter_shadow
from .canary import wait_for_comparisons
from .corpus import read_corpus
from .crystal import CrystalRegistry
from .dispatch import serve
from .generate import _SYSTEM, generate_candidate
from .lifecycle import DEFAULT_MIN_WINDOW, Stage, advance_persisted, shadow_window
from .report import route_status
from .routes import Route
from .scout import _MIN_ROWS_DEFAULT, score_route
from .state import STORE_FILE, StateStore, utc_text

__all__ = ["LoopResult", "run_loop"]

SAMPLE_INPUTS = Path(__file__).with_name("sample_inputs.json")
_STAGES = ("record", "scout", "candidate", "shadow", "promotion", "forced demotion")

_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Inputs(BaseModel):
    task: _Text
    inputs: list[_Text] = Field(min_length=1)


class _Example(BaseModel):
    text: str


class _Answer(BaseModel):
    answer: str


_WRONG_ON_PURPOSE = _Answer(answer="forced disagreement, not an answer of the model")


class _Stopped(Exception):
    """Ends the run early. The text is the reason the report gives."""


@dataclass(frozen=True)
class LoopResult:
    stopped: str | None  # why the run ended early; None when it completed
    calls: int  # model calls made, each retry included
    report: str  # the text written to the report file


def _read_inputs(path: Path) -> _Inputs:
    try:
        return _Inputs.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        problem = exc.errors()[0]
        where = ".".join(map(str, problem["loc"])) or "the file"
        raise ValueError(
            f"{path} is not a usable inputs file: {where}: {problem['msg']}. "
            'Expected {"task": "what to answer", "inputs": ["one text", "another text"]}'
        ) from exc


def _stages(
    route: Route, examples: list[_Example], model: ModelCallable, state_path: Path
) -> Iterator[tuple[str, str]]:
    """Drive the route through the loop. Gives each stage of `_STAGES` and its findings once it is
    finished, and raises _Stopped if the route does not qualify for the next one."""
    crystals = CrystalRegistry()
    ask = functools.partial(serve, route, state_path=state_path, crystals=crystals, error_limit=0)

    # At least one call more than there are examples: the scout needs a repeated input.
    rows = max(_MIN_ROWS_DEFAULT, len(examples) + 1)
    for example in islice(cycle(examples), rows):
        ask(example, model=model, auto_advance=False)
    yield "record", f"The model answered {rows} calls, which were recorded."

    score = score_route(read_corpus(route.key, state_path), route.key)
    found = f"{score.repetition} recorded calls, determinism {score.determinism}"
    yield "scout", f"Verdict: {score.verdict}. Score: {score.fitness} ({found})."
    if not score.accepted:
        raise _Stopped(f"the scout did not accept the record: {score.reason}")
    store = StateStore(state_path)
    advance_persisted(
        store, route.key, Stage.RECORDED, ts=utc_text(time.time()), evidence=f"scout: {found}"
    )

    generated = generate_candidate(
        route, state_path=state_path, crystals=crystals, model=model, error_limit=0, max_tries=1
    )
    text = f"Candidate: {generated.outcome}. Checks: {generated.reason}."
    if generated.source_path is not None:
        source = generated.source_path.read_text(encoding="utf-8")
        text += f"\n\nWritten by the model:\n\n{textwrap.indent(source, '    ')}"
    yield "candidate", text
    if generated.crystal is None:
        raise _Stopped(f"the candidate was not accepted: {generated.outcome}")
    advance_persisted(
        store, route.key, Stage.SCOUTED, ts=utc_text(time.time()), evidence="model-written"
    )
    enter_shadow(
        route,
        state_path=state_path,
        crystals=crystals,
        ts=utc_text(time.time()),
        error_limit=0,
    )

    # Inputs the candidate declines fill no window, so the number of calls is bounded here.
    for example in islice(cycle(examples), 2 * DEFAULT_MIN_WINDOW):
        ask(example, model=model)
        window = shadow_window(state_path, route.key)
        [status] = route_status(state_path=state_path, route_key=route.key)
        if status.stage is Stage.SERVING or not window.clean:
            break
    found = f"{window.matches} matches, {window.diffs} diffs, {window.misses} misses"
    yield "shadow", f"{found}. Promotion needs {DEFAULT_MIN_WINDOW} matches and no diff."
    if status.stage is not Stage.SERVING:
        raise _Stopped(f"the candidate did not qualify for promotion: {found}")
    move = status.history[-1]
    yield "promotion", f"{move.from_stage} -> {move.to_stage} at {move.ts} ({move.evidence})."

    # The last example was a match, so the crystal answers it and the canary compares.
    ask(example, live=lambda _: _WRONG_ON_PURPOSE, canary_rng=lambda: 0.0)
    wait_for_comparisons()
    [status] = route_status(state_path=state_path, route_key=route.key)
    move = status.history[-1]
    yield (
        "forced demotion",
        f"FORCED: {move.from_stage} -> {move.to_stage} at {move.ts} ({move.evidence}). The canary "
        "was given an answer that is wrong on purpose. The model did not disagree.",
    )


def run_loop(
    model: ModelCallable, report_path: Path, *, max_calls: int, inputs_path: Path | None = None
) -> LoopResult:
    """Take example inputs from the first recorded call to a forced demotion, with at most
    `max_calls` calls of `model`, and write what happened to `report_path`.

    `inputs_path` is a JSON file with a `task` and a list of `inputs`; without it the sample of this
    package is used. An unusable inputs file raises ValueError, and an existing report raises
    FileExistsError, both before any model call.

    One counter covers all calls: recording, writing the candidate, shadowing and every retry. A
    call that raises ModelCallFailed is tried again, so pass a model that does not retry by itself:
    `configured_model(max_attempts=1)`. The report is also written when the run stops early.

    The store is a temporary folder, deleted at the end. No other route state is read or changed.
    """
    given = _read_inputs(inputs_path or SAMPLE_INPUTS)
    route = Route("loop", _Example, _Answer, given.task)
    examples = [_Example(text=text) for text in given.inputs]
    calls = writing_calls = 0

    def counted(*, system: str, prompt: str) -> str | ModelReply:
        def attempt() -> str | ModelReply:
            nonlocal calls, writing_calls
            if calls >= max_calls:
                raise _Stopped(f"the limit of {max_calls} model calls was reached")
            calls += 1
            writing_calls += system == _SYSTEM
            return model(system=system, prompt=prompt)

        try:
            return _with_retries(attempt, lambda exc: isinstance(exc, ModelCallFailed))
        except _Stopped:
            raise
        except Exception as exc:  # only the type: the text may hold a credential
            raise _Stopped(f"a model call failed ({type(exc).__name__})") from exc

    done: dict[str, str] = {}
    stopped: str | None = "the run was interrupted"
    with (
        report_path.open("x", encoding="utf-8", errors="backslashreplace") as file,
        tempfile.TemporaryDirectory() as folder,
    ):
        try:
            for stage, text in _stages(route, examples, counted, Path(folder) / STORE_FILE):
                done[stage] = text
            stopped = None
        except _Stopped as exc:
            stopped = str(exc)
        except ModelReplyInvalid:
            stopped = "a model reply did not have the expected form, also when asked again"
        finally:  # the calls are paid for, whatever ended the run
            source = f"the sample of this package, {SAMPLE_INPUTS.name}"
            lines = [
                "# Loop evidence report",
                f"Outcome: {'completed' if stopped is None else f'stopped, {stopped}'}",
                f"Inputs: {inputs_path or source} ({len(examples)} inputs)",
                f"Task: {given.task}",
                f"Model calls: {calls} made, limit {max_calls}",
                f"Writing calls: {writing_calls}, other model calls: {calls - writing_calls}",
                f"Stages completed: {', '.join(done) or 'none'}",
                f"Stages not reached: {', '.join(s for s in _STAGES if s not in done) or 'none'}",
                *(f"## {stage.capitalize()}\n\n{text}" for stage, text in done.items()),
            ]
            result = LoopResult(stopped, calls, "\n\n".join(lines) + "\n")
            file.write(result.report)
    return result
