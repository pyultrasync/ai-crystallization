"""The installed command `ai-crystallization`: read a store, move one route by hand, or run the
whole loop once over example inputs. Only `loop` calls a model, and only with `--spend`.

`python -m ai_crystallization` is another command: it asks a model for a candidate.
"""

from __future__ import annotations

import argparse
import os
import pkgutil
import sqlite3
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from .agent import configured_model
from .announcements import StageCause
from .build import build_candidate
from .corpus import read_corpus
from .crystal import CrystalRegistry
from .decorator import adoption_of
from .lifecycle import (
    _FORWARD,
    DEFAULT_MIN_WINDOW,
    Stage,
    TransitionRefused,
    advance_persisted,
    demote_persisted,
    shadow_window,
)
from .loop import run_loop
from .report import (
    UNKNOWN,
    RouteStatus,
    UnknownStage,
    crystallization_report,
    render_report,
    render_table,
    route_status,
    stage_text,
)
from .routes import _REDACTED, Route
from .scout import score_route
from .state import DEFAULT_ERROR_LIMIT, STORE_FILE, StateStore, utc_text

_COMMANDS = {
    "status": "the stage of each route and every stage change that led to it",
    "scout": "whether the recorded calls of each route are regular enough to build a candidate",
    "report": "who answered each route's calls",
}
_ACTIONS = {
    "build": "build a candidate from the inputs recorded with three identical answers and no "
    "other; a scouted route moves to built",
    "promote": "move a route from shadowing to serving, if its candidate has a clean shadow window "
    "of at least 1 match for a table built from the record on a route that does not redact, and of "
    f"at least {DEFAULT_MIN_WINDOW} matches for any other candidate or a route that redacts. "
    "A function a model wrote must meet the default error limit instead, unless its route is "
    "served at limit 0",
    "demote": "move a route from serving back to shadowing, where it stays until you "
    "promote it by hand",
    "retire": "move a route from serving to retired, which is final",
}
_LOOP = "run the whole loop over example inputs with a real model, which spends your money"
_LOOP_CALLS = 60  # the sample takes 41 when every reply is usable


def _status(routes: Sequence[RouteStatus]) -> str:
    lines = []
    for route in routes:
        held = " (held by hand)" if route.held else ""
        shares = ", ".join(
            f"{name} no comparisons yet" if share is None else f"{name} {share:.1%}"
            for name, share in route.differences
        )
        differences = f", differences: {shares}" if shares else ""
        calls = ""
        if route.writing_calls or route.earlier_writing_unknown:
            others = UNKNOWN if route.model_calls is None else f"{route.model_calls:,d}"
            calls = f", model calls: {others}, writing calls: {route.writing_calls:,d}"
            calls += " (earlier ones unknown)" if route.earlier_writing_unknown else ""
        failed = ", the newest written rule can no longer come on" if route.rule_failed else ""
        failed += "; generate_candidate() can write a new one" if route.rewrite_possible else ""
        stage = stage_text(route.stage)
        lines.append(f"{route.route_key}: {stage}{held}{differences}{calls}{failed}")
        for change in route.history:
            move = f"  {change.ts}  {change.from_stage} -> {change.to_stage}  {change.evidence}"
            lines.append(move.rstrip())
    return "\n".join(lines)


def _scout(state_path: Path, routes: Sequence[RouteStatus]) -> str:
    table = [("route", "verdict", "reason", "recorded calls", "determinism")]
    for route in routes:
        key = route.route_key
        rows = list(read_corpus(key, state_path))
        # Judged as `advance_route` does; the determinism is that of the whole record.
        score = score_route(rows, key, one_answer=not key.endswith(_REDACTED))
        whole = score_route(rows, key)
        # With too few rows the scout's 0.0 is a default, not a measurement.
        measured = whole.determinism is not None and whole.reason != "corpus_thin"
        table.append(
            (
                key,
                score.verdict,
                score.reason or "-",
                str(score.repetition),
                f"{whole.determinism:.1%}" if measured else UNKNOWN,
            )
        )
    unknown = [
        f"{route.route_key}: {stage_text(route.stage)}"
        for route in routes
        if isinstance(route.stage, UnknownStage)
    ]
    return "\n".join([render_table(table), *unknown])


def _report(state_path: Path, routes: Sequence[RouteStatus]) -> str:
    keys = {route.route_key for route in routes}
    report = crystallization_report(state_path=state_path, route_keys=keys)
    return render_report([row for row in report if row.route_key in keys])


def _load_route(name: str) -> Route:
    """The Route `module:NAME` names, or that of a function decorated with `@crystallize`."""
    sys.path.insert(0, "")  # as `python -m` does: the application is often in the current folder
    try:
        target = pkgutil.resolve_name(name)
    except (ImportError, AttributeError, ValueError) as exc:
        raise LookupError(f"cannot resolve {name}: {type(exc).__name__}: {exc}") from exc
    adoption = adoption_of(target)
    route = target if adoption is None else adoption.route
    if not isinstance(route, Route):
        raise LookupError(f"{name} is not a Route or a function decorated with @crystallize")
    return route


def _build(state_path: Path, name: str) -> str:
    route = _load_route(name)
    [status] = route_status(state_path=state_path, route_key=route.key)
    built = build_candidate(
        route,
        state_path=state_path,
        crystals=CrystalRegistry(),
        move_ts=utc_text(time.time()) if Stage(status.stage.value) is Stage.SCOUTED else None,
    )
    if built.crystal is None:
        raise TransitionRefused(
            f"cannot build {route.key!r}: no input was recorded three times with one usable output"
        )
    return (
        f"{route.key}: built candidate version {built.crystal.version}, "
        f"which answers {built.answered_inputs} recorded inputs"
    )


def _move(command: str, state_path: Path, key: str) -> str:
    [status] = route_status(state_path=state_path, route_key=key)
    stage, ts = Stage(status.stage.value), utc_text(time.time())
    store = StateStore(state_path, only=key)
    evidence = f"{command} command"
    if command == "demote":
        moved = demote_persisted(
            store, key, stage, ts=ts, evidence=evidence, cause=StageCause.MANUAL
        )
    else:
        # `advance_persisted` makes the one forward move of `stage`: it must be the one named.
        target = Stage.SERVING if command == "promote" else Stage.RETIRED
        if _FORWARD.get(stage, target) is not target:
            raise TransitionRefused(f"cannot {command} {key!r}: route is {stage.value}")
        window, error_limit = None, DEFAULT_ERROR_LIMIT
        if command == "promote":
            window = shadow_window(state_path, key)
            if store.rule_attempt(key, window.candidate or "") is None:
                error_limit = 0  # never served above limit 0, so there is no look to pass
            evidence += (
                f", shadow window: {window.matches} matches, {window.diffs} diffs, "
                f"{window.misses} misses"
            )
        moved = advance_persisted(
            store,
            key,
            stage,
            ts=ts,
            evidence=evidence,
            window=window,
            cause=StageCause.MANUAL,
            error_limit=error_limit,
        )
    return f"{key}: {stage.value} -> {moved.value}"


def _call_limit(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 1, not {text!r}")
    return int(text)


def _loop(args: argparse.Namespace) -> int:
    cost = f"this run spends your money: it makes at most {args.max_calls} model calls"
    if not args.spend:
        print(
            f"ai-crystallization: {cost}. Nothing was called. Add --spend to start it.",
            file=sys.stderr,
        )
        return 1
    if os.environ.get("AI_CRYSTALLIZATION_PROVIDER", "anthropic") == "anthropic" and not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    ):
        raise ValueError("no credential for the model: set ANTHROPIC_API_KEY")
    model = configured_model(max_attempts=1)  # `run_loop` retries, and counts each attempt
    print(cost, flush=True)
    result = run_loop(model, args.report, max_calls=args.max_calls, inputs_path=args.inputs)
    outcome = "completed" if result.stopped is None else f"stopped, {result.stopped}"
    print(f"{outcome}; {result.calls} model calls; report: {args.report}")
    return 0 if result.stopped is None else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-crystallization",
        description="Read what a store holds, move one route by hand, or run the whole loop once. "
        "Only `loop` calls a model, and only with --spend. On a route that does not redact, a "
        "function a model wrote and the table of recorded answers serve side by side: the table "
        "answers first.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (_COMMANDS | _ACTIONS).items():
        about = f"Print {text}." if name in _COMMANDS else f"{text[0].upper()}{text[1:]}."
        command = commands.add_parser(name, help=text, description=about)
        if name in _COMMANDS:
            command.add_argument("route", nargs="?", help="only this route (default: every route)")
        elif name == "build":
            command.add_argument(
                "route",
                metavar="module:NAME",
                help="a Route object or a function decorated with @crystallize. The module is "
                "imported, which runs its import-time code",
            )
        else:
            command.add_argument("route", help="the name of the route")
        command.add_argument(
            "--state",
            type=Path,
            default=Path(STORE_FILE),
            help="the state database of serve(), or the root folder of @crystallize "
            f"(default: {STORE_FILE} in the current folder)",
        )
    loop = commands.add_parser("loop", help=_LOOP, description=f"{_LOOP[0].upper()}{_LOOP[1:]}.")
    loop.add_argument(
        "inputs",
        nargs="?",
        type=Path,
        help='a JSON file {"task": "what to answer", "inputs": ["one text", "another text"]} '
        "(default: a small sample)",
    )
    loop.add_argument(
        "--report",
        type=Path,
        default=Path("loop-report.md"),
        help="the report file to write, which must not exist yet (default: %(default)s)",
    )
    loop.add_argument(
        "--max-calls",
        type=_call_limit,
        default=_LOOP_CALLS,
        help="the most model calls the run may make, retries included (default: %(default)s)",
    )
    loop.add_argument(
        "--spend",
        action="store_true",
        help="make the model calls. Without it nothing is called",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "loop":
            return _loop(args)
        path = args.state / STORE_FILE if args.state.is_dir() else args.state
        if args.command in _ACTIONS:
            build = args.command == "build"
            print(_build(path, args.route) if build else _move(args.command, path, args.route))
            return 0
        routes = route_status(state_path=path, route_key=args.route)
        if not routes:
            text = "No routes recorded."
        elif args.command == "status":
            text = _status(routes)
        elif args.command == "scout":
            text = _scout(path, routes)
        else:
            text = _report(path, routes)
    except (
        OSError,
        LookupError,
        ValueError,
        sqlite3.Error,
        TransitionRefused,
        ImportError,  # the extra of the chosen model is not installed
    ) as exc:
        print(f"ai-crystallization: {exc}", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
