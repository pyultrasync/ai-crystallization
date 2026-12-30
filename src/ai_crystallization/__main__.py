"""`python -m ai_crystallization module:ROUTE --state FILE`
or `python -m ai_crystallization module:function` for a function decorated with `@crystallize`.

Asks the configured model for a candidate, up to 5 times (see `generate_candidate`). Spends model
quota.
"""

from __future__ import annotations

import argparse
import pkgutil
from collections.abc import Sequence
from pathlib import Path

from .agent import ModelCallable
from .crystal import CrystalRegistry
from .decorator import adoption_of
from .generate import generate_candidate
from .routes import Route
from .state import MAX_TRIES


def main(argv: Sequence[str] | None = None, *, model: ModelCallable | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai_crystallization",
        description="Ask the model for a pure function that answers a recorded route. "
        f"One run can make up to {MAX_TRIES} writing calls by default: when a function fails the "
        "check against the record, the model is asked again. Set --max-tries 1 for a single call. "
        "Spends model quota and sends recorded examples to the model. On a route that does not "
        "redact, the function and the table of recorded answers serve side by side: the table "
        "answers first.",
    )
    parser.add_argument(
        "route",
        metavar="module:NAME",
        help="a Route object or a function decorated with @crystallize. The module is imported, "
        "which runs its import-time code",
    )
    parser.add_argument("--state", type=Path, help="the state database of serve(); Route only")
    parser.add_argument(
        "--max-tries",
        type=int,
        choices=range(1, MAX_TRIES + 1),
        default=MAX_TRIES,
        metavar="N",
        help=f"the most writing calls, from 1 to {MAX_TRIES} (default: {MAX_TRIES})",
    )
    args = parser.parse_args(argv)
    try:
        target = pkgutil.resolve_name(args.route)
    except (ImportError, AttributeError, ValueError) as exc:
        parser.error(f"cannot resolve {args.route}: {type(exc).__name__}: {exc}")
    if isinstance(target, Route):
        if args.state is None:
            parser.error("a Route needs --state")
        result = generate_candidate(
            target,
            state_path=args.state,
            crystals=CrystalRegistry(),
            model=model,
            max_tries=args.max_tries,
        )
    elif adoption_of(target) is None:
        parser.error(f"{args.route} is not a Route or a function decorated with @crystallize")
    elif args.state is not None:
        parser.error("a decorated function brings its own state: leave out --state")
    else:
        result = generate_candidate(target, model=model, max_tries=args.max_tries)
    print(f"{result.route_key}: {result.outcome}: {result.reason}")
    if result.source_path is not None:
        print(f"source: {result.source_path}")
    return 0 if result.outcome == "registered" else 1


if __name__ == "__main__":
    raise SystemExit(main())
