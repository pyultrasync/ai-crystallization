# ADDED AFTER THE RUN. This is NOT the original harness. The measured run of 2026-12-25 used
# live_proof_1a107e2.py at library commit 1a107e2, a pre-release commit that is not in the public
# repository. This file is that harness ported to the storage layout of version 0.1.0, so that
# the run can be replayed against the public repository. The c29bd62 in the file name and in the
# messages below is the development commit the port was tested on. It is not public either, so
# no reader can check it out: where a message says to check out c29bd62, use the 0.1.0 release.
#
# What differs from live_proof_1a107e2.py, and nothing else does:
#   1. Storage. The library moved from separate files (state.json, shadow.jsonl, serving.jsonl,
#      serving-calls.jsonl, corpus/) to one SQLite store, state.db. Every call that took those
#      paths now takes state_path only; CorpusRecorder and call_ledger_path are gone from the
#      imports, read_corpus is added; the route history is read through
#      ai_crystallization.state.StateStore, not from state.json; the report's last line names
#      state.db.
#   2. Background canary. The library now compares canary samples on a background thread, so
#      Run.call() calls wait_for_comparisons() after serve(), then raises a budget stop again if
#      one happened on that thread.
#   3. A start-up check, check_library(), prints the library commit and stops if the library
#      does not have the interface this file needs. library_commit() moved up for it.
#   4. The module docstring describes the above.
# The same in every respect: the 66 dates, the seed and how it is used, the route, the phases
# and their call counts, the budget guard, the stand-in model, the injected fault, the verdicts
# and the evidence.json fields.
"""Capped live proof for ai-crystallization.

Question it answers: can a real model write a deterministic function (a "crystal") for a route,
and does that function then earn promotion on shadow evidence, serve, and get demoted by the
canary when the model disagrees?

Run it from a clone of the library at version 0.1.0 (see README.md); no commit has to be
checked out. For the pre-release layout, where storage was still JSON and JSONL files, the
harness is live_proof_1a107e2.py:

    uv run python <this file> --fake          # no key, no network, no spend
    uv run python <this file> --live          # real model, owner's key, capped

What it uses from the library: `serve`, `generate_candidate`, `crystallization_report`,
`render_report`, `read_ledger`, `read_calls`, `read_corpus`, `shadow_window`, `Route`,
`CrystalRegistry`, `ModelReply`, `TokenUsage` (all exported from the package root), plus
`ai_crystallization.agent.configured_model()`, the library's own Anthropic provider,
`ai_crystallization.scout.score_route` for the scout verdict, and
`ai_crystallization.state.StateStore` to read the route history (the package root exports no
reader for it). Nothing is patched.

Library version: every file the old harness passed to the library is now one SQLite store,
`state.db`. At start-up the script prints the library commit it runs against and stops with a
message if the library is older or newer than the storage interface it was written for.

Key handling: live mode needs ANTHROPIC_API_KEY to be exported in the shell that runs it. This
script only checks that the variable is set. It never prints it, never writes it, and never reads
a key from a file. The Anthropic SDK inside the library reads the variable itself.

Budget: every model call goes through `BudgetedModel`. Before a call it refuses if the money
already spent plus the worst case of the next call would pass the cap. After a call it adds the
token counts the provider reported. The cap is a flag (`--cap`), 2 USD by default, and the script
refuses any value above 10.

Dataset: the 66 legal public holidays of the United States for 2021 to 2026, as dates, derived
from the rules in 5 U.S.C. 6103(a) (public law, public domain; the Office of Personnel Management
publishes the yearly schedule at https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/).
These are the statutory dates, not the "observed" weekdays. The task is date normalisation: the
date written as English text goes in, the ISO 8601 date comes out. The script checks the embedded
rows against the statute rules every time it starts.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import inspect
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from pydantic import BaseModel

TARGET_COMMIT = "c29bd62ebcada67699d5ee073854ed3df4347869"
OLD_HARNESS = "live_proof_1a107e2.py"  # the harness for commit 1a107e2, kept next to this file
# What this harness takes from the package root, and the keyword arguments it passes.
_NEEDED_NAMES = (
    "CrystalRegistry", "ModelReply", "Route", "TokenUsage", "crystallization_report",
    "generate_candidate", "read_calls", "read_corpus", "read_ledger", "render_report", "serve",
    "shadow_window", "wait_for_comparisons")
_NEEDED_ARGUMENTS = {
    "serve": ("state_path", "crystals", "model"),
    "generate_candidate": ("state_path", "crystals", "model"),
    "crystallization_report": ("state_path", "route_keys"),
    "read_corpus": ("route_key", "store_path"),
}
_OLD_STORAGE_ARGUMENTS = ("corpus", "shadow_ledger_path", "serving_ledger_path")


def library_commit() -> str:
    import ai_crystallization
    folder = Path(ai_crystallization.__file__).parent
    try:
        done = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10)
        return done.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def check_library() -> None:
    """Print the library commit, and stop with a message if the library does not have the
    storage interface this harness was written for. Runs before anything else is imported from
    the library, so a wrong version never shows up as an ImportError."""
    import ai_crystallization as lib
    commit = library_commit()
    print(f"library commit: {commit} (this harness targets {TARGET_COMMIT[:7]})", flush=True)

    def arguments(name: str) -> set[str]:
        found = getattr(lib, name, None)
        return set(inspect.signature(found).parameters) if found else set()

    old = [f"it still exports {name}" for name in ("call_ledger_path",) if hasattr(lib, name)]
    old += [f"{name}() still takes {arg}" for name in ("serve", "generate_candidate")
            for arg in _OLD_STORAGE_ARGUMENTS if arg in arguments(name)]
    if not hasattr(lib, "read_corpus"):
        old.append("it has no read_corpus")
    if old:
        raise SystemExit(
            f"The library at commit {commit} is too old for this harness: {'; '.join(old)}. "
            f"This harness needs the single SQLite store of commit {TARGET_COMMIT[:7]}. Check "
            f"out {TARGET_COMMIT[:7]}, or for commit 1a107e2 run {OLD_HARNESS}. "
            "Nothing was run and nothing was spent.")
    new = [f"it no longer exports {name}" for name in _NEEDED_NAMES if not hasattr(lib, name)]
    new += [f"{name}() no longer takes {arg}" for name, args in _NEEDED_ARGUMENTS.items()
            for arg in args if hasattr(lib, name) and arg not in arguments(name)]
    try:
        from ai_crystallization.scout import score_route  # noqa: F401
        from ai_crystallization.state import StateStore
        new += [f"StateStore has no {name}" for name in ("load", "get_route")
                if not hasattr(StateStore, name)]
    except ImportError as exc:
        new.append(f"{exc.name or 'a module'} cannot be imported")
    if new:
        raise SystemExit(
            f"The library at commit {commit} is too new for this harness: {'; '.join(new)}. "
            f"Check out {TARGET_COMMIT[:7]} in the clone, or port the harness again. "
            "Nothing was run and nothing was spent.")
    if commit != TARGET_COMMIT:
        print(f"WARNING: this harness was verified on {TARGET_COMMIT[:7]} only. The library at "
              f"{commit} has the interface it needs, but that pair was not tested.", flush=True)


check_library()

from ai_crystallization import (  # noqa: E402
    CrystalRegistry,
    ModelReply,
    Route,
    TokenUsage,
    crystallization_report,
    generate_candidate,
    read_calls,
    read_corpus,
    read_ledger,
    render_report,
    serve,
    shadow_window,
    wait_for_comparisons,
)
from ai_crystallization.scout import score_route  # noqa: E402
from ai_crystallization.state import StateStore  # noqa: E402

CAP_CEILING_USD = 10.0
DEFAULT_CAP_USD = 2.0
DEFAULT_MODEL = "claude-sonnet-5"  # the library's own default (ai_crystallization.DEFAULT_MODEL)
# Price assumptions, USD per million tokens. The list price this was prepared against
# (2026-11) is 2 in / 10 out for claude-sonnet-5. The defaults are set higher on purpose, so the
# estimate errs on the side of stopping early. Override them if you pick another model.
DEFAULT_PRICE_IN = 3.0
DEFAULT_PRICE_OUT = 15.0
MAX_OUTPUT_TOKENS = 4096  # hard-coded in the library's provider call (agent.py)
CHARS_PER_TOKEN = 2.5  # deliberately low, so the pre-call estimate of the prompt is high

RECORD_CALLS = 24
SERVE_CALLS = 12
FORCED_MAX_CALLS = 400
FOLLOW_UP_CALLS = 3

HOLIDAYS = (
    "New Year's Day", "Birthday of Martin Luther King, Jr.", "Washington's Birthday",
    "Memorial Day", "Juneteenth National Independence Day", "Independence Day", "Labor Day",
    "Columbus Day", "Veterans Day", "Thanksgiving Day", "Christmas Day",
)
# One line per year, in the order of HOLIDAYS. Source: 5 U.S.C. 6103(a).
DATES = """
2021-01-01 2021-01-18 2021-02-15 2021-05-31 2021-06-19 2021-07-04 2021-09-06 2021-10-11 2021-11-11 2021-11-25 2021-12-25
2022-01-01 2022-01-17 2022-02-21 2022-05-30 2022-06-19 2022-07-04 2022-09-05 2022-10-10 2022-11-11 2022-11-24 2022-12-25
2023-01-01 2023-01-16 2023-02-20 2023-05-29 2023-06-19 2023-07-04 2023-09-04 2023-10-09 2023-11-11 2023-11-23 2023-12-25
2024-01-01 2024-01-15 2024-02-19 2024-05-27 2024-06-19 2024-07-04 2024-09-02 2024-10-14 2024-11-11 2024-11-28 2024-12-25
2025-01-01 2025-01-20 2025-02-17 2025-05-26 2025-06-19 2025-07-04 2025-09-01 2025-10-13 2025-11-11 2025-11-27 2025-12-25
2026-01-01 2026-01-19 2026-02-16 2026-05-25 2026-06-19 2026-07-04 2026-09-07 2026-10-12 2026-11-11 2026-11-26 2026-12-25
""".split()


class DateText(BaseModel):
    text: str


class IsoDate(BaseModel):
    iso_date: str


ROUTE = Route(
    key="normalise_date", input_schema=DateText, output_schema=IsoDate,
    instructions="The input text is one calendar date written in English. Return the same date "
                 "in ISO 8601 form, YYYY-MM-DD, in the field iso_date.")


# ------------------------------------------------------------------------------------ dataset
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    days = [dt.date(year, month, day) for day in range(1, calendar.monthrange(year, month)[1] + 1)
            if dt.date(year, month, day).weekday() == weekday]
    return days[n]


def _statute_dates(year: int) -> list[dt.date]:
    monday, thursday = 0, 3
    return [
        dt.date(year, 1, 1), _nth_weekday(year, 1, monday, 2), _nth_weekday(year, 2, monday, 2),
        _nth_weekday(year, 5, monday, -1), dt.date(year, 6, 19), dt.date(year, 7, 4),
        _nth_weekday(year, 9, monday, 0), _nth_weekday(year, 10, monday, 1),
        dt.date(year, 11, 11), _nth_weekday(year, 11, thursday, 3), dt.date(year, 12, 25),
    ]


def _as_text(day: dt.date, style: int) -> str:
    month = calendar.month_name[day.month]
    if style == 0:  # the form the Office of Personnel Management uses, with the year added
        return f"{calendar.day_name[day.weekday()]}, {month} {day.day:02d}, {day.year}"
    if style == 1:
        return f"{day.day} {month} {day.year}"
    return f"{month[:3]} {day.day}, {day.year}"


def dataset(seed: int) -> list[dict]:
    """The 66 rows in a fixed shuffled order: holiday name, input text and the true ISO date."""
    days = [dt.date.fromisoformat(text) for text in DATES]
    expected = [day for year in range(2021, 2027) for day in _statute_dates(year)]
    if days != expected:
        raise SystemExit("the embedded dataset does not match the rules of 5 U.S.C. 6103(a)")
    rows = [{"holiday": HOLIDAYS[i % len(HOLIDAYS)], "text": _as_text(day, i % 3),
             "truth": day.isoformat()} for i, day in enumerate(days)]
    random.Random(seed).shuffle(rows)
    if len({row["text"] for row in rows}) != len(rows):
        raise SystemExit("the dataset has a repeated input")
    return rows


# ------------------------------------------------------------------------------------- budget
class BudgetStop(BaseException):
    """Raised before a model call that could pass the cap. A BaseException on purpose: the
    library catches Exception around its canary call, and the stop must not be swallowed."""


class BudgetedModel:
    """Wraps a model callable. Counts tokens from each reply and stops before the cap."""

    def __init__(self, inner, *, cap_usd: float, price_in: float, price_out: float,
                 max_calls: int, simulated: bool) -> None:
        self.inner, self.cap_usd, self.max_calls = inner, cap_usd, max_calls
        self.price_in, self.price_out, self.simulated = price_in, price_out, simulated
        self.calls = self.input_tokens = self.output_tokens = self.unreported = 0
        self.stopped: str | None = None
        self.log: list[dict] = []
        self.phase = "start"

    def cost(self, input_tokens: int | float, output_tokens: int | float) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1_000_000

    @property
    def spent_usd(self) -> float:
        return self.cost(self.input_tokens, self.output_tokens)

    def __call__(self, *, system: str, prompt: str):
        worst_next = self.cost((len(system) + len(prompt)) / CHARS_PER_TOKEN, MAX_OUTPUT_TOKENS)
        if self.spent_usd + worst_next > self.cap_usd:
            self.stopped = (f"budget: spent {self.spent_usd:.4f} USD, the next call could cost up "
                            f"to {worst_next:.4f} USD, cap {self.cap_usd:.2f} USD")
            raise BudgetStop(self.stopped)
        if self.calls >= self.max_calls:
            self.stopped = f"call limit: {self.calls} model calls made, limit {self.max_calls}"
            raise BudgetStop(self.stopped)
        reply = self.inner(system=system, prompt=prompt)
        self.calls += 1
        text = reply.text if isinstance(reply, ModelReply) else reply
        usage = reply.usage if isinstance(reply, ModelReply) else None
        if usage is None:  # the provider reported nothing: count a high estimate instead
            self.unreported += 1
            usage = TokenUsage(input_tokens=int((len(system) + len(prompt)) / CHARS_PER_TOKEN) + 1,
                               output_tokens=int(len(text) / CHARS_PER_TOKEN) + 1)
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.log.append({"call": self.calls, "phase": self.phase,
                         "input_tokens": usage.input_tokens,
                         "output_tokens": usage.output_tokens,
                         "spent_usd_after": round(self.spent_usd, 6)})
        return ModelReply(text, usage)


# --------------------------------------------------------------------------------- fake model
FAKE_SOURCE = '''\
def answer(data):
    months = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
              "sep": 9, "oct": 10, "nov": 11, "dec": 12}
    parts = data["text"].replace(",", " ").split()
    if len(parts) == 4:
        parts = parts[1:]
    if len(parts) != 3:
        return None
    first, second, year = parts
    if first.isdigit():
        day, name = first, second
    else:
        day, name = second, first
    month = months.get(name.lower()[:3])
    if month is None or not day.isdigit() or not year.isdigit():
        return None
    return {"iso_date": year + "-" + str(month).zfill(2) + "-" + day.zfill(2)}
'''


def _parse_date_text(text: str) -> str:
    parts = text.replace(",", " ").split()
    parts = parts[1:] if len(parts) == 4 else parts
    day, name = (parts[0], parts[1]) if parts[0].isdigit() else (parts[1], parts[0])
    month = [m[:3] for m in calendar.month_name].index(name[:3])
    return f"{parts[2]}-{month:02d}-{int(day):02d}"


def fake_model(*, system: str, prompt: str) -> ModelReply:
    """Stands in for the provider under --fake. Token counts are simulated from text length."""
    if system.startswith("You write one pure Python function"):
        text = FAKE_SOURCE
    else:
        payload = json.loads(prompt.rsplit("Input: ", 1)[1])
        text = json.dumps({"iso_date": _parse_date_text(payload["text"])})
    return ModelReply(text, TokenUsage(input_tokens=(len(system) + len(prompt)) // 4,
                                       output_tokens=len(text) // 4 + 1))


class Tampered:
    """The forced fault: the model is really called, then its answer is replaced by a wrong
    date, so that the canary sees the live answer disagree with the crystal."""

    def __init__(self, inner) -> None:
        self.inner, self.tampered = inner, 0

    def __call__(self, *, system: str, prompt: str) -> ModelReply:
        reply = self.inner(system=system, prompt=prompt)
        self.tampered += 1
        return ModelReply(json.dumps({"iso_date": "1900-01-01"}), reply.usage)


# ---------------------------------------------------------------------------------------- run
class Run:
    def __init__(self, out: Path, model: BudgetedModel, evidence: dict) -> None:
        self.out, self.model = out, model
        self.state = out / "state.db"  # the one store: state, corpus, both ledgers, calls
        self.crystals = CrystalRegistry()
        self.evidence = evidence  # filled as the run goes, so an early stop keeps it
        self.last_stage = "recorded"
        self.serve_calls = 0

    def paths(self) -> dict:
        return dict(state_path=self.state)

    def stage(self) -> str:
        rows = crystallization_report(route_keys=[ROUTE.key], **self.paths())
        return next(r.stage.value for r in rows if r.route_key == ROUTE.key)

    def history(self) -> list[dict]:
        if not self.state.exists():
            return []
        store = StateStore(self.state)
        store.load()
        state = store.get_route(ROUTE.key)
        return [row.to_dict() for row in state.history] if state else []

    def call(self, row: dict, model=None) -> dict:
        """One call through the library's public entry point. Returns what happened."""
        self.serve_calls += 1
        answer = serve(ROUTE, DateText(text=row["text"]), crystals=self.crystals,
                       model=model or self.model, **self.paths())
        # Port for the background canary: the canary now compares on a background thread. Wait for it, so that the
        # stage, the ledger and the model call count read below are those of this call.
        wait_for_comparisons()
        # The library logs what the background comparison raises, BudgetStop included, so the
        # stop is raised again here.
        if self.model.stopped:
            raise BudgetStop(self.model.stopped)
        source = read_calls(self.state)[-1].source
        stage = self.stage()
        if stage != self.last_stage:
            line = (f"serve call {self.serve_calls}: stage {self.last_stage} -> {stage} "
                    f"(model calls so far {self.model.calls}, "
                    f"spent {self.model.spent_usd:.4f} USD)")
            print("  " + line)
            self.evidence["transitions"].append(line)
            self.last_stage = stage
        return {"input": row["text"], "truth": row["truth"], "answer": answer.iso_date,
                "correct": answer.iso_date == row["truth"], "source": source, "stage": stage}


def run(args: argparse.Namespace, out: Path, model: BudgetedModel, evidence: dict) -> int:
    rows = dataset(args.seed)
    random.seed(args.seed)  # the library's canary draws from the standard generator
    job = Run(out, model, evidence)
    ev = job.evidence
    record_rows, rest = rows[:RECORD_CALLS], rows[RECORD_CALLS:]

    # 1. Record: the model answers, the library records every call.
    print(f"[1/6] record: {len(record_rows)} calls answered by the model")
    model.phase = "record"
    recorded = [job.call(row) for row in record_rows]
    ev["phases"]["record"] = {
        "calls": len(recorded), "model_answers_equal_to_truth": sum(r["correct"] for r in recorded),
        "stage_after": job.stage()}

    # 2. Scout: what the library's scout says about the recorded corpus.
    score = score_route(read_corpus(ROUTE.key, job.state), ROUTE.key)
    ev["phases"]["scout"] = {
        "verdict": score.verdict, "reason": score.reason, "rows": score.repetition,
        "determinism": score.determinism, "fitness": score.fitness,
        "note": "no input repeats, so the scout cannot measure determinism and builds no lookup "
                "table; this is the case the model-written builder exists for"}
    print(f"[2/6] scout: verdict {score.verdict} ({score.reason}), {score.repetition} rows")

    # 3. Build: ask the model once for a pure function; the library checks it offline.
    model.phase = "generate"
    attempts = []
    result = None
    for attempt in range(1, args.attempts + 1):
        result = generate_candidate(ROUTE, state_path=job.state,
                                    crystals=job.crystals, model=model)
        attempts.append({"attempt": attempt, "outcome": result.outcome, "reason": result.reason,
                         "source_file": str(result.source_path) if result.source_path else None})
        print(f"[3/6] build attempt {attempt}: {result.outcome}: {result.reason}")
        if result.outcome == "registered":
            break
    ev["phases"]["build"] = {"attempts": attempts}
    if result is None or result.outcome != "registered":
        ev["verdict"] = "NOT PROVEN: the model did not produce a function that passed the checks"
        return 2
    ev["phases"]["build"]["candidate_source"] = result.source_path.read_text()
    ev["phases"]["build"]["candidate_identity"] = result.crystal.identity
    ev["phases"]["build"]["candidate_version"] = result.crystal.version

    # 4. Shadow: new inputs; the model answers, the function runs beside it.
    print("[4/6] shadow: held-out inputs, the model answers and the function is compared")
    model.phase = "shadow"
    shadow_calls = []
    while rest and job.last_stage != "serving":
        shadow_calls.append(job.call(rest.pop(0)))
    window = shadow_window(job.state, ROUTE.key)
    ledger = [r for r in read_ledger(job.state) if r.route_key == ROUTE.key]
    ev["phases"]["shadow"] = {
        "calls": len(shadow_calls), "matches": window.matches, "diffs": window.diffs,
        "misses": window.misses, "failures": window.failures,
        "model_answers_equal_to_truth": sum(r["correct"] for r in shadow_calls),
        "all_inputs_unseen_by_the_builder": True,
        "blocking_rows": [{"outcome": r.outcome, "input": r.input_json,
                           "live": r.live_output_json, "candidate": r.candidate_output_json}
                          for r in ledger if r.outcome not in ("match", "miss")]}
    promoted = job.last_stage == "serving"
    ev["phases"]["promotion"] = {
        "promoted": promoted,
        "history": [f"{h['from']} -> {h['to']}: {h['evidence']}" for h in job.history()]}
    if not promoted:
        ev["verdict"] = ("NOT PROVEN: the function did not earn promotion "
                         f"({window.matches} matches, {window.diffs} blocking rows)")
        return 2

    # 5. Serve: the function answers; the library's own canary samples about one call in ten.
    print(f"[5/6] serve: up to {SERVE_CALLS} calls, answered by the function")
    model.phase = "serve"
    calls_before = model.calls
    served = []
    for row in rest[:SERVE_CALLS]:
        served.append(job.call(row))
        if job.last_stage != "serving":
            break
    rest = rest[len(served):]
    ev["phases"]["serve"] = {
        "calls": len(served), "answered_by_function": sum(r["source"] == "crystal" for r in served),
        "function_answers_equal_to_truth": sum(r["correct"] for r in served
                                               if r["source"] == "crystal"),
        "model_calls_made_by_the_canary_or_fallback": model.calls - calls_before,
        "demoted_without_force": job.last_stage != "serving"}

    # 6. Forced demotion: the live answer is made wrong; the canary must notice and demote.
    model.phase = "forced-demotion"
    forced = {"forced": False}
    if job.last_stage == "serving":
        print("[6/6] forced demotion: the live answer is replaced by a wrong date")
        tampered = Tampered(model)
        probe_row = record_rows[0]
        for tries in range(1, FORCED_MAX_CALLS + 1):
            job.call(probe_row, model=tampered)
            if job.last_stage != "serving":
                break
        last = [r for r in read_ledger(job.state) if r.route_key == ROUTE.key][-1]
        forced = {"forced": True, "serve_calls_until_the_canary_sampled": tries,
                  "model_calls_tampered": tampered.tampered,
                  "evidence_row": {"outcome": last.outcome, "diff_fields": last.diff_fields},
                  "demoted": job.last_stage == "shadowing"}
    model.phase = "after-demotion"
    after = [job.call(row) for row in (rest or record_rows)[:FOLLOW_UP_CALLS]] \
        if job.last_stage == "shadowing" else []
    forced["calls_after_demotion"] = [{"source": r["source"], "stage": r["stage"]} for r in after]
    ev["phases"]["demotion"] = forced
    ev["phases"]["promotion"]["history"] = [
        f"{h['from']} -> {h['to']}: {h['evidence']}" for h in job.history()]
    demoted = job.last_stage == "shadowing" and all(r["source"] == "model" for r in after)
    ev["verdict"] = ("PROVEN: a model-written function passed the offline check, earned promotion "
                     "on unseen inputs, served, and was demoted by the canary"
                     if demoted else "PARTLY PROVEN: promoted and served, but not demoted")
    return 0 if demoted else 2


# ------------------------------------------------------------------------------------- report
def write_report(out: Path, args: argparse.Namespace, model: BudgetedModel, evidence: dict,
                 started: float, error: str | None) -> None:
    mode = "FAKE (no real model, token counts simulated, cost not real)" if args.fake else "LIVE"
    evidence["run"] = {
        "mode": mode, "model": "fake" if args.fake else args.model,
        "library_commit": library_commit(), "seed": args.seed,
        "started_utc": dt.datetime.fromtimestamp(started, dt.timezone.utc).isoformat(),
        "seconds": round(time.time() - started, 1), "error": error}
    evidence["cost"] = {
        "model_calls": model.calls, "input_tokens": model.input_tokens,
        "output_tokens": model.output_tokens,
        "price_usd_per_million_input": model.price_in,
        "price_usd_per_million_output": model.price_out,
        "estimated_usd": round(model.spent_usd, 6), "cap_usd": model.cap_usd,
        "calls_where_the_provider_reported_no_usage": model.unreported,
        "stopped_by_budget": model.stopped, "per_call": model.log}
    evidence.setdefault("verdict", f"INCOMPLETE: {error or model.stopped or 'stopped early'}")
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2))

    p, c = evidence["phases"], evidence["cost"]
    lines = [f"# Live proof evidence: {evidence['verdict']}", "",
             f"- Mode: {mode}", f"- Model: {evidence['run']['model']}",
             f"- Library commit: {evidence['run']['library_commit']}",
             f"- Started (UTC): {evidence['run']['started_utc']}, "
             f"took {evidence['run']['seconds']} s",
             f"- Dataset: 66 United States legal public holidays, 2021 to 2026 "
             f"(5 U.S.C. 6103(a)), as date text; seed {args.seed}", ""]
    if error:
        lines += [f"**Stopped early:** {error}", ""]
    lines += ["## Tokens and estimated cost", "",
              f"- Model calls: {c['model_calls']}",
              f"- Tokens: {c['input_tokens']} in, {c['output_tokens']} out",
              f"- Estimated cost: {c['estimated_usd']:.4f} USD at {c['price_usd_per_million_input']} "
              f"USD per million tokens in and {c['price_usd_per_million_output']} out "
              f"(cap {c['cap_usd']:.2f} USD)",
              f"- Calls where the provider reported no usage (estimated high instead): "
              f"{c['calls_where_the_provider_reported_no_usage']}",
              f"- Stopped by the budget: {c['stopped_by_budget'] or 'no'}", ""]
    if "record" in p:
        lines += ["## 1. Record", "",
                  f"{p['record']['calls']} calls answered by the model and recorded. "
                  f"{p['record']['model_answers_equal_to_truth']} of them equal the true date. "
                  f"Stage after: {p['record']['stage_after']}.", ""]
    if "scout" in p:
        s = p["scout"]
        lines += ["## 2. Scout score", "",
                  f"Verdict {s['verdict']} (reason {s['reason']}), {s['rows']} validated rows, "
                  f"determinism {s['determinism']}, fitness {s['fitness']}. {s['note']}.", ""]
    if "build" in p:
        lines += ["## 3. Candidate written by the model", ""]
        lines += [f"- Attempt {a['attempt']}: {a['outcome']}: {a['reason']} "
                  f"(stored at {a['source_file']})" for a in p["build"]["attempts"]]
        if "candidate_source" in p["build"]:
            lines += ["", f"Identity: `{p['build']['candidate_identity']}`, version "
                      f"{p['build']['candidate_version']}. Source:", "", "```python",
                      p["build"]["candidate_source"].rstrip(), "```"]
        lines.append("")
    if "shadow" in p:
        s = p["shadow"]
        lines += ["## 4. Shadow window", "",
                  f"{s['calls']} calls on inputs the builder never saw. Window of the candidate: "
                  f"{s['matches']} matches, {s['diffs']} blocking rows (diffs or failures), "
                  f"{s['misses']} misses. The model's answers equal the true date in "
                  f"{s['model_answers_equal_to_truth']} of {s['calls']} calls.", ""]
        lines += [f"- Blocking row: {json.dumps(row)}" for row in s["blocking_rows"]]
    if "promotion" in p:
        lines += ["", "## 5. Promotion and route history", "",
                  f"Promoted: {'yes' if p['promotion']['promoted'] else 'no'}. History written by "
                  "the library (no stage was set by this script):", ""]
        lines += [f"- {h}" for h in p["promotion"]["history"]] + [""]
    if "serve" in p:
        s = p["serve"]
        lines += ["## 6. Serving", "",
                  f"{s['calls']} calls, {s['answered_by_function']} answered by the function, "
                  f"{s['function_answers_equal_to_truth']} of those equal the true date. Model "
                  f"calls in this phase (canary samples or fallbacks): "
                  f"{s['model_calls_made_by_the_canary_or_fallback']}. Demoted without force: "
                  f"{'yes' if s['demoted_without_force'] else 'no'}.", ""]
    if "demotion" in p:
        d = p["demotion"]
        lines += ["## 7. Forced demotion", ""]
        if d.get("forced"):
            lines += [f"The live answer was replaced by a wrong date. The canary sampled on serve "
                      f"call {d['serve_calls_until_the_canary_sampled']} of this phase "
                      f"({d['model_calls_tampered']} model calls tampered), wrote a "
                      f"{d['evidence_row']['outcome']} row for {d['evidence_row']['diff_fields']} "
                      f"and the route was demoted: {'yes' if d['demoted'] else 'no'}."]
        else:
            lines += ["Not forced: the route had already left serving."]
        lines += [f"Calls after the demotion: {d['calls_after_demotion']}.", ""]
    lines += ["## Stage changes seen by this script", ""]
    lines += [f"- {t}" for t in evidence["transitions"]] + [""]
    try:
        job_paths = dict(state_path=out / "state.db")
        lines += ["## The library's own report", "", "```",
                  render_report(crystallization_report(**job_paths)), "```", ""]
    except Exception as exc:
        lines += [f"The library's report could not be rendered: {type(exc).__name__}", ""]
    lines += ["Raw files next to this report: evidence.json, state.db (one SQLite store with the "
              "route state, the corpus, both ledgers and the call rows), state-generated/.", ""]
    (out / "EVIDENCE-REPORT.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------------------- main
def cap_value(text: str) -> float:
    value = float(text)
    if not 0 < value <= CAP_CEILING_USD:
        raise argparse.ArgumentTypeError(
            f"the cap must be above 0 and at most {CAP_CEILING_USD:.0f} USD")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake", action="store_true", help="fake model: no key, no network")
    mode.add_argument("--live", action="store_true", help="real model, spends money")
    parser.add_argument("--cap", type=cap_value, default=DEFAULT_CAP_USD,
                        help=f"budget in USD, default {DEFAULT_CAP_USD}, at most "
                             f"{CAP_CEILING_USD:.0f}")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
    parser.add_argument("--price-in", type=float, default=DEFAULT_PRICE_IN,
                        help="USD per million input tokens used for the estimate")
    parser.add_argument("--price-out", type=float, default=DEFAULT_PRICE_OUT,
                        help="USD per million output tokens used for the estimate")
    parser.add_argument("--max-calls", type=int, default=150, help="hard limit on model calls")
    parser.add_argument("--attempts", type=int, default=2, choices=(1, 2, 3),
                        help="times the model may be asked for a function")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None,
                        help="folder for this run; must be new or empty")
    parser.add_argument("--yes", action="store_true", help="live mode: do not ask to confirm")
    args = parser.parse_args(argv)
    if args.price_in <= 0 or args.price_out <= 0:
        parser.error("prices must be above 0")

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path(__file__).parent / "runs" / f"{stamp}-{'fake' if args.fake else 'live'}"
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} is not empty; every run needs a new folder")
    out.mkdir(parents=True, exist_ok=True)

    if args.fake:
        inner = fake_model
    else:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("ANTHROPIC_API_KEY is not set in this shell. Export it, then run again. "
                  "Nothing was spent.", file=sys.stderr)
            return 3
        print(f"LIVE run: model {args.model}, cap {args.cap:.2f} USD, at most {args.max_calls} "
              f"model calls. Estimate uses {args.price_in} USD per million tokens in and "
              f"{args.price_out} out.")
        if not args.yes and input("Type RUN to start: ").strip() != "RUN":
            print("Not started. Nothing was spent.")
            return 3
        os.environ["ANTHROPIC_MODEL"] = args.model  # read by the library's provider
        from ai_crystallization.agent import configured_model
        inner = configured_model()
    model = BudgetedModel(inner, cap_usd=args.cap, price_in=args.price_in,
                          price_out=args.price_out, max_calls=args.max_calls,
                          simulated=args.fake)

    started, evidence, error, code = time.time(), {"phases": {}, "transitions": []}, None, 1
    try:
        code = run(args, out, model, evidence)
    except BudgetStop as stop:
        error, code = f"stopped by the budget guard: {stop}", 4
    except KeyboardInterrupt:
        error, code = "stopped by the owner (Ctrl-C)", 130
    except Exception as exc:
        # Only the type and a short text: never dump the environment or request headers.
        error, code = f"{type(exc).__name__}: {str(exc)[:300]}", 1
    finally:
        write_report(out, args, model, evidence, started, error)
    print(f"\n{evidence['verdict']}")
    print(f"model calls {model.calls}, tokens {model.input_tokens} in / {model.output_tokens} out, "
          f"estimated {model.spent_usd:.4f} USD of {args.cap:.2f} USD"
          + (" (simulated, fake model)" if args.fake else ""))
    print(f"report: {out / 'EVIDENCE-REPORT.md'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
