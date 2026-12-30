# ADDED AFTER THE RUN. This is NOT part of the measured run and NOT the original harness. It was
# written on 2026-12-26 to replay the run of 2026-12-25 against its recorded answers.
#
# What differs from live_proof_1a107e2.py: this file is not a harness. It loads a harness file
# (--harness) and calls its run() unchanged, with four differences around it:
#   1. The model. In place of a real model it answers from the run's record: the recorded answer
#      per date, and the recorded function for the one request to write a function.
#   2. Sampled answers use the true date. The run did not store the model's answer to a canary
#      sample (the library's canary rows hold no input and no answer), so where the canary asks
#      for an input with no recorded answer, the true date is returned and counted ("stand-ins").
#   3. The seed. By default the dates keep the order of the run (seed 7) and each seed only seeds
#      the canary's random generator; the harness itself uses one seed for both (--vary both).
#   4. The limit. The run was made when one difference stopped a written function, so `serve` and
#      `generate_candidate` get error_limit=0, which keeps that rule.
# It writes no evidence folder and makes no model call.
"""Replay the measured run against its recorded model answers. No model call, no network, no key.

The harness runs unchanged; only the model is replaced by a lookup into the run's own record:

- a date question is answered with the answer the model gave in the measured run, read from
  raw/corpus/normalise_date.jsonl (record phase) and raw/shadow.jsonl (shadow phase and the calls
  after the demotion);
- the one request for a function is answered with the function the model wrote in the measured
  run, read from evidence.json (phases.build.candidate_source);
- an input the model was never asked in the measured run has no recorded answer. The true date
  stands in for it, and the count of such answers is reported per seed (column "stand-ins").
  In the measured run every recorded model answer equalled the true date.

Seeds: the harness uses one seed for two things, the order of the 66 dates and the standard random
generator the library's canary draws from. Two modes:

- --vary canary (default): the dates keep the order of the measured run (seed 7) and only the
  canary's generator is seeded with each seed. This replays the measured run's inputs.
- --vary both: the harness's own --seed, which also reorders the dates. The record and shadow
  phases then see other dates than in the measured run, so this is a simulation built on the
  recorded answers, not a replay of the measured run.

Usage (run from a clone of the library, see README.md):

    python replay_recorded.py --harness live_proof_1a107e2.py --run . --seeds 1-50
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.util
import io
import json
import re
import statistics
import sys
import tempfile
from pathlib import Path

MEASURED_SEED = 7


def load_harness(path: Path):
    spec = importlib.util.spec_from_file_location("harness", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["harness"] = module
    spec.loader.exec_module(module)
    for name in ("serve", "generate_candidate"):
        setattr(module, name, functools.partial(getattr(module, name), error_limit=0))
    return module


def recorded_answers(run: Path) -> tuple[dict[str, str], str]:
    """Input text -> the model's recorded answer (JSON text), and the recorded function source."""
    raw = run / "raw" if (run / "raw").is_dir() else run
    answers: dict[str, str] = {}
    for line in (raw / "corpus" / "normalise_date.jsonl").read_text().splitlines():
        row = json.loads(line)
        answers[json.loads(row["input_json"])["text"]] = row["output_json"]
    for line in (raw / "shadow.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["outcome"] == "match":  # the canary_diff row holds the injected wrong date
            answers[json.loads(row["input_json"])["text"]] = row["live_output_json"]
    evidence = json.loads((run / "evidence.json").read_text())
    return answers, evidence["phases"]["build"]["candidate_source"]


class RecordedModel:
    def __init__(self, harness, answers: dict[str, str], source: str, truth: dict[str, str]):
        self.harness, self.answers, self.source, self.truth = harness, answers, source, truth
        self.stand_ins = 0

    def __call__(self, *, system: str, prompt: str):
        if system.startswith("You write one pure Python function"):
            text = self.source
        else:
            asked = json.loads(prompt.rsplit("Input: ", 1)[1])["text"]
            text = self.answers.get(asked)
            if text is None:
                self.stand_ins += 1
                text = json.dumps({"iso_date": self.truth[asked]})
        usage = self.harness.TokenUsage(input_tokens=(len(system) + len(prompt)) // 4,
                                        output_tokens=len(text) // 4 + 1)
        return self.harness.ModelReply(text, usage)


def replay_one(harness, seed: int, vary: str, answers, source) -> dict:
    original = harness.dataset
    truth = {row["text"]: row["truth"] for row in original(MEASURED_SEED)}
    if vary == "canary":
        harness.dataset = lambda _seed: original(MEASURED_SEED)
    inner = RecordedModel(harness, answers, source, truth)
    model = harness.BudgetedModel(inner, cap_usd=10.0, price_in=3.0, price_out=15.0,
                                  max_calls=1000, simulated=True)
    evidence: dict = {"phases": {}, "transitions": []}
    args = argparse.Namespace(fake=True, model="recorded answers", cap=10.0, attempts=1, seed=seed)
    printed = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(printed), \
                contextlib.redirect_stderr(printed):
            harness.run(args, Path(folder), model, evidence)
    finally:
        harness.dataset = original
    phases = evidence["phases"]
    serve, demotion = phases.get("serve", {}), phases.get("demotion", {})
    changes = [int(re.match(r"serve call (\d+):", line).group(1))
               for line in evidence["transitions"]]
    return {
        "seed": seed,
        "serving_calls": serve.get("calls"),
        "canary_samples": serve.get("model_calls_made_by_the_canary_or_fallback"),
        "demoted_without_force": serve.get("demoted_without_force"),
        "disagreement_caught": bool(demotion.get("demoted")),
        "caught_on_forced_call": demotion.get("serve_calls_until_the_canary_sampled"),
        "stage_change_calls": changes,
        "model_calls": model.calls,
        "stand_ins": inner.stand_ins,
        "verdict": evidence.get("verdict", "").split(":")[0],
    }


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    return seeds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True,
                        help="folder that holds evidence.json and the raw files")
    parser.add_argument("--seeds", default="1-50")
    parser.add_argument("--vary", choices=("canary", "both"), default="canary")
    parser.add_argument("--json", type=Path, default=None, help="also write the rows here")
    args = parser.parse_args()

    harness = load_harness(args.harness)
    answers, source = recorded_answers(args.run)
    rows = [replay_one(harness, seed, args.vary, answers, source)
            for seed in parse_seeds(args.seeds)]

    print("| seed | canary samples / serving calls | caught | on forced call | stage changes at "
          "serve call | stand-ins |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seed']} | {r['canary_samples']} / {r['serving_calls']} | "
              f"{'yes' if r['disagreement_caught'] else 'no'} | {r['caught_on_forced_call']} | "
              f"{', '.join(map(str, r['stage_change_calls']))} | {r['stand_ins']} |")
    samples = [r["canary_samples"] for r in rows if r["canary_samples"] is not None]
    caught = [r["caught_on_forced_call"] for r in rows if r["caught_on_forced_call"]]
    print()
    print(f"seeds {rows[0]['seed']} to {rows[-1]['seed']}, vary {args.vary}: canary samples per "
          f"{rows[0]['serving_calls']} serving calls: min {min(samples)}, max {max(samples)}, "
          f"median {statistics.median(samples)}, mean {statistics.mean(samples):.2f}")
    print(f"disagreement caught in {sum(r['disagreement_caught'] for r in rows)} of {len(rows)} "
          f"seeds; forced calls until caught: min {min(caught)}, max {max(caught)}, "
          f"median {statistics.median(caught)}")
    if args.json:
        args.json.write_text(json.dumps({"vary": args.vary, "harness": args.harness.name,
                                         "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
