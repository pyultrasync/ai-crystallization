# Evidence: the one measured run

This folder holds the record of one run of the whole loop with a real model, and what you need to
replay it on your machine for free. It is one run on one easy task. Read "What this does not show"
before you quote a number from it.

## What the run was

- Date: 2026-12-25, started 01:05:20 UTC, took 180 seconds.
- Task: date normalisation. A date written as English text goes in ("Monday, January 20, 2025"),
  the ISO 8601 date comes out ("2025-01-20").
- Data: 66 dates, the 11 legal public holidays of the United States for each year 2021 to 2026,
  derived from the rules in 5 U.S.C. 6103(a). The dates are embedded in the harness, which checks
  them against the rules at every start.
- Model: claude-sonnet-5-5, reached through the Claude command line tool (`claude -p`). The run did
  not go through the library's own provider client.
- Library commit: `1a107e2`, a development commit from before the first public release. It is
  not in this repository, which was published without its development history. The same harness
  logic, ported to the storage layout of version 0.1.0, gives the same counts in the replay below.
- Result: 24 calls recorded; the model wrote one function, which passed the offline check on all
  24 recorded calls; in shadow it matched the model on 20 of 20 new inputs and the library promoted
  it at call 45; it then answered 12 of 12 serving calls, all correct; a wrong model answer was
  then injected, the canary caught it and the library demoted the route at call 67.
- Cost: 55 model calls in all, estimated 0.21 USD: the token counts times the list price of 3 USD
  per million tokens in and 15 out. The command line client itself reported 0.258 USD
  (`cli_reported_usd` in `evidence.json`). The token counts are the client's, 60,405 in and 1,665
  out, and include its own overhead on every call: a date call counts about 1,075 tokens in, most
  of it not the library's prompt. The same 55 prompts alone are about 7,526 tokens in, as the
  harness's free mode counts them (four characters per token). So "estimated tokens avoided" in
  `EVIDENCE-REPORT.md` is too high by the same share.

## The canary figure and the seed

Read this before quoting "5 of 12".

- **Across seeds 1 to 50 the canary sampled 0 to 5 of the 12 serving calls, median 1, mean 1.2.**
  This is a replay of the run against its recorded answers, with no model call. Its limit: the
  answers to the sampled calls use the true date, because the run did not store the model's answer
  to a canary sample. Every other answer in the replay is the one the model gave.
- **The measured run used seed 7 and sampled 5 of 12.** That is the highest count of the fifty
  seeds and the only 5. At the default canary rate of 0.1 the chance of 5 or more samples in 12
  calls is 0.4%; the most likely counts are 1 (38%) and 0 (28%).
- The harness has one seed, 7 by default. It fixes the order of the dates and seeds Python's
  standard random generator, which the library's canary draws from. Seed 7 was the default before
  the run with the real model and was not changed for it. The same seed gave the same 5 of 12 in
  runs with a stand-in model two days earlier, because the draws depend on the seed and not on the
  model. So the 5 was known before the live run and is not a result of it. There is no version
  history of the harness from before the run, so this rests on the author's file dates and cannot
  be checked from this folder.
- The injected disagreement was caught and the route demoted with every one of the 50 seeds, 1 to
  42 serving calls after the injection, median 7. With seed 7 it was call 10. Being caught is
  certain by construction: the harness repeats the wrong answer, up to 400 times, until the canary
  samples it. Only the delay varies. A single wrong answer is checked one time in ten.

The table for all 50 seeds is printed by the replay below.

## What each file is

| File | What it is |
|---|---|
| `evidence.json` | The run's record as the harness wrote it: every phase, the stage changes, tokens and cost per call, the function the model wrote. `run.seed` is 7. One local folder path was removed, see "What was changed". |
| `EVIDENCE-REPORT.md` | The same record as text, written by the harness at the end of the run. |
| `corpus/normalise_date.jsonl` | The recorded calls: input and the model's answer. 25 rows. Timestamps are local time, five hours behind UTC. |
| `shadow.jsonl` | The library's comparison rows: 20 shadow matches, the one `canary_diff` row from the injected wrong answer, and the 3 calls after the demotion. |
| `serving.jsonl` | The 5 `canary_match` rows written while the function was serving. |
| `serving-calls.jsonl` | One row per call through `serve()`: who answered (model or function), latency and tokens. 70 rows. |
| `state.json` | The route's stage and its history of stage changes, written by the library. |
| `state-candidates.jsonl`, `state-generated/normalise_date/0001-registered.py` | The function the model wrote, as the library stored it. |
| `live_proof_1a107e2.py.txt` | The harness the run used, for library commit `1a107e2`. It cannot run against this repository, whose storage layout is newer. Kept as the record of what ran, as text and not as a Python module. See "The two historical scripts end in `.py.txt`". |
| `live_proof_signin.py.txt` | The small runner that made the run: it imports the harness and sends each model call through `claude -p`. Running it calls a real model and costs money. Kept as text for the same reason. |
| `live_proof_c29bd62.py` | **ADDED AFTER THE RUN, not the original harness.** `live_proof_1a107e2.py.txt` ported to the storage layout of version 0.1.0 so the replay works against this repository. The `c29bd62` in its name is the development commit the port was tested on; that id is not in this repository either. See "The two files added after the run". |
| `replay_recorded.py` | **ADDED AFTER THE RUN, not the original harness.** Written on 2026-12-26. Replays the run with the recorded model answers in place of the model. See "The two files added after the run". |

The run's console output was not saved. It was three lines: the verdict, the call count with the
reported cost, and the output folder. The verdict and the counts are in `evidence.json`.

## The two files added after the run

Neither file existed when the run was made. Both say so in a header comment.

`live_proof_c29bd62.py` differs from `live_proof_1a107e2.py.txt` in four places and nowhere else:

1. Storage. The library moved from separate files (`state.json`, `shadow.jsonl`, `serving.jsonl`,
   `serving-calls.jsonl`, `corpus/`) to one SQLite store, `state.db`. Every library call that took
   those paths now takes `state_path` only. `CorpusRecorder` and `call_ledger_path` are gone from
   the imports and `read_corpus` is added. The route history is read through
   `ai_crystallization.state.StateStore`, not from `state.json`. The report's last line names
   `state.db`.
2. Background canary. The library now compares canary samples on a background thread, so the
   harness calls `wait_for_comparisons()` after each `serve()`, and raises a budget stop again if
   one happened on that thread.
3. A start-up check, `check_library()`, prints the library commit and stops if the library does
   not have the interface the file needs.
4. The module docstring describes the above.

The 66 dates, the seed and its use, the route, the phases and their call counts, the budget guard,
the stand-in model, the injected fault, the verdicts and the `evidence.json` fields are the same.
`diff live_proof_1a107e2.py.txt live_proof_c29bd62.py` shows all of it.

`replay_recorded.py` is not a harness. It loads a harness file and calls its `run()` unchanged.
What it does differently from the measured run:

1. The model is replaced by the run's record: the recorded answer per date, and the recorded
   function for the one request to write a function.
2. Sampled answers use the true date, because the run did not store the model's answer to a
   canary sample. They are counted per seed in the column "stand-ins".
3. By default the dates keep the order of the run (seed 7) and each seed only seeds the canary's
   random generator. The harness itself uses one seed for both; `--vary both` does that.

## The two historical scripts end in `.py.txt`

`live_proof_1a107e2.py.txt` and `live_proof_signin.py.txt` are the two scripts that made the run.
They are kept as text and not as Python modules, because neither can be imported against version
0.1.0:

- The harness imports `call_ledger_path` from the library. Commit `1a107e2` had it, version
  0.1.0 does not, so the import stops with an ImportError.
- The runner imports the harness, so it fails the same way. It also has no
  `if __name__ == "__main__":` guard, so at commit `1a107e2` importing it starts a run that
  calls a real model.

Under names ending in `.py`, every tool that imports the modules of this repository would hit
that error, and so would a reader who runs them here.

Only the two names changed. Each file is byte for byte the file that was called
`live_proof_1a107e2.py` and `live_proof_signin.py`. The other files in this folder were not
edited for the new names, so these places still say `live_proof_1a107e2.py` and mean
`live_proof_1a107e2.py.txt`:

- the runner's own import line, `import live_proof_1a107e2 as lp`, and its first docstring line;
- the header comments and the docstring of `live_proof_c29bd62.py`, its constant `OLD_HARNESS`,
  and the message it prints when the library is too old ("for commit 1a107e2 run
  live_proof_1a107e2.py"). The constant is used in that message only; no file is opened by that
  name;
- the header comment and the usage line in the docstring of `replay_recorded.py`
  (`--harness live_proof_1a107e2.py`).

To run the two scripts you need library commit `1a107e2`, which is not in this repository, so
most readers cannot. With that commit checked out and installed, give both files back their
`.py` names, in one folder, because the runner imports the harness by name:

```bash
cp live_proof_1a107e2.py.txt live_proof_1a107e2.py
cp live_proof_signin.py.txt live_proof_signin.py
python live_proof_1a107e2.py --fake --out /tmp/live-proof-1a107e2-fake
python live_proof_signin.py
```

The third line is free: the harness with its hand-written stand-in for the model. The fourth
line calls a real model and costs money. `replay_recorded.py` also needs the `.py` name for
`--harness`: it loads the harness by path, and Python loads source only from a name that ends in
`.py`. Given the `.py.txt` name it stops with an AttributeError before anything runs. The replay
below uses `live_proof_c29bd62.py` and is not affected.

## Replay it free

No key, no network after the install, no model call. With Python 3.12 or newer, from a clone of
this repository, in its top folder:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python evidence/replay_recorded.py --harness evidence/live_proof_c29bd62.py --run evidence --seeds 7
```

Expected last lines:

```
| 7 | 5 / 12 | yes | 10 | 25, 45, 67 | 5 |

seeds 7 to 7, vary canary: canary samples per 12 serving calls: min 5, max 5, median 5, mean 5.00
disagreement caught in 1 of 1 seeds; forced calls until caught: min 10, max 10, median 10
```

The harness first prints a commit id and a warning that the pair was not tested. Both are
expected. The id printed is that of your clone, because the `.venv` folder sits inside it; outside
a git clone it is "unknown". The warning names `c29bd62`, the development commit the port was
tested on, which is not in this repository. You do not need to check out any commit: if the
harness stops and tells you to check one out, the library has changed since version 0.1.0, so
use the 0.1.0 release of this repository.

The seed range, about four minutes:

```bash
.venv/bin/python evidence/replay_recorded.py --harness evidence/live_proof_c29bd62.py --run evidence --seeds 1-50
```

Expected last lines:

```
seeds 1 to 50, vary canary: canary samples per 12 serving calls: min 0, max 5, median 1.0, mean 1.22
disagreement caught in 50 of 50 seeds; forced calls until caught: min 1, max 42, median 7.0
```

What the replay does: the harness runs unchanged and the library does all its own work (recording,
the offline check, shadow comparison, promotion, canary, demotion), at `error_limit=0`, the rule of
the day of the run. Only the model is replaced:
a date question gets the answer the model gave in the run, and the request for a function gets the
function the model wrote in the run. By default the dates keep the order of the run and each seed
only changes the canary's draws. Add `--vary both` for what the harness's own `--seed` does, which
also reorders the dates; that is a simulation on the recorded answers, not a replay.

One limit: at commit `1a107e2` the library's canary rows did not store the input or the model's
answer (version 0.1.0 stores both), so the answers to the canary's samples during serving are not
in the record. The replay uses the true date for them and counts them in the last column
("stand-ins"). For seed 7 the record does show that all 5 sampled answers agreed with the function
(`serving.jsonl`), and the function's answers were the true dates.

The harness also has its own free mode, with a hand-written stand-in for the model:

```bash
.venv/bin/python evidence/live_proof_c29bd62.py --fake --out /tmp/live-proof-fake
```

It ends with `PROVEN: ...` and `model calls 55`. It does not use the recorded answers.

## What was changed before publishing

- `evidence.json` and `EVIDENCE-REPORT.md`: one absolute folder path on the author's machine was
  cut down to the relative path `state-generated/normalise_date/0001-registered.py`. Nothing else
  in the record was touched.
- `live_proof_1a107e2.py.txt` and `live_proof_c29bd62.py`: four comment and docstring lines that
  named internal notes now name this README and these files. No code line was changed.
- `live_proof_c29bd62.py`, on 2026-12-26: the header comment and one docstring paragraph were
  reworded to say that `c29bd62` and `1a107e2` are not in this repository and that no commit has
  to be checked out. No code line was changed, so the messages the file prints still name
  `c29bd62`.
- `live_proof_signin.py.txt`: the import names the harness file in this folder
  (`import live_proof_1a107e2 as lp`; it was `import live_proof as lp`, the harness's file name
  on the day of the run), and the first docstring line names the same file.
- `live_proof_1a107e2.py.txt` and `live_proof_signin.py.txt`, on 2026-12-26: the two file
  names got the ending `.txt`. They were `live_proof_1a107e2.py` and `live_proof_signin.py`. No
  byte inside either file was changed. See "The two historical scripts end in `.py.txt`".

## What this does not show

- One run, one easy task. A date is exactly what a function does well.
- The model was reached through a command line client, not the library's provider client.
- Across seeds 1 to 50 the canary samples 0 to 5 of 12 calls, median 1. The run's 5 of 12 comes
  from seed 7 and is not typical. Expect about 1 in 10.
- No saving in time or money has been measured on real traffic.
