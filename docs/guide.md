# Guide

This page explains how to install, use and operate ai-crystallization, one topic per section.

## Install

You need Python 3.12 or newer. With a virtual environment active, install the library from PyPI:

```bash
pip install ai-crystallization
```

This installs the library and `pydantic`, which is all the quick start needs.

To install from the source on GitHub instead:

```bash
pip install "git+https://github.com/pyultrasync/ai-crystallization"
```

## Which model answers

The quick start calls no model. With only a key, the built-in model is Anthropic's, and its id is
`claude-sonnet-5`. That id is the library's own default, the constant `DEFAULT_MODEL`, so a later
release may name a newer one: the second line below prints what your install uses. To choose the
model yourself, set `ANTHROPIC_MODEL`, or pass `model` to `configured_model()`.

```bash
pip install "ai-crystallization[anthropic]"
python -c "import ai_crystallization; print(ai_crystallization.DEFAULT_MODEL)"
export ANTHROPIC_API_KEY=your-key
export ANTHROPIC_MODEL=another-model-id
```

[Use a built-in model](#use-a-built-in-model) shows the call, and an OpenAI-compatible endpoint
that needs no extra.

## Version and stable names

Version 0.3.0. The library is young, and the API will change before 1.0.

Until 1.0 these keep working across releases: the `crystallize` decorator and its parameters,
`serve()`, `CrystalRegistry`, `Route`, `Crystal` and `CrystalMiss`, and the command names.

Everything else, including the other exported names and the table layout inside `state.db`, may
change in a minor release, and the changelog says when it does.

## Quick start

This example needs no model, no key and no network. `stand_in_model` takes the place of a real
model: it works out its answer from the text it is given. Save the example as `quick_start.py` and
run `python quick_start.py`.

```python
import random
import tempfile
from pathlib import Path

from ai_crystallization import (
    CrystalRegistry,
    StageChange,
    crystallization_report,
    crystallize,
    read_ledger,
    wait_for_comparisons,
)


def stand_in_model(prompt: str) -> str:
    """Takes the place of a real model: reads the prompt and picks a team."""
    return "billing" if "invoice" in prompt.lower() else "support"


def show(change: StageChange) -> None:
    print(f"{change.from_stage} -> {change.to_stage}")


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)

    @crystallize(
        crystals=CrystalRegistry(),
        root=root,
        name="triage",
        on_stage_change=show,
        # Small values and fixed draws, for this demonstration only. Keep the defaults in real use.
        min_rows=6,
        min_window=4,
        canary_rate=0.5,
        canary_rng=random.Random(7).random,
    )
    def triage(ticket: str) -> str:
        """Name the team that should answer the ticket."""
        return stand_in_model(ticket)

    for _ in range(8):
        for ticket in ("My invoice is wrong", "The app does not start"):
            triage(ticket)

    wait_for_comparisons()  # the canary runs in the background
    [route] = crystallization_report(state_path=root / "state.db")
    checks = read_ledger(root / "state.db", "serving")

print(f"stage: {route.stage.value}")
print(f"answered by the function: {route.model_calls}, by the crystal: {route.crystal_calls}")
print(f"compared by the canary: {len(checks)}, outcomes: {sorted({c.outcome for c in checks})}")
```

It prints:

```text
recorded -> scouted
scouted -> built
built -> shadowing
shadowing -> serving
stage: serving
answered by the function: 10, by the crystal: 6
compared by the canary: 4, outcomes: ['canary_match']
```

The example keeps its store in a temporary folder, which is deleted at the end. In your application
give `root` a folder that stays: the store is the file `state.db` there, and a restarted application
continues from it.

The function answered the first 10 calls while a candidate was built and compared with it. The
candidate, now called the *crystal*, answered the next 6, and the *canary* checked 4 of those
against the function. Here the crystal is a lookup table of answers the library has seen, so it
answers only inputs recorded at least three times with the same answer and no other.
For inputs that do not repeat, you write the rule or have a model
write a function, and it too has to match your function first: see [How it works](#how-it-works).

## What is sent to a model

Generating a candidate is the one step that sends your recorded data to a model. It happens only
when you call `generate_candidate()` or run `python -m ai_crystallization` yourself, never while you
serve.

It makes up to 5 writing calls by default. Each sends:

- the route's name;
- your function's instructions;
- its input and output schemas;
- up to 30 recorded inputs with their answers, as stored, so after your redaction function if you
  set one.

They go to the model you pass as `model`, or otherwise to the configured provider, which is
Anthropic by default. To keep them on your own machine, pass a local model, as shown under
[Use a built-in model](#use-a-built-in-model).

## What the library builds by itself

By itself, with only `@crystallize` or `serve()`, the library builds one thing: a checked lookup
table that answers inputs it has already recorded, which is close to a cache.

What it adds to a cache is the checking. Code answers only after its answers matched your function's
on real calls. Every call is logged with who answered it, and about 1 code answer in 10 is still
compared with your function. One disagreement there drops that input from the table, or takes a rule
you registered out of service, with no step from you.

One command, `demote`, hands the job back to your function at once, until you promote its code by
hand, and `retire` does so for good. Answers already given stay given.

Code that answers an input it has never seen comes only from a step you take yourself:

- you write a rule and register it; or
- you call `generate_candidate()`, which is the one step that asks a model to write a function. It
  never runs unless you call it.

On a route that has both, the table answers first. A function a model wrote answers what the table
declines once it has passed a look of its own, and your function or model answers the rest.

A rule you register replaces the table of recorded inputs: an input that rule declines goes to your
function or model, even when its answer is on record.

## How it works

You decorate a function that calls a model. At first the function answers every call and the
library records the answers. From the record it builds a *candidate*: plain code that gives the
same answers. The candidate is compared with your function on real calls, and only after enough
agreement does it answer by itself. About 1 answer in 10 is still checked against your function,
and one disagreement hands the route back to your function; for a function a model wrote it is the
second in its last 20 comparisons. A table built from the record comes back without that input once
the new table has earned its own window.

A *route* is one decorated function, stored under its name. It goes through these stages:

| Stage | Who answers | What happens |
| --- | --- | --- |
| `recorded` | your function | inputs and answers are recorded |
| `scouted`, `built` | your function | the record is regular enough, and a candidate is built from it |
| `shadowing` | your function | the candidate runs beside it and the answers are compared; inputs a built candidate does not cover are recorded |
| `serving` | the candidate, now called the *crystal* | a sample of its answers, the *canary*, is compared with your function |
| `retired` | your function | answers are no longer recorded or compared; no route gets here by itself |

A candidate built from the record keeps learning. An input that no code answers goes to your
function and is recorded. Once such an input has three identical recorded answers and no different
one, the library builds a new candidate that covers it too. The new one is compared like the first,
and meanwhile a crystal that is already serving keeps answering. This needs no command and no extra
model call.

A candidate comes from one of three places:

- The library builds a lookup table from the record when inputs repeat, as in the quick start. It
  answers only inputs with at least three identical recorded answers and no different one; every
  other input goes to an accepted function a model wrote, if the route has one, and otherwise to
  your function. The canary still compares about 1 in 10 of the table's answers.
- You write the rule yourself: see [Bring your own candidate](#bring-your-own-candidate).
- A model writes a function when inputs rarely repeat. That is one command, which you start and
  which spends model quota: see [Let a model write the candidate](#let-a-model-write-the-candidate).

Whichever it is, it answers only after its own window of matching comparisons: one for the library's
own lookup table on a route that does not redact, 20 for any other, unless you set `min_window`. A
function a model wrote has to pass one of the looks of `error_limit` instead: see
[Let a model write the candidate](#let-a-model-write-the-candidate).

### After you change the prompt or the model

**A change in behaviour can take many calls to notice.** After you change the prompt or the model,
the crystal keeps giving the old answer for an input until the canary samples that input and finds
the difference. One catch drops that one input only: the route goes back to serving with the rest,
and each of those waits for its own catch. The
outdated answers given meanwhile have already gone to callers.

**If you know that your instructions or model have changed, give the route a new name.** Set `name`
in `@crystallize`, or `key` in the `Route` you pass to `serve()`, to one this store has not used
before. This stops every earlier answer at once: nothing recorded or built under the old name is
used, and your function answers until the new route has earned its own code.

## Set it up with your AI coding agent

**Copy this prompt, paste it into your agent, and it does the setup.** It finds one suitable call in
your project, shows you what it would change, and waits for your yes.

```text
Set up ai-crystallization in this project. Read this skill file and follow it:
https://raw.githubusercontent.com/pyultrasync/ai-crystallization/main/.claude/skills/ai-crystallization/SKILL.md
If you cannot read it, stop.

1. Check that Python is 3.12 or later.
2. Find ONE function that makes a repeated model call for a typed answer.
3. Show me the function, where its inputs and answers would be stored, and how the redact hook
   leaves sensitive values out. Install and change nothing before my yes.
4. Install the library, wrap that function and run the project's tests.
5. Report what changed, how to see progress and how to undo it.

Rules: one call, no more. No new model spend. Never enter a key. Never move a route to serving by
hand. If nothing fits, say so and change nothing.
```

Works with Claude Code, GitHub Copilot, Cursor, or any agent that can run commands and edit files. A
plain chat window can only give instructions. Prefer to do it yourself? Go to [Install](#install).

To keep the skill in your own project, copy
[`.claude/skills/ai-crystallization/SKILL.md`](../.claude/skills/ai-crystallization/SKILL.md)
to the same path there: Claude Code and GitHub Copilot both read project skills from
`.claude/skills`. For Copilot alone, `.github/skills/ai-crystallization/SKILL.md` works as well.

## Commands

| Command | What it does | More |
| --- | --- | --- |
| `status` | prints the stage of each route and every stage change that led to it | [Read the report](#read-the-report) |
| `scout` | says whether the recorded calls are regular enough to build a candidate | [Read the report](#read-the-report) |
| `report` | prints a table with who answered and the share of matches, per route | [Read the report](#read-the-report) |
| `build` | makes a candidate from the recorded calls of a `scouted` route | [Move a route by hand](#move-a-route-by-hand) |
| `promote` | moves a route from `shadowing` to `serving` | [Move a route by hand](#move-a-route-by-hand) |
| `demote` | moves a route from `serving` back to `shadowing` and holds it there | [Move a route by hand](#move-a-route-by-hand) |
| `retire` | moves a route from `serving` to `retired`, which is final | [Move a route by hand](#move-a-route-by-hand) |
| `loop` | takes example inputs through every stage with a real model, and spends money | [Run the whole loop once](#run-the-whole-loop-once) |

A separate command, `python -m ai_crystallization`, asks a model to write a candidate: see
[Let a model write the candidate](#let-a-model-write-the-candidate).

## Use a built-in model

`serve()` does the same for a route with explicit `pydantic` schemas. It asks a model with the
route's instructions and checks the reply against the output schema; pass `live`, a function of your
own, to answer without a built-in model. The default model is Anthropic's: install the extra with
`pip install "ai-crystallization[anthropic]"` and set `ANTHROPIC_API_KEY`. An OpenAI-compatible chat
endpoint needs no extra:

```python
# Needs a real model provider.
from pathlib import Path

from pydantic import BaseModel

from ai_crystallization import CrystalRegistry, Route, configured_model, serve


class Ticket(BaseModel):
    text: str


class Team(BaseModel):
    team: str


answer = serve(
    Route("triage", Ticket, Team, "Name the team that should answer the ticket."),
    Ticket(text="My invoice is wrong"),
    state_path=Path("state.db"),  # written in the current folder
    crystals=CrystalRegistry(),
    model=configured_model(
        "openai-compatible", model="llama3.2", base_url="http://localhost:11434/v1"
    ),
)
print(answer)
```

To choose by environment instead, set `AI_CRYSTALLIZATION_PROVIDER=openai-compatible` with
`OPENAI_MODEL`, `OPENAI_BASE_URL` and, if the endpoint needs one, `OPENAI_API_KEY`. A choice in code
wins. If you pass `base_url` in code, pass `api_key` too: the key from the environment is sent only
to the endpoint from the environment. A timeout, a lost connection or an overloaded provider is
tried 3 times in all; then the call raises `ModelCallFailed`.

## The canary runs in the background

A sampled call returns the crystal's answer at once, and your function then runs on a background
thread. When the answers disagree, the route goes back to `shadowing` as that run ends, unless
`error_limit` still allows the difference, so the crystal may answer a few more calls first.

- Call `wait_for_comparisons()` before your program stops, and before you read the result of a
  comparison.
- Your function must be able to run on another thread, beside other calls. It gets a copy of its
  arguments, as they were at the call.
- An `async def` function runs there on an event loop of its own. Open its client inside the
  function, and do not share one that is bound to your application's loop.
- A comparison that fails is logged, and the route stays as it is.

## Bring your own candidate

The candidate built from the record answers only inputs recorded at least three times with the same
answer and no other. If you know the rule, write it
yourself. Raise `CrystalMiss` for an input the rule does not cover, and your function answers it.

```python
import tempfile
from pathlib import Path

from ai_crystallization import (
    Crystal,
    CrystalMiss,
    CrystalRegistry,
    crystallize,
    read_calls,
    wait_for_comparisons,
)


def size_rule(payload) -> str:
    if payload.grams < 0:
        raise CrystalMiss("a weight below zero")
    return "small" if payload.grams < 500 else "large"


crystals = CrystalRegistry()
crystals.register(Crystal(route_key="parcel-size", impl=size_rule))

with tempfile.TemporaryDirectory() as folder:
    # min_window is small for this demonstration only.
    @crystallize(crystals=crystals, root=Path(folder), name="parcel-size", min_window=2)
    def parcel_size(grams: int) -> str:
        if grams < 0:
            return "unknown"
        return "small" if grams < 500 else "large"  # your model call goes here

    for grams in (100, 700, 300, 900, -1):
        print(grams, parcel_size(grams))

    wait_for_comparisons()  # before the folder is deleted
    print([call.source for call in read_calls(Path(folder) / "state.db")])
```

The last line shows who answered each call: `model` means your function.

A candidate with no stable identity, such as a function that captures a dictionary or a list, can
never answer, because a promotion belongs to one exact candidate and this one cannot be recognised
as the one that earned it.

## Settings

`@crystallize` and `serve()` take the same settings:

| Setting | Default | Meaning |
| --- | --- | --- |
| `min_rows` | 20 | recorded calls needed before a candidate is built; one input must also have three identical answers, and on a route that redacts, no repeated input may have two answers; on any other route the calls of such an input do not count |
| `min_window` | 1 or 20 | matching comparisons needed before a candidate answers: 1 for the library's own lookup table on a route that does not redact, 20 for a candidate that can answer inputs that were not recorded and for any candidate of a route that redacts; a value you set always applies, except to a function a model wrote with `error_limit` above 0 |
| `error_limit` | 0.05 | the limit a function a model wrote is tested against, as the share of its answers that differ from yours: 0, or from 0.005 to 0.3; at 0 it needs `min_window` matches and one difference stops it; see [Let a model write the candidate](#let-a-model-write-the-candidate) |
| `canary_rate` | 0.1 | share of crystal answers also compared with your function; above 0, at most 1 |
| `canary_rng` | `random.random` | the draw behind that share, for repeatable tests |
| `auto_advance` | `True` | `False` stops every automatic stage change except the canary's step back |
| `on_stage_change` | `None` | a function called with a `StageChange` after each stage change; see "Stage changes" |

Settings passed in code are not stored, so pass the same ones on every start. The command line does
not know them: `scout` judges with the default `min_rows` and `promote` with the default
`min_window` and `error_limit`.

## Stage changes

The function you pass as `on_stage_change` gets one `StageChange` for each change:

| Field | Meaning |
| --- | --- |
| `route_key` | the route that changed |
| `from_stage` | the stage it left |
| `to_stage` | the stage it entered |
| `evidence` | the recorded reason as free text, for people to read; may be empty |
| `ts` | the recorded time as text; empty if a change made by hand gave none |
| `cause` | why it changed, as a `StageCause`; use this in code |

| Cause | Why the route changed its stage |
| --- | --- |
| `advancement` | the recorded evidence allowed the next stage |
| `replacement` | a newer candidate took over from the one that was serving |
| `canary_diff` | your function or model gave another answer than the crystal |
| `redaction` | redaction changed an answer, so the route went back to your function or model |
| `unloadable` | the candidate that was serving could not be loaded |
| `manual` | someone moved the route by hand, with a command or a direct call |
| `unrecorded` | the change was stored by a version that recorded no cause |

In code, a member of `StageCause` is the value in capitals, such as `StageCause.CANARY_DIFF`. A
replacement reports two changes, `serving` to `shadowing` and back, both with cause `replacement`; a
crystal answers all along. To be alerted only when the canary found a different answer:

```python
from ai_crystallization import StageCause, StageChange


def alert(text: str) -> None:
    print(text)  # your pager or chat message goes here


def watch(change: StageChange) -> None:
    if change.cause is StageCause.CANARY_DIFF:
        alert(change.route_key)
```

Pass it as `on_stage_change=watch`. For a canary demotion it runs on the canary's background thread.
Each change is also logged by the logger `ai_crystallization.announcements`, whose record has the
attribute `cause`: at WARNING when the cause is `canary_diff`, at INFO otherwise.

## Keep sensitive values out of the store

Pass a function as `redact` to `@crystallize`, or as the last field of `Route` for `serve()`. It gets
a copy of each input and of each answer and returns the redacted object, which must still fit the
schema:

```python
import tempfile
from pathlib import Path

from ai_crystallization import CrystalRegistry, crystallize, read_corpus


def hide_email(value):
    if hasattr(value, "email"):  # the input; the answer has the one attribute `result`
        value.email = "hidden"
    return value


with tempfile.TemporaryDirectory() as folder:

    @crystallize(crystals=CrystalRegistry(), root=Path(folder), name="triage", redact=hide_email)
    def triage(email: str, ticket: str) -> str:
        return "billing" if "invoice" in ticket else "support"  # your model call goes here

    triage("amy@example.com", "My invoice is wrong")
    for row in read_corpus("triage:redacted", Path(folder) / "state.db"):
        print(row.input_json)  # {"email":"hidden","ticket":"My invoice is wrong"}
```

- Stored rows, log lines, the candidate and the model that writes one see only the redacted values.
  Your function or model still gets the original input, and the caller the original answer.
  An answer that repeats a sensitive value is stored with it unless your function redacts that too.
- If redaction changes an answer, the route stays with your function or model for good. One redacted
  row marks this, and no further inputs or answers are recorded.
- If the redaction function raises, or its result does not fit the schema, the caller gets the
  answer of your function or model, and that input and answer are not stored.
- The route is stored under its name plus `:redacted` and starts over there, also if it was retired.
  Commands and reports use that name. With `serve()`, register your own candidate with
  `route_key=route.key`; with `@crystallize`, under the plain name. Old rows stay in the store but
  are not used.
- Rows made by an earlier version of your redaction function are still used. Choose a new name after
  making it stricter.

## Read the report

`crystallization_report()` returns one row per route with its stage, who answered and the share of
matches. A stored row that cannot be read is logged, skipped and counted in `unreadable_rows`.
`render_report()` turns the rows into a text table. To add an estimate of the tokens the crystal's
answers did not use, call `report_usage()` with the token counts inside your function, after each
model call. The estimate does not subtract the canary's background calls to your function, so it
is not a saving.

`route_status()` returns the stage of each route and every stage change that led to it. Once the
model was asked to write a rule, it also counts those writing calls, rewrites and failed calls
included, beside the calls your function or model answered. For a route recorded before writing calls
were counted, it says that earlier ones are unknown. It also says when the newest written rule can no
longer come on, and suggests a new one only while the route has writing tries left. `status` prints
this as `the newest written rule can no longer come on`, followed by
`generate_candidate() can write a new one`.

The installed command prints the same from a terminal. These three only read the store, and call no
model:

```bash
ai-crystallization status
ai-crystallization scout triage
ai-crystallization report --state path/to/root
```

`status` prints what `route_status()` returns, `scout` says whether the recorded calls are regular
enough to build a candidate, and `report` prints the table of `render_report()`. On a route that does
not redact, `scout` judges and counts only the calls of inputs without two different answers; the
determinism it prints is that of the whole record. Each command takes one route name, or none for
every route. `--state` is the store file or the `root` folder that holds it;
without it the command reads `state.db` in the current folder.

## Move a route by hand

A route advances by itself; each of these commands makes one move by hand:

```bash
ai-crystallization build myapp.labels:label --state path/to/root
ai-crystallization promote triage
ai-crystallization demote triage
ai-crystallization retire triage
```

- `build` makes a candidate from the recorded calls and moves a `scouted` route to `built`. It needs
  the input and output schemas, so it takes your decorated function or `Route` as `module:NAME` and
  imports that module.
- `promote` moves a route from `shadowing` to `serving`. It needs a window without a
  disagreement: 1 match for a table built from the record on a route that does not redact, and 20 for
  any other candidate or a route that redacts. A function a model wrote must pass a look of the
  default `error_limit` instead, unless its route is served at limit 0.
- `demote` moves a route from `serving` back to `shadowing`. It stays there, whatever candidate it
  gets, until you promote it by hand; `status` shows it as `held by hand`. Direct calls in code hold
  and release a route in the same way. A step back that the library makes itself does not hold it.
- `retire` moves a route from `serving` to `retired`, which is final.

No model is called. A refused move prints the reason, exits with 1 and changes nothing; it cannot be
forced.

A running application reads the stage on every call, so it follows a move at once. It loads a new
candidate only when it holds none for the route; otherwise restart it after `build`.

## Let a model write the candidate

When inputs rarely repeat, `generate_candidate()` asks the configured model for a function that
covers the rule behind the recorded calls. Pass it your decorated function, or name the function on
the command line:

```bash
python -m ai_crystallization myapp.labels:label
```

This spends model quota and sends recorded inputs and answers to that model. The function is kept
only if it reproduces the recorded calls, with differences allowed up to `error_limit` in the inputs
the model was not shown, and it is then compared with your function on real calls before it answers
any. It may use only a short list of Python features, but this is not a sandbox: read the stored
source before you restart your application.

One `generate_candidate()` call, or one run of the command, can make up to 5 writing calls by
default. When a function fails the check against the record, the model is asked again and is shown
first the recorded inputs that function got wrong, except those held back to test it on. It stops at
the first function that passes. To make a single writing call, set the cap to 1 with `max_tries=1`
or `--max-tries 1`; it cannot be set above 5.

A written function that differs from yours too often, or fails in a comparison, can no longer come
on. Call `generate_candidate()` or run the command again, and the model writes a new one. It is
shown first the inputs the old function got wrong, the newest that fit, each with your function's
answer. The new function's evidence starts at its registration: no comparison of the old one counts
for it. A function that can still come on, or that was switched off after it came on, is not written
again.

A route has at most 5 writing tries in all, over every call and every restart. Each time the model
is asked to write is one try, the first writing and a failed call included. Once the tries are
spent, `generate_candidate()` returns `tries_spent` without asking the model, and your function or
model keeps answering what the table does not. The route gets 5 new tries once a function a model
wrote comes on. Writing never starts while you serve: only `generate_candidate()` or the command
starts it.

The table and the written function serve side by side: the table answers first, the written function
answers what the table declines once it has passed a look of its own, and your function or model
answers the rest. On a route that redacts, only one of the two serves: the written function replaces
the table once it has passed a look of its own.

The limit on a function a model wrote is 5% by default (`error_limit`), proven at 95%: if every
function written for a route differs from yours in 5% or more of its answers, one of them comes on
in fewer than 5 of 100 cases. That chance covers all 5 writing tries of a route together, until a
function comes on. From then on the route has 5 new tries and the chance counts anew, as it does
for a function that was switched off and is compared again. About 20 wrong answers can still leave
before a function that turned bad is off. The limit does not say how many answers are wrong: the
comparison is with your function, not with the truth, and once the function answers, only a sample
is compared.

By default it comes on after 101 comparisons without a difference, 160 with at most 1, 286 with at
most 3 or 429 with at most 6, and goes off at the second difference in its last 20. Set another
limit with `@crystallize(..., error_limit=0.02)` or `serve(..., error_limit=0.02)`: 0, or from 0.005
to 0.3. `error_limit=0` is the strict behaviour: the function needs 20 matches, and one difference
stops it for good. The limit covers only functions a model wrote. For the table and for a rule you
register, the canary still compares about 1 in 10 answers, and one difference drops that input from
the table or takes your rule out of service.

## Run the whole loop once

This command takes example inputs through every stage with a real model, and writes a report of what
happened:

```bash
ai-crystallization loop inputs.json --report loop-report.md --max-calls 60 --spend
```

It spends your money and sends the inputs to the configured model. Without `--spend` nothing is
called. It never makes more than `--max-calls` calls (60 by default), retries included, and it needs
at least 41 to finish. Without an inputs file it uses a small sample. An inputs file looks like this:

```text
{"task": "Answer exactly billing or support.", "inputs": ["My invoice is wrong", "It crashes"]}
```

The run uses the default settings, except `error_limit=0`. At the end it forces one demotion, with an
answer that is wrong on purpose. The report is also written when the run stops early or nothing is
promoted. It gives the number of writing calls beside the other model calls. The store is a temporary
folder, so your own routes are not read or changed. In code, call `run_loop()`.

## Work on the project

```bash
uv sync
uv run pytest -q
```

The tests use no network and no key. They also run the Python examples in this guide.
