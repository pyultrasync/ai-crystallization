<p align="center">
  <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/logo.png" width="128" height="128" alt="ai-crystallization logo">
</p>

<h1 align="center">ai-crystallization</h1>

<p align="center">
  <strong>Turn a repeated LLM call into plain code, but only once it earns it.</strong>
</p>

<p align="center">
  Use the powerful models for hard work. Let plain code handle the small, repeated jobs.
</p>

<p align="center">
  <a href="https://github.com/pyultrasync/ai-crystallization/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
</p>

<p align="center">
  <a href="#set-it-up-with-your-ai-coding-agent"><img src="https://img.shields.io/badge/Set_it_up_with_your_AI_agent-copy_one_prompt-f7600e?style=for-the-badge" alt="Set it up with your AI agent: copy one prompt"></a>
</p>

Many applications ask a language model the same kind of question again and again. This Python
library watches those calls and, when the answers prove regular, replaces the model with ordinary
code for the inputs that code covers. Everything else still goes to the model.

It is for developers who already have a Python function that calls a model for a typed answer:
pick a category, normalise a date, pull three fields out of a form. You add one decorator. There is
no agent framework, and the callers of your function do not change.

By itself, with only `@crystallize` or `serve()`, the library builds one thing: a checked lookup table that answers inputs it has already recorded, which is close to a cache. What it adds to a cache is the checking: code answers only after its answers matched your function's on real calls, every call is logged with who answered it, and about 1 code answer in 10 is still compared with your function. One disagreement there drops that input from the table, or takes a rule you registered out of service, with no step from you. One command, `demote`, hands the job back to your function at once, until you promote its code by hand, and `retire` does so for good. Answers already given stay given. Code that answers an input it has never seen comes only from a step you take yourself: you write a rule and register it, or you call `generate_candidate()`, which is the one step that asks a model to write a function, and it never runs unless you call it. On a route that has both, the table answers first, a function a model wrote answers what the table declines once it has passed a look of its own, and your function or model answers the rest. A rule you register replaces the table of recorded inputs: an input that rule declines goes to your function or model, even when its answer is on record.

It is meant for jobs where each input has one right answer that code can work out from the input itself, such as putting a date, an amount or a reference number into a fixed format. So far we have shown this on a small set of dates and on four small text jobs, mostly made-up text: see [Measured results](#measured-results). Labelling and routing jobs are a poor fit: in our tests the model often did not give the same answer twice, and where it did, the rules it wrote still differed from it too often to take over, so most calls stayed with your function or with the table of answers it had already given.

It suits a function that gives the same answer when an input repeats. It is not a way to save
model calls: a simple cache does that as well or better. See
[Why not just a cache?](#why-not-just-a-cache) and [Who it suits](#who-it-suits).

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
[`.claude/skills/ai-crystallization/SKILL.md`](https://github.com/pyultrasync/ai-crystallization/blob/main/.claude/skills/ai-crystallization/SKILL.md)
to the same path there: Claude Code and GitHub Copilot both read project skills from
`.claude/skills`. For Copilot alone, `.github/skills/ai-crystallization/SKILL.md` works as well.

## See it work

This is one route moving from the model to code. The [quick start](#quick-start) prints it, with no
model, no key and no network:

```text
recorded -> scouted
scouted -> built
built -> shadowing
shadowing -> serving
stage: serving
answered by the function: 10, by the crystal: 6
compared by the canary: 4, outcomes: ['canary_match']
```

The function answered the first 10 calls while a candidate was built and compared with it. The
candidate, now called the *crystal*, answered the next 6, and the *canary* checked 4 of those
against the function. Here the crystal is a lookup table of answers the library has seen, so it
answers only inputs recorded at least three times with the same answer and no other.
For inputs that do not repeat, you write the rule or have a model
write a function, and it too has to match your function first: see [How it works](#how-it-works).

<p align="center">
  <a href="#set-it-up-with-your-ai-coding-agent">Agent setup</a> |
  <a href="#install">Install</a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#how-it-works">How it works</a> |
  <a href="#why-not-just-a-cache">Why not just a cache?</a> |
  <a href="#who-it-suits">Who it suits</a> |
  <a href="#measured-results">Measured results</a> |
  <a href="#safety-guarantees">Safety guarantees</a> |
  <a href="#known-limits">Known limits</a>
</p>

Version 0.3.0. The library is young, and the API will change before 1.0. Until 1.0 these keep working across releases: the `crystallize` decorator and its parameters, `serve()`, `CrystalRegistry`, `Route`, `Crystal` and `CrystalMiss`, and the command names. Everything else, including the other exported names and the table layout inside `state.db`, may change in a minor release, and the changelog says when it does.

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

### Which model answers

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

Generating a candidate is the one step that sends your recorded data to a model. It happens only when you call `generate_candidate()` or run `python -m ai_crystallization` yourself, never while you serve. It makes up to 5 writing calls by default, and each sends the route's name, your function's instructions, its input and output schemas and up to 30 recorded inputs with their answers, as stored, so after your redaction function if you set one. They go to the model you pass as `model`, or otherwise to the configured provider, which is Anthropic by default. To keep them on your own machine, pass a local model, as shown under "Use a built-in model".

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/how-it-works-dark.svg">
    <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/how-it-works-light.svg" width="940" alt="Five stages in a row: recorded, scouted, built, shadowing, serving. Your function answers the caller in the first four. In serving, plain code answers and a sample of its answers is compared with your function. For a table, one canary disagreement sends the route back to shadowing.">
  </picture>
</p>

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

Whichever it is, it answers only after its own window of matching comparisons: one for the library's own lookup table on a route that does not redact, 20 for any other, unless you set `min_window`. A function a model wrote has to pass one of the looks of `error_limit` instead: see [Let a model write the candidate](#let-a-model-write-the-candidate).

## Why not just a cache?

If all you want is fewer model calls, use a cache. In the one trial that compared the two on a
steady job, run with version 0.1.0 of this library, a simple cache that waits for three identical
answers made slightly fewer model calls than this library, once the library's background check
calls are counted. When the instructions were then changed, the cache also let out fewer outdated
answers.

One trial, run on 27 December 2026 with version 0.1.0 and the default settings. The job: sort a
merchant name from 1,000 purchase-card rows of November 2026 into Airlines, Lodging or Other, with
`claude-haiku-5-5`. The model gave its first answer again on 555 of 556 exact repeats. Counted on
the last 600 rows. The canary's sample is random, so the library was replayed with 20 seeds. The
trial also tested a private prototype; the figures here are those of the released library, which
was its control. The model-call counts are from an independent recompute of the trial.

The saved answers behind these figures were recorded with the maintainer's own Claude Code instructions loaded. Those have nothing to do with the job, and answers recorded without them may differ.

| On the 600 counted calls | Cache after three identical answers | ai-crystallization 0.1.0 |
| --- | --- | --- |
| Answered by code | 253 | 271, in every seed |
| Code answers that differed from the model | 0 | 0 |
| Model calls, background check calls included | 347 | median 359, range 349 to 364 |

The library made more model calls than the cache in all 20 seeds. A cache after two identical
answers made 316, with no answer different from the model. The trial asked a model twice to write
a function for this job. The library's own check refused both: they answered 10 and 6 of 130
recorded inputs differently from the recorded model answer. So every code answer here came from
the lookup table, and no written function served.

The change test: the same job up to row 400, then 600 calls under new instructions (Travel or
Other). 78 of those 600 model answers were Travel, an answer that did not exist before.

| After the change | Cache after three identical answers | ai-crystallization 0.1.0 |
| --- | --- | --- |
| Outdated answers let out | 13 | 17 at the median seed, range 6 to 48 |
| Calls until the change was first noticed | never | median 146, range 43 to 473; never in 1 seed of 20 |

The library let out fewer outdated answers than the cache in 5 seeds of 20. A first catch did not
end them: it dropped one input, and the route went back to serving with the rest. A cache after
two identical answers let out 42. Limits: one city, one card programme, one month, one change, and
a replay of recorded model answers.

Data: District of Columbia open data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

What the library gives that a cache does not:

- **Code you can read and test.** A rule you write, or a function a model writes, is plain Python,
  and it answers only after it has matched your function. The candidate the library builds by
  itself is a lookup table, which is close to a cache.
- **A record.** The store keeps who answered each call, each comparison with its outcome, and each
  stage change with its cause. It does not keep the input of each call, or what code answered
  outside the sample, so it cannot list the outdated answers that went out.
- **A check that steps back.** About 1 code answer in 10 is compared with your function, and one
  disagreement hands the route back to your function with no human step; for a function a model wrote
  it is the second in its last 20 comparisons. A cache never checks.
- **An undo.** The `retire` command hands a serving route back to your function for good, and
  removing the decorator leaves your function and its callers as they were. The store, with the
  recorded inputs and answers, stays until you delete it.

None of these saves model calls, and none makes the model's answers better.

**The checks compare code with your function's own answers, not with the truth.** When the model is
wrong in the same way each time, code repeats the mistake and every check passes.

**A change in behaviour can take many calls to notice.** After you change the prompt or the model,
the crystal keeps giving the old answer for an input until the canary samples that input and finds
the difference. One catch drops that one input only: the route goes back to serving with the rest,
and each of those waits for its own catch. The second table above has the one measurement. The
outdated answers given meanwhile have already gone to callers.

**If you know that your instructions or model have changed, give the route a new name.** Set `name`
in `@crystallize`, or `key` in the `Route` you pass to `serve()`, to one this store has not used
before. This stops every earlier answer at once: nothing recorded or built under the old name is
used, and your function answers until the new route has earned its own code.

## Who it suits

The library is for functions that give the same answer when an input repeats. An input that has had
two different answers stays with your function for good, and the other inputs can still be served by
code. The library logs one warning per route and process when the record holds such an input, and
`report` counts them.

In the same trial a second job was unsteady: sort the merchant name into one of 13 category groups. The model gave its first answer again on 485 of 556 exact repeats (87.2%). Asked again with those instructions removed, the model gave two different answers for 21 of 150 repeated names from the November and October recordings (14%), against 24 of the same 150 before. An earlier trial ran the same job on October rows. A later recording ran the steady job, the unsteady job and the change test on 1,000 purchase-card rows of Oklahoma counties from 2023, where the model gave its first answer again on about 92% of exact repeats in the unsteady job.

Version 0.2.0 was replayed offline on the recorded model answers of these five jobs and of the steady job and the change test above, with 20 seeds and no model call. This is data the rule was chosen on or the fault was found on, not a new test. Counted on the rows after the first 400, at the seed with the median count of code answers. In a change test, an answer different from the model is an outdated one.

| Job | Cache after three identical answers: by code, different from the model | ai-crystallization 0.2.0: by code, different from the model |
| --- | --- | --- |
| November, steady, 600 calls | 253, 0 | 242, 0 |
| November, unsteady, 600 calls | 123, 3 | 112, 3 |
| November, change test, 600 calls | 227, 13 | 216, 11 |
| October, unsteady, 599 calls | 190, 11 | 152, 7 |
| Oklahoma, steady, 600 calls | 86, 0 | 79, 0 |
| Oklahoma, unsteady, 600 calls | 68, 2 | 62, 2 |
| Oklahoma, change test, 600 calls | 86, 0 | 79, 0 |

In every job and seed, code gave no more answers different from the model than the cache, and it answered no more calls. With exact inputs the library comes close to a cautious cache and does not beat it. The recorded answers are not published, so this replay cannot be repeated from the repository.

Data: State of Oklahoma, Office of Management and Enterprise Services (OMES), [County (Pcard) Purchase Card 2022 - 2024](https://data.ok.gov/dataset/county-pcard-purchase-card), licence as the page states it: [Creative Commons Attribution](http://www.opendefinition.org/licenses/cc-by)

Data: District of Columbia open data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Measured results

There are two runs of the whole loop with a real model: four small text jobs, and an earlier run
on holiday dates with offline replays of it. Trials on purchase-card data came between
them: see [Why not just a cache?](#why-not-just-a-cache) and [Who it suits](#who-it-suits).

### Four small text jobs

On 29 December 2026 the library, with the code of this release and its default settings, ran four
small text jobs with a real model: write a date as YYYY-MM-DD, pull out a money amount and its
currency, name one of eight subscription plans, and copy out a reference number. Each job had 490
calls in a fixed order: 100 recorded first, then 390 more, 45 of them exact repeats of earlier
inputs. Most of the text was made up by a script, which wrote each job in twelve wordings and
kept four of them out of the record. For the date, amount and reference jobs, 136 to 141 of the
490 calls were real sentences from the US Federal Register. `claude-haiku-5-5` answered the calls,
and `claude-sonnet-5` wrote the functions, in 9 writing calls in all. To make the run repeatable,
the model first answered all 1,960 calls once, in order. The library then took the same calls in
the same order, with your function giving back those recorded answers, while the writing calls went
to the model live. Calls saved counts the calls on which the library did not need your function:
in use, each would be a model call saved. The run called
`generate_candidate()` after the 100 recorded calls, and again whenever a function could no longer
come on. Everything else was the library's own, at its defaults: the 5% error limit and its looks,
the canary at about 1 code answer in 10, and when each function came on.

| Job | Function came on | Answers from code | Of those, also checked by the model | Calls saved | Answers different from the model |
| --- | --- | --- | --- | --- | --- |
| Date | yes, on its second function | 185 | 22 | 163 | 0 |
| Amount | yes | 221 | 21 | 200 | 0 |
| Plan | yes | 289 | 30 | 259 | 0 |
| Reference | for its last 5 calls only, on its second function | 5 | 0 | 5 | 0 |
| All four | 3 of 4, the fourth for its last 5 calls only | 700 | 73 | 627 of 1,960 | 0 |

An answer from code that the canary also sent to your function would still cost a model call,
so calls saved are answers from code less those checks. The reference job's function wrote a reference in
lower case when the text did, where the instruction asked for upper case, and declined the inputs
in one of the held-back wordings. With 3 differences it needed 286 comparisons before it could come
on, and it reached them only near the end.

What this does not show:

- No answer from code differed from the model's here. That does not promise zero wrong answers
  elsewhere. At the 5% limit about 20 wrong answers can leave before a function that turned bad is
  off, and every comparison is with the model's answer, not with the truth.
- These are four small format jobs, mostly made-up text, run once. Labelling and routing jobs are
  a poor fit: see [Who it suits](#who-it-suits).
- A cache that keeps the first answer would have answered the 45 repeats of each job. A cache that
  waits for three identical answers would have answered none of them, since no input came three
  times.

### Holiday dates

The holiday-date run measured `1a107e2` on 25 December 2026, a development commit from before the first
release that is not in this repository. The task was to return the ISO date for a United States
federal holiday written in one of three fixed formats ("Monday, January 20, 2025",
"20 January 2025", "Jan 20, 2025"), from a set of 66 dates. The model was `claude-sonnet-5-5`,
called through a command line client. That is not the library's default model.

| Step | Measured |
| --- | --- |
| Record | 24 calls answered by the model and recorded. No input repeated, so a model was asked to write a function. |
| Offline check | The function it wrote gave the recorded answer on 24 of 24 calls. It had not been shown 6 of those inputs. |
| Shadow | On inputs it had never seen: 20 matches, 0 disagreements, 0 declined. The route was promoted. |
| Serving | The function answered 12 of 12 calls, all equal to the true date. The canary compared 5 of them with the model. |
| Forced demotion | The model's sampled answer was then made wrong on purpose. The canary sampled it on the 10th call after the injection, recorded the disagreement, and the route went back to the model, with no human step. |
| Cost | 55 model calls and 180 seconds in all. The command line client counted 60,405 tokens in and 1,665 out, which includes its own overhead on every call: the same prompts alone are about 7,526 tokens in, as counted in the free mode. Token counts times the list price of 3 USD per million tokens in and 15 out give an estimated 0.21 USD; the client itself reported 0.258 USD, which is in `evidence.json`. |

A harness script around the library made the run. The script started the function-writing step and
injected the wrong answer; every stage change was made by the library. The store has moved into
SQLite since that commit. An offline replay of the same run with a stand-in model, on version
0.1.0, gives the same counts, sends the same prompts and accepts the function the real
model wrote. The harness, the raw output and `evidence.json` of this run are in [`evidence/`](https://github.com/pyultrasync/ai-crystallization/tree/main/evidence).
`evidence/README.md` gives the commands that replay it on your machine against the recorded model
answers, with no key and no model call. The replay uses the same harness, ported to the storage
layout of version 0.1.0, and gives the same counts. To make a run of the same shape on your own
inputs, under a cap on calls, see [Run the whole loop once](#run-the-whole-loop-once).

What this does not show:

- It is one run on one easy task. Normalising a date is exactly what a function does well. On a
  messier job, sorting merchant names into category groups, version 0.2.0 answered fewer calls by
  code than a simple cache in all three replays: see [Who it suits](#who-it-suits).
- The run went through a command line model client, not the library's own provider client.
- No saving in time or money has been measured. In the purchase-card trial that counted model calls,
  a simple cache made fewer.
- The canary rate was the default, 0.1. Replayed free with seeds 1 to 50, the canary sampled 0 to
  5 of the 12 serving answers, with a median of 1, and caught the injected wrong answer under all
  50 seeds, after 1 to 42 calls (median 7, and 10 for seed 7). The harness repeats the wrong answer
  until the canary samples it, so being caught is certain and only the delay varies. The measured
  run used seed 7, the harness default since two days before the run. Stand-in runs with that seed
  had already shown 5 samples, because the draws depend only on the seed, so the 5 was known before
  the live run and is not a result of it. It is the only one of the 50 that samples 5, so this run
  shows more canary checks than normal traffic would. Expect about one check in ten. The replay's
  limit: the run did not store the model's answer for a sampled call, so the replay uses the true
  date there.

Do not choose the library to save model calls or money. The reason to use it is an answer that is
deterministic, that you can read and test, and that comes with a record of when code took over
and why.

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

## Safety guarantees

Each guarantee names the test that holds it.

- While a route is `shadowing`, the caller gets your function's answer, also when the candidate
  raises or returns the wrong type.
  `tests/test_decorator.py::test_bad_candidate_in_shadow_never_reaches_the_caller`
- While a route is `serving`, the table answers first, an accepted function a model wrote answers
  what the table declines, and your function or model answers the rest.
  `tests/test_waiting_function.py::test_table_answers_first_then_the_function_then_the_model`
- While a route is `serving`, your function answers when the code asked last declines the input,
  raises or returns the wrong type.
  `tests/test_decorator.py::test_serving_falls_back_to_the_function`
- One disagreement or failure in its comparisons keeps a candidate from being promoted. For a
  function a model wrote, `error_limit` says how many disagreements do.
  `tests/test_promotion_evidence.py::test_one_blocking_row_is_not_hidden_by_misses`
- A candidate with fewer matches than `min_window` is not promoted, and inputs it declined do not
  count as matches.
  `tests/test_promotion_evidence.py::test_too_few_matches_refuse_whatever_the_misses`
- When the canary finds a disagreement in an answer of a promoted table or rule of yours, the route
  goes back to `shadowing` and the old comparisons cannot promote that candidate again.
  `tests/test_serving_canary.py::test_diff_persists_the_demotion_and_blocks_promoting_again`
- With `error_limit=0`, when the canary finds a disagreement in an answer of a function accepted
  beside a table, that function never answers again and the table serves on.
  `tests/test_waiting_function.py::test_contradicted_function_is_silent_for_good_and_the_table_serves_on`
- At the default `error_limit`, a function a model wrote goes off at the second difference in its
  last 20 comparisons.
  `tests/test_error_limit.py::test_at_the_default_the_second_difference_in_20_switches_the_rule_off`
- When the store cannot be read, your function answers and the fault is logged. A record that cannot
  be written is logged and lost, and the caller still gets the answer. That includes a return to
  `shadowing` after a canary disagreement; the crystal then keeps answering until the next one.
  `tests/test_storage_faults.py::test_unreadable_store_leaves_the_call_to_the_model`
- A replacement candidate answers only after its own promotion.
  `tests/test_candidate_identity.py::test_replacement_answers_only_after_its_own_promotion`
- With a redaction function, the original value of a redacted input field reaches no stored row, log
  line or builder prompt.
  `tests/test_redaction.py::test_input_redacted_route_is_served_and_the_original_is_nowhere`
- Decorating and calling your function never ask a model to write a candidate.
  `tests/test_generate_decorated.py::test_only_the_developer_starts_the_builder`
- The library is for functions that give the same answer when an input repeats, and it logs one
  warning per route and process when yours does not, as held by
  `tests/test_contradiction_rebuild.py::test_two_answers_are_logged_once_and_counted_in_the_report`.

The canary checks a sample. A wrong crystal answer outside the sample is not noticed, and one inside
it has already been returned to the caller. Every comparison is with your function's own answer,
not with the truth, and a change in your prompt or model can take many calls to notice: see
[Why not just a cache?](#why-not-just-a-cache).

## Known limits

- While a table serves a route, the comparisons of a function a model wrote come only from calls the
  table declines, so on a route with many repeats that function is accepted slowly.
- A hand-written candidate is not checked again when a helper function it calls or a value it reads
  from its module changes. Such a change does not make it a new candidate, so it keeps serving.
- A promotion belongs to one exact candidate, and a candidate is told apart by its compiled code,
  so a different Python version, or a library version that changes the function running a built
  candidate, makes it a new candidate: your function answers again until that one has its own
  window of matches. A model-written candidate is tied to the route's input and output schemas in
  the same way, and a lookup table is set aside when its recorded answers no longer fit the output
  schema.
- The store carries a format version number. A store written by a newer version in a format this
  version would misread is refused rather than changed: your function answers and an error is
  logged. The number is raised only for a change an older version would misread or damage,
  because raising it locks older versions out.
- Settings passed in code are not stored, so pass the same ones on every start. The command line
  does not know them: `scout` judges with the default `min_rows` and `promote` with the default
  `min_window` and `error_limit`.
- An `async def` function can be decorated and is awaited as before, but the store is read and written
  synchronously, so each call briefly blocks the event loop. Generator functions, blocking or async,
  are not supported: `@crystallize` raises `TypeError` for them.
- Inputs and answers are stored as plain text in `state.db`, redacted only if you supply a redaction
  function. Rows stored before that stay in the store.
- With redaction, code cannot see a hidden field that decides the answer, so the 20 comparisons lower
  the risk of a wrong code answer there and do not remove it.
- The store is for processes on one machine. Do not put it on a network filesystem.
- A candidate built automatically starts from the 200 inputs recorded last, and takes those with
  three identical answers. Older inputs are learned when they come back.
- An input recorded with two different answers is left out of the lookup table for good, so one
  inconsistent answer from your function keeps that input with your function. On a route that
  redacts, one such input keeps the whole route with your function until the first candidate is
  built. After a canary disagreement the route returns to `serving` by itself once the other inputs
  again hold `min_rows` recorded calls and the new table has earned its window. The share that
  returns to your function is the dropped input's share of your calls; other inputs are covered as
  before. With `error_limit=0` such a route also cannot get a model-written candidate any more,
  because generation then refuses a record with conflicting answers. The rebuild is pinned by
  `tests/test_contradiction_rebuild.py` and the refusal by
  `tests/test_generate.py::test_unusable_corpus_does_not_call_the_model`.

## Work on the project

```bash
uv sync
uv run pytest -q
```

The tests use no network and no key. They also run the Python examples in this file.

## Report a problem or send a fix

Open an issue: a report that says "this broke on my route" is the most useful thing you can send.
Pull requests are read, but none is merged in this repository. A fix that is taken ships in the next
release, with credit to its author. [CONTRIBUTING.md](https://github.com/pyultrasync/ai-crystallization/blob/main/CONTRIBUTING.md) explains how, and
[SECURITY.md](https://github.com/pyultrasync/ai-crystallization/blob/main/SECURITY.md) says how to report a vulnerability in private.

## Licence

Apache-2.0, see [LICENSE](https://github.com/pyultrasync/ai-crystallization/blob/main/LICENSE).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge-dark.png">
    <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge.png" width="234" height="28" alt="from the pyultrasync family">
  </picture>
</p>
