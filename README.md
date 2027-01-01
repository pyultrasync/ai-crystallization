<p align="center">
  <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/logo.png" width="128" height="128" alt="ai-crystallization logo">
</p>

<h1 align="center">ai-crystallization</h1>

<p align="center">
  <strong>Use the powerful models for hard work. Let plain code handle the small, repeated jobs.</strong>
</p>

<p align="center">
  <a href="https://github.com/pyultrasync/ai-crystallization/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
</p>

Many applications ask a language model the same small question again and again, such as putting a date
in a standard format. This Python library compares plain code with the model's answers. Code that has
matched often enough answers in the model's place.

You add one decorator to a function you already have.

In [one test](#results) on four small jobs, mostly made-up text, code gave 700 of 1,960 answers. None
differed from the model's. If a function a model wrote later turns bad, about 20 wrong answers can go out
before it is switched off.

## Features

- **New inputs.** `generate_candidate()` asks a model for a function that can answer unseen inputs. No
  other step sends recorded data to a model.
- **An error limit.** If a function a model wrote differs from yours in 5% or more of its answers,
  the chance that it is switched on is below 5 in 100. Change the limit with `error_limit`; 0 is
  strict.
- **Undo.** `ai-crystallization demote` hands the job back to your function.

## When to use it

It fits jobs with one right answer that code can work out from the input: dates, amounts, codes. Sorting
and labelling fit poorly, because models often change their answer. If inputs repeat exactly, a cache is
simpler.

## Example

This runs as it is, with no model and no key:

```python
import tempfile
from pathlib import Path

from ai_crystallization import CrystalRegistry, crystallize, wait_for_comparisons

with tempfile.TemporaryDirectory() as folder:  # use a permanent folder in your application

    @crystallize(
        crystals=CrystalRegistry(),
        root=Path(folder),
        name="triage",
        min_rows=6,  # small for this example
        on_stage_change=lambda change: print(f"{change.from_stage} -> {change.to_stage}"),
    )
    def triage(ticket: str) -> str:
        return "billing" if "invoice" in ticket else "support"  # your model call goes here

    for _ in range(8):
        triage("My invoice is wrong")
        triage("The app does not start")

    wait_for_comparisons()  # the checks run in the background
```

It prints each step on the way from your function to code:

```text
recorded -> scouted
scouted -> built
built -> shadowing
shadowing -> serving
```

## Install

You need Python 3.12 or newer.

```bash
pip install ai-crystallization
```

Or paste this prompt into your AI coding agent:

```text
Set up ai-crystallization in this project. Read this skill file and follow it:
https://raw.githubusercontent.com/pyultrasync/ai-crystallization/main/.claude/skills/ai-crystallization/SKILL.md
If you cannot read it, stop. Choose one suitable function and show me the change.
Wait for my yes before you install or edit anything.
```

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/how-it-works-dark.svg">
    <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/how-it-works-light.svg" width="940" alt="The five stages">
  </picture>
</p>

The code is a table of answers seen at least three times, a rule you write, or a function a model
writes. It runs beside your function before it answers. By default a table needs 1 match, your own
rule 20, and a function a model wrote at least 101. Your function answers what the code does not cover.

About 1 code answer in 10 is compared with your function. A wrong table entry is dropped. Your own
rule is switched off at its first difference, a function a model wrote at the second in its last 20
checks.

## Results

We ran four small text jobs, 490 calls each, mostly on made-up text, against answers recorded from a
real model. A model wrote the functions in 9 more calls.

| Job | Answered by code | Model calls not needed | Different from the model |
|---|---|---|---|
| Date format | 185 | 163 | 0 |
| Amount and currency | 221 | 200 | 0 |
| Subscription plan | 289 | 259 | 0 |
| Reference number | 5 | 5 | 0 |

The library held the reference function back until the end, as it did not always match the model.
[Full results](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/results.md).

## Before you use it

- Once code answers, your function runs for a sample of calls. Do not wrap one that saves data.
- Code a model wrote runs without a sandbox. Read it before use.
- If you change your prompt or model, give the function a new `name`, or old answers can continue.
- Inputs and answers are stored as plain text. Hide sensitive values with `redact`.
- The API may change before version 1.0.

More: [safety](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/safety.md),
[settings](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/guide.md),
[reporting a vulnerability](https://github.com/pyultrasync/ai-crystallization/blob/main/SECURITY.md).

## Where it can improve

[Open an issue](https://github.com/pyultrasync/ai-crystallization/issues) if you can help.

- **Steady mistakes.** Code repeats them, as it is compared with your function, not the truth. Known
  right answers would help.
- **Slow detection.** Needed: a check that stops a bad function sooner.
- **Harder formats.** Code answered 5 of 490 reference number calls. Better functions would help.
- **Evidence.** Needed: tests on real text.
- **Methods and generators.** Only plain functions with type annotations work.

## Licence

[Apache-2.0](https://github.com/pyultrasync/ai-crystallization/blob/main/LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge-dark.png">
    <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge.png" width="234" height="28" alt="from the pyultrasync family">
  </picture>
</p>
