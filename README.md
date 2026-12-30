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
in a standard format. This Python library compares plain code with the model's answers. Once the code
has matched often enough, it answers in the model's place.

You add one decorator to a function you already have.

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

## Features

- **New inputs.** `generate_candidate()` asks a model for a function that can answer unseen inputs. No
  other step sends recorded data to a model.
- **An error limit.** If a function a model wrote differs from yours in 5% or more of its answers,
  the chance that it is switched on is below 5 in 100. Change the limit with `error_limit`; 0 is
  strict.
- **Undo.** `ai-crystallization demote` hands the job back to your function.

## Results

We ran four small text jobs, 490 calls each, mostly on made-up text, against answers recorded from a
real model. A model wrote the functions in 9 more calls.

| Job | Answered by code | Model calls not needed | Different from the model |
|---|---|---|---|
| Date format | 185 | 163 | 0 |
| Amount and currency | 221 | 200 | 0 |
| Subscription plan | 289 | 259 | 0 |
| Reference number | 5 | 5 | 0 |

The reference functions did not always match the model, so the library held them back until the end.
[Full results](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/results.md).

## When to use it

It fits jobs where code can work out the one right answer from the input: dates, amounts, codes.
Sorting and labelling are a poor fit, because models often change their answer. If your inputs repeat
exactly, a cache is simpler.

## Limits

- Code is compared with your function, not with the truth. It repeats the model's steady mistakes.
- About 20 wrong answers can go out before a written function that turned bad is switched off.
- Once code answers, your function runs for a sample of calls. Do not wrap one that also
  saves data.
- It needs a plain function with type annotations, not a method or a generator.
- Code a model wrote runs in your application without a sandbox. Read it before use.
- If you change your prompt or model, give the function a new `name`, or old answers can continue.
- Inputs and answers are stored as plain text on your machine. Hide sensitive values with `redact`.
- The API may change before version 1.0.

[Safety](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/safety.md) lists every limit, and the
[guide](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/guide.md) every setting.
[Open an issue](https://github.com/pyultrasync/ai-crystallization/issues) or report a
vulnerability [in private](https://github.com/pyultrasync/ai-crystallization/blob/main/SECURITY.md).

## Licence

[Apache-2.0](https://github.com/pyultrasync/ai-crystallization/blob/main/LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge-dark.png">
    <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge.png" width="234" height="28" alt="from the pyultrasync family">
  </picture>
</p>
