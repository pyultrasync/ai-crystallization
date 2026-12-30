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

Many applications ask a language model the same small question again and again: put this date in
a standard format, pull the amount out of this sentence, name the plan in this message.

This Python library watches such a call and compares plain code with the model's answers. Once the
code has passed that comparison, it answers in the model's place. The library keeps checking a
sample of its answers, and goes back to the model when they stop matching.

You add one decorator to a function you already have. Nothing changes for the code that calls it.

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
        min_rows=6,  # small, for this example only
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

Or let your AI coding agent set it up. Paste this prompt:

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
    <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/how-it-works-light.svg" width="940" alt="Five stages in a row: recorded, scouted, built, shadowing, serving. Your function answers the caller in the first four. In serving, plain code answers and a sample of its answers is compared with your function.">
  </picture>
</p>

1. **Record** (`recorded`). Your function answers every call, and the library stores the inputs and
   answers.
2. **Build** (`scouted`, `built`). The code comes from one of three places: a table of answers seen
   at least three times, a rule you write, or a function a model writes when you ask for one.
3. **Compare** (`shadowing`). The code runs beside your function on real calls, and callers still get
   your function's answer. By default a table needs 1 match, your own rule 20, and a function a model
   wrote at least 101.
4. **Serve** (`serving`). The code answers. Your function answers any input the code does not cover.
5. **Keep checking.** About 1 code answer in 10 is compared with your function. A wrong table entry
   is dropped. Your own rule is switched off at its first difference, and a function a model wrote
   at the second in its last 20 checks.

## Features

- **New inputs.** `generate_candidate()` asks a model to write a function that can also answer inputs
  it has never seen. Only this step sends recorded data to a model, and only you can start it.
- **An error limit.** If a function a model wrote differs from yours in 5% or more of its answers,
  the chance that it is switched on is below 5 in 100. Change the limit with `error_limit`.
- **Undo.** `ai-crystallization demote` hands the job back to your function until you say otherwise.
  `retire` does so for good.
- **Reports.** `report` shows how many calls code and your function answered. `status` shows each
  change and its reason.
- **Any model.** Use Anthropic, an OpenAI-compatible endpoint or a local model.

## Results

We ran four small text jobs, 490 calls each, mostly on made-up text. A real model answered every call
once, and the library then worked through the same calls against those recorded answers. Inputs
rarely repeated, so we used `generate_candidate()`, and a model wrote the functions in 9 more calls.

| Job | Answered by code | Model calls not needed | Different from the model |
| --- | --- | --- | --- |
| Put a date in a standard format | 185 | 163 | 0 |
| Pull out an amount and its currency | 221 | 200 | 0 |
| Name the subscription plan | 289 | 259 | 0 |
| Copy out a reference number | 5 | 5 | 0 |

The functions written for the reference job did not always match the model, so the library held them
back until the end. [Full results and method](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/results.md).

## When to use it

It fits jobs with one right answer that code can work out from the input: dates, amounts, codes,
fixed formats. It needs a plain function with type annotations, not a method or a generator.

It is a poor fit for sorting and labelling, where models often change their answer. If your inputs
repeat exactly, a cache is simpler.

## Limits

- Code is compared with your function, not with the truth. It repeats the model's steady mistakes.
- Only a sample is checked. If a written function turns bad, about 20 wrong answers can go out before
  it is switched off.
- Once code answers, your function runs only for a sample of calls, on a background thread. Do not
  wrap a function that also does something you need, such as saving to a database.
- Code a model wrote runs inside your application, not in a sandbox. Read it first.
- After you change your prompt or model, give the function a new `name`, or old answers can continue.
- Inputs and answers are stored as plain text on your machine. Pass a `redact` function to keep
  sensitive inputs out. If it changes an answer, code never takes over.
- Parts of the API may change before version 1.0.

## Documentation

- [Guide](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/guide.md): settings, models, writing your own rule, commands and reports
- [Safety](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/safety.md): each guarantee with the test that proves it, and every known limit
- [Changelog](https://github.com/pyultrasync/ai-crystallization/blob/main/CHANGELOG.md)

Found a problem? [Open an issue](https://github.com/pyultrasync/ai-crystallization/issues). To report
a vulnerability in private, see [SECURITY.md](https://github.com/pyultrasync/ai-crystallization/blob/main/SECURITY.md).

## Licence

[Apache-2.0](https://github.com/pyultrasync/ai-crystallization/blob/main/LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge-dark.png">
    <img src="https://github.com/pyultrasync/ai-crystallization/raw/v0.1.0/assets/family-badge.png" width="234" height="28" alt="from the pyultrasync family">
  </picture>
</p>
