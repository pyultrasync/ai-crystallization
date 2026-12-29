# Changelog

Releases are listed newest first. Each release is one commit on `main`.

## 0.2.0

- Code answers an input from a table of recorded inputs only after the record holds three
  identical answers for it and no other.
- Such a table starts to answer after one matching comparison with your function. A `min_window`
  you pass yourself still governs. A rule you register, a function a model writes, and every
  route that redacts its inputs need 20 matching comparisons.
- An input recorded with two different answers stays with your function, and the route's other
  inputs can still be answered by code. On a route that redacts its inputs, one such input keeps
  the whole route from a first table.
- Measured by replaying the recorded model answers of our purchase-card trials, 20 seeds, no
  model call: on the November steady job code answered 242 of 600 calls, against 253 for a
  cache that waits for three identical answers, with no answer different from the model. On every
  job and seed, code gave no more differing or outdated answers than that cache, and it answered
  no more calls. With exact inputs the library comes close to a cautious cache and does not beat it. The
  figures are in the README under "Who it suits". The recorded answers are not published.
- Limit with redaction: code sees only the redacted input. If a field you hide decides the answer,
  three identical recorded answers do not show it. The 20 comparisons lower that risk and do not
  remove it.
- Limit with a promoted function: a promoted function, yours or one a model wrote, replaces the
  table of recorded inputs for its route. An input it declines goes to your function or model,
  even when its answer is on record.

## 0.1.1

Small fixes and plainer text. The way a route builds, checks and serves code is unchanged: an
offline replay of the recorded trials gave the same answers as 0.1.0 on every call.

- A route whose record holds a repeated input with two different answers now logs one warning per
  route and process, with the counts. `crystallization_report()` gives them as
  `two_answer_inputs` and `repeated_inputs`, and `report` prints them on a line of their own.
- A candidate registered by hand that has no stable identity, such as a function that captures a
  dictionary or a list, can never answer. The first call that finds it now logs one warning.
- The warning "route is serving but its promoted crystal is not loaded" is logged only when no
  stored copy of the promoted candidate can run.
- The help text of `report` no longer says what the report saved.
- The README says when a cache is the better choice and makes no saving claim.
- The README and the agent setup skill say that, before the first table is built, one repeated
  input with two different answers keeps the whole route with your function.

## 0.1.0

The first public release.

### The loop

- `@crystallize` decorates a function that calls a model. The function answers and the library
  records the calls. A route goes through the stages `recorded`, `scouted`, `built`, `shadowing` and
  `serving` by itself, on recorded evidence, and `retired` only by hand.
- `serve()` does the same for a route with explicit `pydantic` input and output schemas.
- A candidate is built from the record when inputs repeat, and it keeps learning: an input it does
  not cover is added once it repeats with the same answer, after a window of its own.
- A candidate is compared with your function before it answers. It is promoted only after a full
  window of matches with no disagreement, and inputs it declined do not count as matches.
- While a crystal serves, the canary compares a sample of its answers with your function, on a
  background thread. One disagreement sends the route back to `shadowing`.
- `async def` functions can be decorated. Generator functions are refused with `TypeError`.

### Candidates

- Register your own rule as a `Crystal`, and raise `CrystalMiss` for an input it does not cover.
- `generate_candidate()`, or `python -m ai_crystallization module:function`, asks the configured
  model once for a function. It is kept only if it reproduces the recorded calls, and it then goes
  through `shadowing` like any other candidate. Only you start this step.

### Models

- A built-in Anthropic provider, as the optional extra `anthropic`.
- An OpenAI-compatible provider that needs no extra, chosen in code with `configured_model()` or
  by environment.
- A timeout, a lost connection or an overloaded provider is tried 3 times in all; then the call
  raises `ModelCallFailed`.

### Store

- One SQLite file, `state.db`, holds the record, the comparisons, the calls and the stage of every
  route. Several processes on one machine can share it.
- The stored rows one call reads are bounded, however long the history grows.
- A store that cannot be read leaves the call to your function. A record that cannot be written is
  logged and lost, and the caller still gets the answer.
- A `redact` function keeps sensitive values out of stored rows, log lines, the candidate and the
  builder prompt.

### Seeing and steering

- `crystallization_report()`, `render_report()` and `route_status()` in code; `status`, `scout` and
  `report` on the command line. An unreadable row is logged, skipped and counted.
- `on_stage_change` gets a `StageChange` with a typed `cause` for every stage change. Each change is
  also logged, at WARNING when the canary found a different answer.
- `build`, `promote`, `demote` and `retire` on the command line make one move by hand. A refused
  move changes nothing and cannot be forced.
- `report_usage()` adds an estimate of the tokens saved.
- `ai-crystallization loop` takes example inputs through every stage with a real model, under a cap
  on calls, and writes a report. It calls nothing without `--spend`.

### Project

- Apache-2.0. Python 3.12 or newer. The one required dependency is `pydantic`.
- The tests use no network and no key, and they run the Python examples of the README.

### Known limits

See "Known limits" and "Measured results" in the [README](README.md).
