---
name: ai-crystallization
description: Set up the ai-crystallization Python library in an existing project by wrapping one repeated model call with its crystallize decorator, then check the result and explain how to undo it. Use when the user asks to install, set up, try or remove ai-crystallization, or to let plain code take over a repeated LLM call that returns a typed answer. Not for free-text generation, chat or streaming calls.
license: Apache-2.0
---

# Set up ai-crystallization on one model call

The library records the calls of one decorated function and builds plain code, a *candidate*, that
gives the same answers. The candidate is compared with the function on real calls and answers by
itself after enough matches. About 1 answer in 10 is still checked against the function.

## Use it when

It is meant for jobs where each input has one right answer that code can work out from the input itself, such as putting a date, an amount or a reference number into a fixed format. So far we have shown this on a small set of dates and on four small text jobs, mostly made-up text: see [Measured results](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/results.md). Labelling and routing jobs are a poor fit: in our tests the model often did not give the same answer twice, and where it did, the rules it wrote still differed from it too often to take over, so most calls stayed with your function or with the table of answers it had already given.

- The project is Python 3.12 or later and has a function that calls a model for a typed answer:
  pick a category, normalise a date, pull fields out of a form.
- The same input should get the same answer, and at least one of these holds. Tell the user
  which one you expect:
  - **Inputs repeat**, value for value. The library then builds a lookup table by itself. It
    answers inputs with at least three identical recorded answers and no different one, and no
    others. The canary, the library's sampled check, still compares about 1 in 10 of its answers.
  - **A plain rule or function could give the answer**, as with a date format, though inputs
    seldom repeat. Then nothing takes over by itself. It needs a candidate: one the user writes
    ([Bring your own candidate](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/guide.md#bring-your-own-candidate)), or one from the model-writing command, which calls a
    model. That command is the user's to run, after the user's own yes, and never yours.

## Do not use it when

- Neither holds: the inputs seldom repeat and no plain rule could give the answer.
- The user wants values kept out of the store that are part of the answer, such as an extracted
  email or phone number. Redacting an answer changes it, and the route then stays with the
  function for good. If the answer holds such values, say this in your step 3 message.
- The answer is free text, a chat turn or a stream. A generator function, blocking or async, raises
  `TypeError` when decorated.
- The function is a method, takes `*args` or `**kwargs`, lacks a type annotation on a parameter or
  on the return value, or uses types that cannot be written as JSON. Each raises `TypeError`.
- The program needs the function's side effects on every call, or the function cannot run on
  another thread. Once code answers, the function runs for a sample of calls, in the background.
- The store would sit on a network filesystem or be shared between machines.
- You cannot run commands or edit files. Then give the steps as text and say nothing was done.

Each of these is the "nothing fits" case: say why and change nothing. One exception is in step 3:
a user who was told the setup would do nothing and asks for it a second time.

## Never on your own

- Never run `python -m ai_crystallization` or call `generate_candidate`. It spends model quota and
  sends recorded inputs and answers to a model.
- Never run the `loop` command. With `--spend` it spends the user's money.
- Never run `promote`, and move no route by hand (`build`, `demote`, `retire`). A route advances by
  itself, and `retire` is final.
- Never enter, create, print or read a key, and never open `.env` files. Add no model call.

If the user wants one of these, give the command and let the user run it.

## Steps

1. Check Python with what exists: run `python --version` in the project's environment, or look
   for an installed 3.12 or later. Below 3.12, stop and say so. Until the user's yes in step 3,
   create no environment, install nothing and edit nothing.
2. Find one call. Search the project for functions that call a model and choose ONE that fits the
   lists above. If nothing fits, say so, install nothing and change nothing.
3. Show it and wait. Tell the user:
   - the function, with file and line, and why it fits: by repeats or by a rule, and what that
     means for the user (see "Use it when");
   - the folder you would pass as `root`. The store is the file `state.db` there, and it holds the
     real inputs and answers of every recorded call as plain text;
   - that the project's tests would write their calls to the same store on every run, and
     what you would do about it (step 6);
   - that a `redact` function can leave sensitive values out of the store (see below). Explain
     it. Add one if the user asks for it or the user's answer calls for it, and not otherwise.
   - everything a yes would allow: what you would install and where (the library and `pydantic`,
     and an environment or a test runner if the project has none), each file you would edit or
     create, the version control ignore entry for the store, and the removal of test data in
     step 6. After the yes, do nothing that was not on this list.

   Wait for the user's yes. If the yes carries a condition that would keep the route with the
   function for good, such as leaving out values that are part of the answer, change nothing
   yet: explain that the setup would then do nothing, ask again and wait for the answer. Go on
   after a second yes. Otherwise change nothing.
4. Install into the project's own environment, never into the system Python. If the project has
   none, create one, as listed in step 3. Use the project's own package tool so the dependency is
   written down, or run `pip install ai-crystallization` and add the library to the dependency
   file by hand. No extra is needed: the function keeps its own model call.
5. Wrap that one function. Leave its body and its callers as they are.

   ```python
   from pathlib import Path

   from ai_crystallization import CrystalRegistry, crystallize


   @crystallize(crystals=CrystalRegistry(), root=Path("path/to/store"), name="triage")
   def triage(ticket: str) -> str:
       ...  # the existing model call, unchanged
   ```

   - `crystals` and `root` are required. Give `root` a folder of its own that stays between runs,
     on a local disk and at the same place on every start. Keep it out of version control.
   - Set `name`, unique under `root`, so the history survives a rename of the function.
   - Keep the default settings, unless the user asks for another `error_limit` (see "The limit on a
     function a model wrote"). Settings are not stored, so they must be the same on every start.
   - An `async def` function stays awaitable. Each call briefly blocks the event loop while the
     store is read and written. For the sampled check the function runs on a background thread,
     on an event loop of its own, so it must open its model client inside the function. If it
     uses a client that was made elsewhere and belongs to the application's loop, tell the user
     in step 3: a comparison that fails is logged and nothing else happens, so the check can stop
     without notice. Wrap it after the user has changed that, or has said yes knowing it.
6. Run the project's tests the way the project runs them. If they would call a live model or need
   a key, ask before running them. Arguments or return values that do not match the annotations
   now raise `TypeError`.
   Tests that call the function write to the store on every run, not once. After enough runs a
   lookup table built from test answers answers inside the tests in place of the function, and
   where real calls share the folder it answers those too. Offer the user a separate store for
   tests, and add it after a yes: read `root` from an environment variable, with the real folder
   as the default, and have the test setup point that variable at a temporary folder before the
   module is imported. If the user declines, say so in the report. After your own test run,
   delete the folder if it holds test data and nothing else.
7. Report: the diff, where the store is, how to see progress, how to undo, and the limits below
   that apply to this project.

## Leave sensitive values out

Pass `redact=` to the decorator. The function gets a copy of the input, with one attribute per
parameter, and a copy of the answer, with the one attribute `result`, and returns the redacted
object, which must still fit the annotations. It may change the copy in place. If it raises,
that input and answer are not stored. The guide has an example under
[Keep sensitive values out of the store](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/guide.md#keep-sensitive-values-out-of-the-store).

- The store, the logs and the candidate then see the redacted values. The function still gets the
  original input and the caller the original answer.
- The candidate answers from the redacted input, so redact fields that do not decide the answer.
- If redaction changes an answer, the route stays with the function for good. With one free-text
  parameter, hiding it all leaves the candidate nothing to tell inputs apart.
- The route is stored under its name plus `:redacted`. Rows stored before that stay in the store.

## Check that it works

These three commands read the store and call no model. `--state` takes the `root` folder:

```bash
ai-crystallization status --state path/to/root
ai-crystallization report --state path/to/root
ai-crystallization scout --state path/to/root
```

- `status` prints the stage of each route and every stage change. `report` prints who answered.
  `scout` says whether the recorded calls are regular enough to build a candidate.
- A route the user demotes by hand stays with the function until the user promotes it by hand.
  `status` shows it as `held by hand`.
- In code, `crystallization_report(state_path=root / "state.db")` returns one row per route with
  `stage`, `model_calls` and `crystal_calls`.
- To be told of each change, pass `on_stage_change=` a function. It gets a `StageChange` with
  `route_key`, `from_stage`, `to_stage` and `cause`. The logger `ai_crystallization.announcements`
  logs the same.
- What to expect with the defaults. With the lookup table the library builds: the function answers
  until 20 calls are recorded and one input has three identical answers, then until the table has
  one matching comparison, or 20 with `redact`. Calls of an input with two different answers do not
  count towards the 20 recorded calls. With `redact` they count, but one such input blocks the first
  table. With a candidate the user registered: comparing starts at the next call, with no wait for
  20 recorded calls or a repeat, and it answers after 20 matching comparisons. With no repeats and
  no candidate the route stays `recorded`, and `scout` prints `no_repeated_inputs` once 20 calls are
  recorded. With `redact`, a repeated input that has two different answers and no candidate, the
  route also stays `recorded`, and `scout` prints `determinism_below_threshold` once 20 calls are
  recorded. Without `redact`, `scout` leaves the calls of such inputs out of its verdict and its
  count, so it may print `corpus_thin` for longer; its determinism is that of the whole record. Once
  a candidate answers, it answers the inputs it covers, about one answer in ten is compared with the
  function, and one disagreement sends the route back to `shadowing` (for a function a model wrote,
  the second in its last 20 comparisons).
- A route that redaction holds with the function from its earliest answer is named by no output.
  `status` keeps its stage, `report` shows model calls rising and no new crystal calls, and
  `scout` stops counting recorded calls, so its `corpus_thin` may never clear. A route that was
  already `serving` shows one step back to `shadowing` in `status`, with the text "redaction
  changed an answer", and `on_stage_change` gets the cause `redaction`.
- Tell the user to call `wait_for_comparisons()` before the program stops.

## The limit on a function a model wrote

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

## Known limits

- Inputs and answers are plain text in `state.db`, redacted if a `redact` function is given.
- The store is for processes on one machine.
- The check is a sample. A wrong answer from code outside the sample is not noticed, and one
  inside it has already been returned to the caller.
- A candidate is tied to its compiled code. After a change of Python version, the function
  answers again until the candidate has a new window of matches.
- An input recorded with two different answers stays with the function for good. With `redact`,
  one such input keeps the whole route with the function until the first lookup table is built.
- A candidate built from the record starts with the 200 inputs recorded last.
- The command line does not know settings passed in code: `scout` and `promote` judge with the
  defaults.
- Version 0.3.0. The API will change before 1.0.

## Undo

1. Remove the decorator, its imports and any `redact` or `on_stage_change` function you added. The
   function and its callers are then as before.
2. Delete the `root` folder. That removes `state.db` and, if the user ran the model-writing
   command, the folder `state-generated` beside it. The recorded calls and the history go with it.
3. Run `pip uninstall ai-crystallization` and take the library out of the dependency file.
   `pydantic` was installed with it: leave it if the project uses it.
