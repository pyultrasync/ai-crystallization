"""The fixed texts of the release stand word for word, and in place, in the documents."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
README = "README.md"
CHANGELOG = "CHANGELOG.md"
SKILL = ".claude/skills/ai-crystallization/SKILL.md"

TEXT_1 = """\
Version 0.3.0. The library is young, and the API will change before 1.0. Until 1.0 these keep
working across releases: the `crystallize` decorator and its parameters, `serve()`,
`CrystalRegistry`, `Route`, `Crystal` and `CrystalMiss`, and the command names. Everything else,
including the other exported names and the table layout inside `state.db`, may change in a minor
release, and the changelog says when it does.
"""

TEXT_2 = """\
In the same trial a second job was unsteady: sort the merchant name into one of 13 category groups.
The model gave its first answer again on 485 of 556 exact repeats (87.2%). Asked again with those
instructions removed, the model gave two different answers for 21 of 150 repeated names from the
November and October recordings (14%),
against 24 of the same 150 before. An earlier trial ran the same job on October rows. A later
recording ran the steady job, the unsteady job and the change test on 1,000 purchase-card rows of
Oklahoma counties from 2023, where the model gave its first answer again on about 92% of exact
repeats in the unsteady job.

Version 0.2.0 was replayed offline on the recorded model answers of these five jobs and of the
steady job and the change test above, with 20 seeds and no model call. This is data the rule was
chosen on or the fault was found on, not a new test. Counted on the rows after the first 400, at the
seed with the median count of code answers. In a change test, an answer different from the model is
an outdated one.

| Job | Cache after three identical answers: by code, different from the model | ai-crystallization
0.2.0: by code, different from the model |
| --- | --- | --- |
| November, steady, 600 calls | 253, 0 | 242, 0 |
| November, unsteady, 600 calls | 123, 3 | 112, 3 |
| November, change test, 600 calls | 227, 13 | 216, 11 |
| October, unsteady, 599 calls | 190, 11 | 152, 7 |
| Oklahoma, steady, 600 calls | 86, 0 | 79, 0 |
| Oklahoma, unsteady, 600 calls | 68, 2 | 62, 2 |
| Oklahoma, change test, 600 calls | 86, 0 | 79, 0 |

In every job and seed, code gave no more answers different from the model than the cache, and it
answered no more calls. With exact inputs the library comes close to a cautious cache and does not
beat it. The recorded answers are not published, so this replay cannot be repeated from the
repository.

Data: State of Oklahoma, Office of Management and Enterprise Services (OMES), [County (Pcard)
Purchase Card 2022 - 2024](https://data.ok.gov/dataset/county-pcard-purchase-card), licence as the
page states it: [Creative Commons Attribution](http://www.opendefinition.org/licenses/cc-by)
"""

TEXT_4 = """\
By itself, with only `@crystallize` or `serve()`, the library builds one thing: a checked lookup
table that answers inputs it has already recorded, which is close to a cache. What it adds to a
cache is the checking: code answers only after its answers matched your function's on real calls,
every call is logged with who answered it, and about 1 code answer in 10 is still compared with your
function. One disagreement there drops that input from the table, or takes a rule you registered out
of service, with no step from you. One command, `demote`, hands the job back to your function at
once, until you promote its code by hand, and `retire` does so for good.
Answers already given stay given. Code that answers an input it has never seen comes only from a
step you take yourself: you write a rule and register it, or you call `generate_candidate()`, which
is the one step that asks a model to write a function, and it never runs unless you call it. On a
route that has both, the table answers first, a function a model wrote answers what the table
declines once it has passed a look of its own, and your function or model answers the
rest. A rule you register replaces the table of recorded inputs: an input that rule declines goes to
your function or model, even when its answer is on record.
"""

# The whole changelog: public text covers only the current version.
TEXT_6 = """\
# Changelog

## 0.3.0

- A function a model wrote and the table of recorded inputs serve side by side. The table answers
  first, the function answers what the table declines once it has passed a look of its own,
  described below, and your function or model answers the rest. A rule you register takes the
  table's place on every route, and on a route that redacts its inputs, so does a promoted
  function.
- A route you demote by hand, with `demote` or a direct call in code, stays with your function until
  you promote it by hand. `status` shows such a route as `held by hand`. The table `routes` in
  `state.db` has a column `held` for this.
- A function a model wrote may differ from your function in a few of its answers. The setting
  `error_limit` of `serve()` and `@crystallize` says how many, and its default is 5%, proven at 95%
  for functions a model wrote only. At 5%, about 20 wrong answers can leave before a function that
  turned bad is off. The function comes on after 101 comparisons without a difference, 160 with at
  most 1, 286 with at most 3 or 429 with at most 6, and goes off at the second difference in its
  last 20. Proven at 95% means that, if every function written for a route differs in 5% or more of
  its answers, one of them comes on in fewer than 5 of 100 cases. That chance covers all 5 writing
  tries of a route together, until a function comes on; then it counts anew. A table or a rule you
  register is not promoted after a difference, and a canary difference takes it out of service.
- `error_limit=0` gives the strict behaviour: a function a model wrote needs 20 matches, and one
  difference stops it for good. Pass it to `generate_candidate()`, `enter_shadow()` and
  `advance_persisted()` too if you call them for a `Route`.
- Above limit 0, `generate_candidate()` asks the model also when some inputs were recorded with
  two answers, and leaves those inputs out. It accepts a function that differs from the record in
  up to that share of the inputs the model was not shown.
- One `generate_candidate()` call, or one run of `python -m ai_crystallization`, can make up to
  5 writing calls by default, each of which spends model quota. When a function fails the check
  against the record, the model is asked again and is shown first the recorded inputs that function
  got wrong, except those held back to test it on. Set the cap to 1 with `max_tries=1` or
  `--max-tries 1` to make a single writing call; it cannot be set above 5.
- A function a model wrote that can no longer come on can be written again: call
  `generate_candidate()` or run `python -m ai_crystallization` again. The model is shown first the
  inputs the old function got wrong, and the new function's evidence starts at its registration.
- A route has at most 5 writing tries in all, over every call and every restart, failed calls
  included. Once they are spent, `generate_candidate()` returns `tries_spent` without asking the
  model, and your function or model keeps answering. The route gets 5 new tries once a function a
  model wrote comes on. Writing never starts while you serve.
- `status` and `route_status()` count a route's writing calls beside its other model calls, and say
  when the newest written rule can no longer come on. `state.db` has two tables for this,
  `writing_tries` and `writing_calls`.
- Measured on four small text jobs against a real model: see the README, "Four small text jobs".
"""

TEXT_7 = """\
Generating a candidate is the one step that sends your recorded data to a model. It happens only
when you call `generate_candidate()` or run `python -m ai_crystallization` yourself, never while you
serve. It makes up to 5 writing calls by default, and each sends the route's name, your function's
instructions, its input and output schemas and up to 30 recorded inputs with their answers, as
stored, so after your redaction function if you set one. They go to
the model you pass as `model`, or otherwise to the configured provider, which is Anthropic by
default. To keep them on your own machine, pass a local model, as shown under "Use a built-in
model".
"""

TEXT_8 = """\
The saved answers behind these figures were recorded with the maintainer's own Claude Code
instructions loaded. Those have nothing to do with the job, and answers recorded without them may
differ.
"""

TEXT_9 = """\
It is meant for jobs where each input has one right answer that code can work out from the input
itself, such as putting a date, an amount or a reference number into a fixed format. So far we have
shown this on a small set of dates and on four small text jobs, mostly made-up text: see
[Measured results](#measured-results). Labelling and routing jobs are a poor fit: in our tests the
model often did not give the same answer twice, and where it did, the rules it wrote still differed
from it too often to take over, so most calls stayed with your function or with the table of answers
it had already given.
"""

TEXT_10 = """\
The table and the written function serve side by side: the table answers first, the written function
answers what the table declines once it has passed a look of its own, and your function or model
answers the rest. On a route that redacts, only one of the two serves: the written function replaces
the table once it has passed a look of its own.
"""

# The README and the skill give this account of the limit in the same words.
TEXT_12 = """\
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
"""
TEXT_13 = """\
One `generate_candidate()` call, or one run of the command, can make up to 5 writing calls by
default. When a function fails the check against the record, the model is asked again and is shown
first the recorded inputs that function got wrong, except those held back to test it on. It stops at
the first function that passes. To make a single writing call, set the cap to 1 with `max_tries=1`
or `--max-tries 1`; it cannot be set above 5.
"""

TEXT_14 = """\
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
"""

TEXT_11 = """\
- While a table serves a route, the comparisons of a function a model wrote come only from calls the
  table declines, so on a route with many repeats that function is accepted slowly.
"""

TEXT_15 = """\
There are two runs of the whole loop with a real model: four small text jobs, and an earlier run
on holiday dates with offline replays of it. Trials on purchase-card data came between
them: see [Why not just a cache?](#why-not-just-a-cache) and [Who it suits](#who-it-suits).
"""

TEXT_16 = """\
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
"""  # noqa: E501


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _blocks(text: str) -> list[str]:
    """The blocks between empty lines, each with its whitespace collapsed to single spaces."""
    return [" ".join(block.split()) for block in re.split(r"\n\s*\n", text) if block.strip()]


def _starting(blocks: list[str], start: str) -> int:
    """The place of the one block that begins with `start`."""
    [place] = [i for i, block in enumerate(blocks) if block.startswith(start)]
    return place


def _section(blocks: list[str], heading: str) -> list[str]:
    """The blocks under `heading`, up to the next heading of the same level."""
    rest = blocks[blocks.index(heading) + 1 :]
    ends = [i for i, block in enumerate(rest) if block.startswith("## ")]
    return rest[: ends[0]] if ends else rest


def test_readme_states_the_version_directly_before_install():
    blocks = _blocks(_read(README))
    assert [blocks[blocks.index("## Install") - 1]] == _blocks(TEXT_1)


def test_readme_says_what_the_library_does_and_which_jobs_it_is_for():
    blocks = _blocks(_read(README))
    [place] = [
        i
        for i, block in enumerate(blocks)
        if block.endswith("the callers of your function do not change.")
    ]
    assert blocks[place + 1 : place + 3] == _blocks(TEXT_4) + _blocks(TEXT_9)


def test_readme_quick_start_ends_on_what_is_sent_to_a_model():
    assert _section(_blocks(_read(README)), "## Quick start")[-1:] == _blocks(TEXT_7)


def test_readme_says_how_the_saved_answers_were_recorded():
    blocks = _blocks(_read(README))
    place = _starting(blocks, "One trial, run on 27 December 2026")
    assert [blocks[place + 1]] == _blocks(TEXT_8)


def test_readme_who_it_suits_holds_the_fixed_text_and_nothing_else():
    first, *middle, last = _section(_blocks(_read(README)), "## Who it suits")
    assert first.startswith("The library is for functions")
    assert middle == _blocks(TEXT_2)
    assert last.startswith("Data: District of Columbia")


def test_readme_says_that_a_written_function_and_the_table_serve_side_by_side():
    blocks = _blocks(_read(README))
    written = _section(blocks, "## Let a model write the candidate")
    assert written[-6:] == _blocks(TEXT_13 + "\n" + TEXT_14) + _blocks(TEXT_10) + _blocks(TEXT_12)
    [limits] = _section(blocks, "## Known limits")
    assert limits.startswith(" ".join(TEXT_11.split()))


def test_readme_measured_results_open_on_the_four_jobs_then_the_holiday_dates():
    measured = _section(_blocks(_read(README)), "## Measured results")
    fixed = _blocks(TEXT_15 + "\n" + TEXT_16)
    assert measured[: len(fixed)] == fixed
    assert measured[len(fixed)].startswith("The holiday-date run measured `1a107e2` on 25 December")
    assert (
        "In the purchase-card trial that counted model calls, a simple cache made fewer."
    ) in " ".join(measured)


def test_changelog_is_the_fixed_text_exactly():
    assert _read(CHANGELOG) == TEXT_6


def test_skill_says_which_jobs_it_is_for_directly_under_use_it_when():
    blocks = _blocks(_read(SKILL))
    assert [blocks[blocks.index("## Use it when") + 1]] == _blocks(TEXT_9)


def test_skill_states_the_limit_in_the_words_of_the_readme():
    blocks = _blocks(_read(SKILL))
    assert _section(blocks, "## The limit on a function a model wrote") == _blocks(TEXT_12)


@pytest.mark.parametrize("name", [README, CHANGELOG, SKILL])
def test_no_unreleased_wording_is_left(name):
    text = " ".join(_read(name).split()).lower()
    assert "after 0.1.1" not in text
    assert "[replay]" not in text
    assert "so far we have shown this only on a small set of dates" not in text
    assert "in the one trial that counted model calls" not in text
