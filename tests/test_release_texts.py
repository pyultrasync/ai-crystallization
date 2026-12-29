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
Version 0.2.0. The library is young, and the API will change before 1.0. Until 1.0 these keep
working across releases: the `crystallize` decorator and its parameters, `serve()`,
`CrystalRegistry`, `Route`, `Crystal` and `CrystalMiss`, and the command names. Everything else,
including the other exported names and the table layout inside `state.db`, may change in a minor
release, and the changelog says when it does.
"""

TEXT_2 = """\
In the same trial a second job was unsteady: sort the merchant name into one of 13 category groups.
The model gave its first answer again on 485 of 556 exact repeats (87.2%). Asked again with those
instructions removed, the model gave two different answers for 21 of 150 repeated names (14%),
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
once, until its code has matched your function again on fresh calls, and `retire` does so for good.
Answers already given stay given. Code that answers an input it has never seen comes only from a
step you take yourself: you write a rule and register it, or you call `generate_candidate()`, which
is the one step that asks a model to write a function, and it never runs unless you call it. In this
version a promoted function, yours or one a model wrote, replaces the table of recorded inputs: an
input that function declines goes to your function or model, even when its answer is on record.
"""

TEXT_6 = """\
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
  even when its answer is on record."""  # noqa: E501

TEXT_7 = """\
Generating a candidate is the one step that sends your recorded data to a model. It happens only
when you call `generate_candidate()` or run `python -m ai_crystallization` yourself, never while you
serve. It sends your function's instructions, its input and output schemas and up to 30 recorded
inputs with their answers, as stored, so after your redaction function if you set one. They go to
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
shown this only on a small set of dates. Labelling and routing jobs are a poor fit: in our tests the
model often did not give the same answer twice, and where it did, the rules it wrote still differed
from it too often to take over, so most calls stayed with your function or with the table of answers
it had already given.
"""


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


def test_changelog_section_is_the_fixed_text_exactly():
    text = _read(CHANGELOG)
    section = text[text.index("## 0.2.0") : text.index("## 0.1.1")]
    assert section.strip() == TEXT_6
    assert "## Unreleased" not in text


def test_skill_says_which_jobs_it_is_for_directly_under_use_it_when():
    blocks = _blocks(_read(SKILL))
    assert [blocks[blocks.index("## Use it when") + 1]] == _blocks(TEXT_9)


@pytest.mark.parametrize("name", [README, CHANGELOG, SKILL])
def test_no_unreleased_wording_is_left(name):
    text = " ".join(_read(name).split()).lower()
    assert "after 0.1.1" not in text
    assert "[replay]" not in text
