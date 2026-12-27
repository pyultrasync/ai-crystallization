# Contributing

Thank you for looking. This page says what helps most and how a fix reaches a release.

## The most useful thing: a report from a real route

Open an issue when the library did something you did not expect on your own function. A good
report has:

- what you decorated, in a few lines, with anything private removed;
- the settings you passed, if any;
- the output of `ai-crystallization status` for the route, which lists every stage change;
- what you expected, and what happened;
- your Python version and the release you installed.

Inputs and answers are stored as plain text in `state.db`. Do not attach that file, and remove
anything sensitive from what you paste.

## How a fix lands

This repository holds releases only. Development happens in a separate repository, where every
change passes the same gate before it is merged: lint, format, type check and the full test suite.

So a pull request here is read, but it is never merged here:

1. Open an issue first for anything larger than a small fix, so that nobody builds the same thing
   twice.
2. Open a pull request to show the change. A failing test that the change makes pass is the fastest
   way to get it taken.
3. If the fix is taken, it is applied in development, with changes where the gate asks for them, and
   it ships in the next release commit.
4. That release commit names you with a `Co-authored-by` line, using the address on your commit or
   your GitHub no-reply address, and the changelog credits you.
5. The pull request is then closed with a pointer to the release that carries the fix.

I will try to give a reason for a change that is not taken.

## Run the checks yourself

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
```

The tests use no network and no key. A new test file starts with
`pytestmark = pytest.mark.unit`; a test without that mark is not run. The Python examples in
`README.md` are run by `tests/test_readme.py`, so a change to an example must still run as written.

## Licence of contributions

The project is under Apache-2.0. As section 5 of the licence says, what you submit for inclusion is
under the same licence unless you state otherwise.

## Security

Do not report a vulnerability in a public issue. See [SECURITY.md](SECURITY.md).
