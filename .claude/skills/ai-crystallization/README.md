# ai-crystallization

Some model calls do the same small job again and again: turn a date into one format, pick a
category, pull fields out of a form. This plugin helps Claude set up the open source Python library
[ai-crystallization](https://github.com/pyultrasync/ai-crystallization) on one such call.

The library records the call's inputs and answers and compares plain code with the model on real
calls. After enough matches and no mismatch, the code answers the inputs it covers: one match for the
library's own table, 20 for other code or when inputs are redacted. The model still checks about 1
answer in 10, and one mismatch gives it the job back.

## What Claude does

1. Finds one function in your project that fits, or says that nothing fits and changes nothing.
2. Shows you the function, where the recorded calls would be stored and every file it would change.
3. Waits for your yes.
4. Installs the library, wraps that one function and runs your tests.
5. Reports what changed, how to see progress and how to undo it.

## Try it

- "Set up ai-crystallization in this project."
- "Which of my model calls could plain code take over? Use ai-crystallization, and show me before you change anything."
- "Remove ai-crystallization from this project and put the function back as it was."

## Good to know

- You need Python 3.12 or later, and a function that asks a model for a typed answer. It is not for
  chat, free text or streaming.
- If your inputs repeat, the library builds a lookup table by itself. If they seldom repeat, you
  bring your own code as described in
  [Bring your own candidate](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/guide.md#bring-your-own-candidate).
- The check is a sample, so a wrong answer from code outside the sample is not noticed.
- The library is young, and its API will change before 1.0.

## What it runs and installs

The plugin is one text file of instructions, with no hooks, no servers and no scripts of its own.
After your yes, Claude installs `ai-crystallization` and `pydantic` from PyPI into your project's
own environment, edits the files it listed and runs your tests. The instructions tell Claude never
to run the library's command that asks a model to write code, because it uses your quota.

## Privacy

The plugin sends nothing to its authors and has no tracking. The library stores the inputs and
answers of the wrapped function as plain text in a file named `state.db`, in a folder you choose on
your machine, until you delete that folder. You can leave sensitive values out with a `redact`
function. If you run the library's model-writing command yourself, it sends recorded inputs and
answers to the model you use. While Claude works on your project, it reads your code as it does in
any other session.

## Help

[Open an issue](https://github.com/pyultrasync/ai-crystallization/issues). Do not paste private
data into it. Licence: Apache-2.0.
