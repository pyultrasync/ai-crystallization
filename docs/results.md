# Measured results

This page holds the measured runs of the library: four small text jobs, the trials on purchase-card
data, and an earlier run on holiday dates with offline replays of it. What the library does not do
is listed under [Known limits](safety.md#known-limits).

## Four small text jobs

On 29 December 2026 the library, with the code of version 0.3.0 and its default settings, ran four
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
  a poor fit: see [Who it suits](safety.md#who-it-suits).
- A cache that keeps the first answer would have answered the 45 repeats of each job. A cache that
  waits for three identical answers would have answered none of them, since no input came three
  times.

## Purchase-card trials

### Cache and library on a steady job

In the one trial that compared a cache with this library on a steady job, run with version 0.1.0 of
this library, a simple cache that waits for three identical answers made slightly fewer model calls
than this library, once the library's background check calls are counted. When the instructions were
then changed, the cache also let out fewer outdated answers.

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

### After the instructions changed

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

### An unsteady job

In the same trial a second job was unsteady: sort the merchant name into one of 13 category groups. The model gave its first answer again on 485 of 556 exact repeats (87.2%). Asked again with the maintainer's Claude Code instructions removed, the model gave two different answers for 21 of 150 repeated names from the November and October recordings (14%), against 24 of the same 150 before. An earlier trial ran the same job on October rows. A later recording ran the steady job, the unsteady job and the change test on 1,000 purchase-card rows of Oklahoma counties from 2023, where the model gave its first answer again on about 92% of exact repeats in the unsteady job.

### Version 0.2.0 replayed

Version 0.2.0 was replayed offline on the recorded model answers of the five jobs under [An unsteady job](#an-unsteady-job) and of the steady job and the change test above, with 20 seeds and no model call. This is data the rule was chosen on or the fault was found on, not a new test. Counted on the rows after the first 400, at the seed with the median count of code answers. In a change test, an answer different from the model is an outdated one.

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

## Holiday dates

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
model wrote. The harness, the raw output and `evidence.json` of this run are in [`evidence/`](../evidence/README.md).
`evidence/README.md` gives the commands that replay it on your machine against the recorded model
answers, with no key and no model call. The replay uses the same harness, ported to the storage
layout of version 0.1.0, and gives the same counts. To make a run of the same shape on your own
inputs, under a cap on calls, use the command `ai-crystallization loop`.

What this does not show:

- It is one run on one easy task. Normalising a date is exactly what a function does well. On a
  messier job, sorting merchant names into category groups, version 0.2.0 answered fewer calls by
  code than a simple cache in all three replays: see
  [Version 0.2.0 replayed](#version-020-replayed).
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
