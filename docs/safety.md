# Safety and limits

This page says how the library differs from a cache, which jobs it suits, what it guarantees and
where its limits are. The measurements are in [Measured results](results.md).

## Compared with a cache

If all you want is fewer model calls, use a cache. The trials behind this advice are under
[Purchase-card trials](results.md#purchase-card-trials).

What the library gives that a cache does not:

- **Code you can read and test.** A rule you write, or a function a model writes, is plain Python,
  and it answers only after it has matched your function. The candidate the library builds by
  itself is a lookup table, which is close to a cache.
- **A record.** The store keeps who answered each call, each comparison with its outcome, and each
  stage change with its cause. It does not keep the input of each call, or what code answered
  outside the sample, so it cannot list the outdated answers that went out.
- **A check that steps back.** About 1 code answer in 10 is compared with your function, and one
  disagreement hands the route back to your function with no human step; for a function a model wrote
  it is the second in its last 20 comparisons. A cache never checks.
- **An undo.** The `retire` command hands a serving route back to your function for good, and
  removing the decorator leaves your function and its callers as they were. The store, with the
  recorded inputs and answers, stays until you delete it.

None of these saves model calls, and none makes the model's answers better.

**The checks compare code with your function's own answers, not with the truth.** When the model is
wrong in the same way each time, code repeats the mistake and every check passes.

**A change in behaviour can take many calls to notice.** After you change the prompt or the model,
the crystal keeps giving the old answer for an input until the canary samples that input and finds
the difference. One catch drops that one input only: the route goes back to serving with the rest,
and each of those waits for its own catch. The one measurement is under
[After the instructions changed](results.md#after-the-instructions-changed). The outdated answers
given meanwhile have already gone to callers.

**If you know that your instructions or model have changed, give the route a new name.** Set `name`
in `@crystallize`, or `key` in the `Route` you pass to `serve()`, to one this store has not used
before. This stops every earlier answer at once: nothing recorded or built under the old name is
used, and your function answers until the new route has earned its own code.

## Who it suits

The library is meant for jobs where each input has one right answer that code can work out from the
input itself, such as putting a date, an amount or a reference number into a fixed format. So far this has
been shown on a small set of dates and on
[four small text jobs](results.md#four-small-text-jobs), mostly made-up text.

Labelling and routing jobs are a poor fit. In our tests the model often did not give the same answer
twice, and where it did, the rules it wrote still differed from it too often to take over, so most
calls stayed with your function or with the table of answers it had already given:
[An unsteady job](results.md#an-unsteady-job) has the figures for one such job.

It is not a way to save model calls: a simple cache does that as well or better. See
[Compared with a cache](#compared-with-a-cache).

The library is for functions that give the same answer when an input repeats. An input that has had
two different answers stays with your function for good, and the other inputs can still be served by
code. The library logs one warning per route and process when the record holds such an input, and
`report` counts them.

## Safety guarantees

Each guarantee names the test that holds it.

- While a route is `shadowing`, the caller gets your function's answer, also when the candidate
  raises or returns the wrong type.
  `tests/test_decorator.py::test_bad_candidate_in_shadow_never_reaches_the_caller`
- While a route is `serving`, the table answers first, an accepted function a model wrote answers
  what the table declines, and your function or model answers the rest.
  `tests/test_waiting_function.py::test_table_answers_first_then_the_function_then_the_model`
- While a route is `serving`, your function answers when the code asked last declines the input,
  raises or returns the wrong type.
  `tests/test_decorator.py::test_serving_falls_back_to_the_function`
- One disagreement or failure in its comparisons keeps a candidate from being promoted. For a
  function a model wrote, `error_limit` says how many disagreements do.
  `tests/test_promotion_evidence.py::test_one_blocking_row_is_not_hidden_by_misses`
- A candidate with fewer matches than `min_window` is not promoted, and inputs it declined do not
  count as matches.
  `tests/test_promotion_evidence.py::test_too_few_matches_refuse_whatever_the_misses`
- When the canary finds a disagreement in an answer of a promoted table or rule of yours, the route
  goes back to `shadowing` and the old comparisons cannot promote that candidate again.
  `tests/test_serving_canary.py::test_diff_persists_the_demotion_and_blocks_promoting_again`
- With `error_limit=0`, when the canary finds a disagreement in an answer of a function accepted
  beside a table, that function never answers again and the table serves on.
  `tests/test_waiting_function.py::test_contradicted_function_is_silent_for_good_and_the_table_serves_on`
- At the default `error_limit`, a function a model wrote goes off at the second difference in its
  last 20 comparisons.
  `tests/test_error_limit.py::test_at_the_default_the_second_difference_in_20_switches_the_rule_off`
- When the store cannot be read, your function answers and the fault is logged. A record that cannot
  be written is logged and lost, and the caller still gets the answer. That includes a return to
  `shadowing` after a canary disagreement; the crystal then keeps answering until the next one.
  `tests/test_storage_faults.py::test_unreadable_store_leaves_the_call_to_the_model`,
  `tests/test_storage_faults.py::test_failed_corpus_write_keeps_the_answer`,
  `tests/test_storage_faults.py::test_unsaved_canary_demotion_is_logged`
- A replacement candidate answers only after its own promotion.
  `tests/test_candidate_identity.py::test_replacement_answers_only_after_its_own_promotion`
- With a redaction function, the original value of a redacted input field reaches no stored row, log
  line or builder prompt.
  `tests/test_redaction.py::test_input_redacted_route_is_served_and_the_original_is_nowhere`
- Decorating and calling your function never ask a model to write a candidate.
  `tests/test_generate_decorated.py::test_only_the_developer_starts_the_builder`
- The library is for functions that give the same answer when an input repeats, and it logs one
  warning per route and process when yours does not, as held by
  `tests/test_contradiction_rebuild.py::test_two_answers_are_logged_once_and_counted_in_the_report`.

The canary checks a sample. A wrong crystal answer outside the sample is not noticed, and one inside
it has already been returned to the caller. Every comparison is with your function's own answer,
not with the truth, and a change in your prompt or model can take many calls to notice: see
[Compared with a cache](#compared-with-a-cache).

## Known limits

- While a table serves a route, the comparisons of a function a model wrote come only from calls the
  table declines, so on a route with many repeats that function is accepted slowly.
- A hand-written candidate is not checked again when a helper function it calls or a value it reads
  from its module changes. Such a change does not make it a new candidate, so it keeps serving.
- A promotion belongs to one exact candidate, and a candidate is told apart by its compiled code,
  so a different Python version, or a library version that changes the function running a built
  candidate, makes it a new candidate: your function answers again until that one has its own
  window of matches. A model-written candidate is tied to the route's input and output schemas in
  the same way, and a lookup table is set aside when its recorded answers no longer fit the output
  schema.
- The store carries a format version number. A store written by a newer version in a format this
  version would misread is refused rather than changed: your function answers and an error is
  logged. The number is raised only for a change an older version would misread or damage,
  because raising it locks older versions out.
- Settings passed in code are not stored, so pass the same ones on every start. The command line
  does not know them: `scout` judges with the default `min_rows` and `promote` with the default
  `min_window` and `error_limit`.
- An `async def` function can be decorated and is awaited as before, but the store is read and written
  synchronously, so each call briefly blocks the event loop. Generator functions, blocking or async,
  are not supported: `@crystallize` raises `TypeError` for them.
- Inputs and answers are stored as plain text in `state.db`, redacted only if you supply a redaction
  function. Rows stored before that stay in the store.
- With redaction, code cannot see a hidden field that decides the answer, so the 20 comparisons lower
  the risk of a wrong code answer there and do not remove it.
- The store is for processes on one machine. Do not put it on a network filesystem.
- A candidate built automatically starts from the 200 inputs recorded last, and takes those with
  three identical answers. Older inputs are learned when they come back.
- An input recorded with two different answers is left out of the lookup table for good, so one
  inconsistent answer from your function keeps that input with your function. On a route that
  redacts, one such input keeps the whole route with your function until the first candidate is
  built. After a canary disagreement the route returns to `serving` by itself once the other inputs
  again hold `min_rows` recorded calls and the new table has earned its window. The share that
  returns to your function is the dropped input's share of your calls; other inputs are covered as
  before. With `error_limit=0` such a route also cannot get a model-written candidate any more,
  because generation then refuses a record with conflicting answers. The rebuild is pinned by
  `tests/test_contradiction_rebuild.py` and the refusal by
  `tests/test_generate.py::test_unusable_corpus_does_not_call_the_model`.
- A function a model wrote may use only a short list of Python features, but this is not a sandbox:
  read the stored source before you restart your application.
- `error_limit` does not say how many answers are wrong: the comparison is with your function, not
  with the truth, and once the function answers, only a sample is compared. About 20 wrong answers
  can still leave before a function that turned bad is off.
