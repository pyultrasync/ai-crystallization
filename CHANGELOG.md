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
- Measured on four small text jobs against a real model: see [Four small text jobs](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/results.md#four-small-text-jobs).
