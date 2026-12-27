# Live proof evidence: PROVEN: a model-written function passed the offline check, earned promotion on unseen inputs, served, and was demoted by the canary

- Mode: LIVE
- Model: claude-sonnet-5-5 through the Claude command line tool
- Library commit: 1a107e2131d0d76b3aa3091f59226c8f51c8c682
- Started (UTC): 2026-12-25T01:05:20.943957+00:00, took 180.0 s
- Dataset: 66 United States legal public holidays, 2021 to 2026 (5 U.S.C. 6103(a)), as date text; seed 7

## Tokens and estimated cost

- Model calls: 55
- Tokens: 60405 in, 1665 out
- Estimated cost: 0.2062 USD at 3.0 USD per million tokens in and 15.0 out (cap 2.00 USD)
- Calls where the provider reported no usage (estimated high instead): 0
- Stopped by the budget: no

## 1. Record

24 calls answered by the model and recorded. 24 of them equal the true date. Stage after: recorded.

## 2. Scout score

Verdict unmeasured (reason no_repeated_inputs), 24 validated rows, determinism None, fitness 0.0. no input repeats, so the scout cannot measure determinism and builds no lookup table; this is the case the model-written builder exists for.

## 3. Candidate written by the model

- Attempt 1: registered: version 1, offline check passed (24 answered, 0 declined, 0 unreplayable, 0 mismatches), 6 of the answered inputs not shown to the model (stored at state-generated/normalise_date/0001-registered.py)

Identity: `ai_crystallization.pure_source.source_output@b66454ded9006551d07b9c80376a88878eb5eb17911a1857148df9cff50242df`, version 1. Source:

```python
def answer(data):
    text = data.get("text")
    if not isinstance(text, str):
        return None
    months = ["january", "february", "march", "april", "may", "june", "july",
              "august", "september", "october", "november", "december"]
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    s = text.replace(",", " ").replace(".", " ")
    parts = s.split()
    parts = [p for p in parts if p.lower() not in days and p.lower() not in [d[:3] for d in days] or p.lower() in months]
    month = None
    day = None
    year = None
    for p in parts:
        pl = p.lower()
        if pl in months:
            m = months.index(pl) + 1
        elif len(pl) == 3 and pl in [x[:3] for x in months]:
            m = [x[:3] for x in months].index(pl) + 1
        elif pl == "sept":
            m = 9
        else:
            m = None
        if m is not None:
            if month is not None:
                return None
            month = m
            continue
        q = pl
        for suf in ["st", "nd", "rd", "th"]:
            if q.endswith(suf) and q[:-2].isdigit():
                q = q[:-2]
                break
        if not q.isdigit():
            return None
        if len(q) == 4:
            if year is not None:
                return None
            year = int(q)
        elif len(q) <= 2:
            if day is not None:
                return None
            day = int(q)
        else:
            return None
    if month is None or day is None or year is None:
        return None
    leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    mdays = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if day < 1 or day > mdays[month - 1]:
        return None
    return {"iso_date": str(year).zfill(4) + "-" + str(month).zfill(2) + "-" + str(day).zfill(2)}
```

## 4. Shadow window

21 calls on inputs the builder never saw. Window of the candidate: 20 matches, 0 blocking rows (diffs or failures), 0 misses. The model's answers equal the true date in 21 of 21 calls.


## 5. Promotion and route history

Promoted: yes. History written by the library (no stage was set by this script):

- recorded -> shadowing: offline check passed (25 answered, 0 declined, 0 unreplayable, 0 mismatches)
- shadowing -> serving: shadow window: 20 matches, 0 diffs, 0 misses
- serving -> shadowing: canary_diff

## 6. Serving

12 calls, 12 answered by the function, 12 of those equal the true date. Model calls in this phase (canary samples or fallbacks): 5. Demoted without force: no.

## 7. Forced demotion

The live answer was replaced by a wrong date. The canary sampled on serve call 10 of this phase (1 model calls tampered), wrote a canary_diff row for ['iso_date'] and the route was demoted: yes.
Calls after the demotion: [{'source': 'model', 'stage': 'shadowing'}, {'source': 'model', 'stage': 'shadowing'}, {'source': 'model', 'stage': 'shadowing'}].

## Stage changes seen by this script

- serve call 25: stage recorded -> shadowing (model calls so far 26, spent 0.1047 USD)
- serve call 45: stage shadowing -> serving (model calls so far 46, spent 0.1747 USD)
- serve call 67: stage serving -> shadowing (model calls so far 52, spent 0.1957 USD)

## The library's own report

```
route           stage      crystal calls  model calls  shadow match rate  scout fitness  estimated tokens avoided  shadow coverage
normalise_date  shadowing  22             48           95.8%              unknown        24,079                    100.0%
```

Raw files next to this report: evidence.json, state.json, shadow.jsonl, serving.jsonl, serving-calls.jsonl, corpus/, state-generated/.
