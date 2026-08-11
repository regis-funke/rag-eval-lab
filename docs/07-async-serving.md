# 07 — Async serving and concurrent evals

**Decision: `POST /ask` is an async handler; the eval sweep gained a
`--concurrency` flag that defaults to sequential.**

## The problem the sync version had

The original handler was a plain `def`. That is not a bug in FastAPI — sync
handlers run in a worker thread pool — but it sets the service's concurrency
ceiling in the wrong place. Generation takes ~1.5 s per request, each in-flight
request pins one pool thread for that whole time, and the pool defaults to 40
threads. The 41st concurrent request queues behind a thread that is doing
nothing but waiting on the OpenAI API.

## What changed

Both I/O steps in the handler are now awaited:

- retrieval: `await db.asimilarity_search_with_score(...)`
- generation: `await chain.ainvoke(...)`

While either await is in flight the event loop is free, so other requests
proceed. The ceiling moves from "threads in a pool" to the OpenAI rate limit,
which is the real constraint and the one worth monitoring. The API contract,
the response models and the per-request timing semantics are unchanged: the
timers still measure this request's own retrieval and generation waits.

## The eval sweep, and why sequential stays the default

`evaluate.py` gained an async answer path and a semaphore-bounded
`--concurrency N` flag. The design constraint was the report, not the speed:

- **Report numbers must come from `--concurrency 1`** (the default). Each
  question's retrieval and generation timings then measure that call alone,
  which is what makes latency comparable across configurations — the property
  every conclusion in docs/01–03 rests on.
- Higher concurrency is for iteration. Wall clock drops roughly with the
  concurrency factor, but per-question timings begin to include waiting on
  shared rate limits, so they stop being comparable. The flag's help text says
  this; this page says why.

## Measurement

Runs of 2026-08-11 against the live OpenAI API (gpt-4o-mini, k=4), same
question every request, `src/load_test.py`. The sync side is the pre-async
handler restored via `git stash`, served by the same `uvicorn --reload`
process. (The async 60-run used the client from before the `/health` poll was
added; the poll runs before timing starts and does not affect measurements.)

| 20 requests, 20 in flight | wall | p50 | p95 | max |
|---|---|---|---|---|
| sync | 2.3s | 1.38s | 1.96s | 2.25s |
| async | 2.0s | 1.61s | 1.81s | 2.05s |

| 60 requests, 60 in flight | wall | p50 | p95 | max |
|---|---|---|---|---|
| sync | 5.1s | 2.30s | 2.54s | 5.05s |
| async | 4.3s | 2.78s | 3.27s | 4.31s |

Three findings, the third against the expectation this page was written with:

1. **Below the pool ceiling, parity.** At 20 concurrent — inside the 40-thread
   pool — the handlers are indistinguishable. The conversion buys nothing
   here, and claiming otherwise would be marketing.
2. **Above the ceiling, async wins throughput and the tail, not the median.**
   At 60: wall 4.3s vs 5.1s, max 4.31s vs 5.05s. The sync max is two full
   generation rounds — the queued-behind-a-thread cost predicted above — but
   it reached only the slowest requests, not p95.
3. **The thread pool was a rate limiter in disguise.** Sync's median *beat*
   async's (2.30s vs 2.78s): capping in-flight upstream calls at 40 reduced
   provider-side contention for every request inside the cap, while async
   sends all 60 at once and every request pays a little for it. The async
   handler therefore wants an explicit concurrency bound — a semaphore, as the
   eval sweep already has — rather than the accidental one the pool provided.
   Noted as the next improvement, not silently added after the measurement.

The eval-sweep comparison, measured 2026-08-11 (stores cached, nothing
re-embedded):

```bash
python src/evaluate.py                    # sequential, report-grade timings
python src/evaluate.py --concurrency 6    # same grades, wall clock ÷ ~N
```

| Measurement | Sequential | --concurrency 6 |
|---|---|---|
| Full sweep wall clock | 1m 20s | 30.1s |
| Answer phase only, 4 configs summed | 73.1s | 24.6s |

2.7x on the wall, ~3x on the answering phase. The ideal at concurrency 6 is
about 5x — ten questions in two waves against ten sequential rounds — and the
gap to it is per-call contention, the same effect as finding 3 above, plus the
~6s corpus load that no concurrency setting touches. Report numbers stay
sequential for the reasons given earlier; this speedup is for iteration only.
