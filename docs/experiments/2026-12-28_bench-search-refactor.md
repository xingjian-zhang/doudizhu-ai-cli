# Search refactor review and verification

[Issue 19](https://github.com/xingjian-zhang/doudizhu-ai-cli/issues/19) covers the runtime engine and its callers. The baseline is `2cc2fe4`. The implementation ends at `5b54deb`. Both used the same bundled weights and C++ library. No training, game rules or calibration changes were intended.

## Review in priority order

| Priority | Finding | Effort / regression risk | Decision |
| --- | --- | --- | --- |
| 1 | `search.py:search_play` interleaved timing, exact search, rollout scheduling, confidence tests and six response paths. Parallel lists tracked scores and which moves were still competing. | High / high | Separate the phases in `_PlaySearch`. Give each `_RolloutMove` its own evidence and keep each submitted batch associated with its original moves. |
| 2 | The three prior-only paths differed in units, displayed moves and win-rate attribution. Exact verification and main rollouts built nearly identical worker payloads. | Medium / high | Share response and payload construction. Preserve fast network units, scaled fallback scores, expired-search labels and the ban on exact leaves during verification. |
| 3 | `search.py:_worker_init` ignored its policy argument. In-process and pooled scheduling repeated loading and batch sizing. `session.py:_run_ai_*` repeated each argument list for injected functions. | Low / medium | Share sizing, model loading, hybrid policy resolution and session dispatch. Update the private pool caller in `scripts/bench_scaling.py`. |
| 4 | `search_bid` and `search_double` still mix model decisions, simulations and reporting. `belief.py:sample_determinizations` handles both learned and rule-based sampling. | High / high | Keep their distinct estimators and RNG consumption. Isolate them in future work with seeded, fixed-world tests for each fallback. |
| 5 | `cards.py:legal_actions` and `cpp/endgame.cpp` implement the same rules. `models.py` and `rollout.py` have specialized inference and encoder paths. | High / high | Keep reference and optimized implementations. In the baseline profile, model scoring consumed 6.71 of 7.33 cumulative seconds inside batched simulation. Existing parity tests exercise both paths. |

The JSON handlers in `cli.py` and the interactive session both call search. The CLI legal response uses string tokens while play uses integer cards. Combining these formatters could change the protocol. The session also supplies replay and HUD data. Keep the raw ResNet leader separate from the blended prior for `research/eval_suite.py` and replay analysis. The review concentrated on running the engine. Training utilities and report generation were outside the measured paths.

The Python AST span of `search_play` fell from 776 to 80 lines. Its count of conditionals, loops and exception handlers including nested functions fell from 112 to 11. This measures what remains in the entry point. Much of the logic moved into named helpers. The entire search module fell from 2,663 to 2,446 lines and the session module from 1,633 to 1,605.

## Behavior

- Baseline pytest passed 209 cases. The revised suite passed 220. Both skipped the two comparisons requiring local DouZero and AlphaDou checkouts. All 11 added cases passed against both engines.
- With seed 42, 10,000 randomized top-K selections matched. Python and C++ legal move sets matched across all 100 openings and 100 positions from the two development suites.
- A one-off comparison imported the baseline search module alongside the revision, with the same registry and one worker. All 400 instant responses matched across those positions with root blending both off and on. For timed paths a synthetic clock advanced 10 ms per search timer read. All 16 rollout searches (first three openings and first 13 endgame positions at 0.11 s) and 50 exact decisions (25 smallest remaining totals in both auto and endgame mode at 0.8 s) matched. Response comparisons excluded elapsed time and node counts. A synthetic clock controls batch size and cannot establish real-time performance.
- With the first eight positions in `research/endgame_dev100.json`, seed 42, 0.5 s per move and sides swapped against raw ResNet, each version won 8 of 16 games. Both had overall unit ADP 0.0000 and paired SE 0.0000. All eight deal pairs split. No overrides occurred across 35 non-forced turns per version. This small check gives little information about playing strength on other positions.

## Timing

The wall-clock runs used a single CPU worker per decision in separate processes, ordered baseline, revision, revision, baseline on one node. Each process warmed each case once. Entries below give the two run medians in execution order within each version. Instant cases used 51 repetitions and searched cases used seven.

| Workload | Baseline | Revision |
| --- | --- | --- |
| Bid, ms | 1.342 / 1.422 | 1.319 / 1.688 |
| Double, ms | 0.794 / 0.796 | 0.789 / 0.804 |
| Fast play, ms | 31.36 / 31.39 | 31.47 / 30.73 |
| Opening, worlds/s | 37.0 / 35.6 | 35.5 / 38.0 |
| Midgame, worlds/s | 144.3 / 147.8 | 134.7 / 140.0 |
| Exact, ms | 16.12 / 16.38 | 16.82 / 16.28 |
| Process peak RSS, MiB | 466 / 467 | 477 / 516 |

The midgame throughput dip warranted a second check. In one process, alternate baseline and revision first, use the same registry, discard two warm-up pairs and time with a real external clock. For the two rollout cases advance only the search timer by 60 ms per read for openings and 25 ms for midgame. This fixes the work at 25 and 235 worlds respectively. The other four cases used real time throughout.

| Case | Pairs | Baseline median ms | Revision median ms | Median paired latency change |
| --- | ---: | ---: | ---: | ---: |
| Bid | 100 | 1.456 | 1.461 | +0.12% |
| Double | 100 | 0.797 | 0.797 | +0.14% |
| Fast | 40 | 31.489 | 31.439 | −0.03% |
| Exact, 96 worlds | 60 | 16.643 | 16.644 | +0.08% |
| Opening | 20 | 546.289 | 548.964 | +0.33% |
| Midgame | 20 | 1670.140 | 1671.636 | +0.08% |

The paired change is the median of individual ratios minus one. Resampling the pairs 2,000 times with seed 42 gave approximate 95% percentile intervals of −0.16% to +1.25% for opening and 0.00% to +0.21% for midgame. These intervals describe repeated timings on these particular inputs. Fixed work was closely matched, although equal throughput under real deadlines and different CPU loads remains unproven.

A separate peak RSS check repeated each fixed workload three times per process, in the same four-process order. With 25 opening worlds followed by 151 midgame worlds (32 ms per midgame timer read), peaks were 497 and 600 MiB for baseline and 503 and 594 MiB for the revision. The ranges overlap. These measurements include native and model allocations and do not isolate a change in Python memory use.

## Reproduction

Run inside a CPU allocation with four cores and 8 GiB of memory. Use the repository environment, default weights and a fresh baseline directory. Use the script path shown here so that the baseline package comes first on the import path.

```bash
make -C cpp
.venv/bin/python -m pytest -q -rs
mkdir -p build/ref19
git archive 2cc2fe4 doudizhu_ai research/eval_suite.py | tar -x -C build/ref19
ln -s "$PWD/weights" build/ref19/weights
ln -s "$PWD/cpp" build/ref19/cpp
for variant in ref19 current current ref19; do
    PYTHONPATH="$PWD/build/$variant:$PWD" .venv/bin/python scripts/bench_decisions.py
done
for variant in ref19 current; do
    PYTHONPATH="$PWD/build/$variant:$PWD" .venv/bin/python research/eval_suite.py eval \
        --label "$variant" --suite research/endgame_dev100.json --mode endgame \
        --limit 8 --budget 0.5 --seed 42 --procs 4 --json-out "build/$variant-eval19.json"
done
```

The timing script measures one position per case. The opening uses the first development deal. The midgame case forces rollouts on the first endgame development position (19 cards remaining). The exact case uses the smallest free lead with at least two distinct ranks. The two rollout budgets are 0.5 s and the exact budget is 1 s. Automatic endgame fallback, worker spawning and deadline behavior are covered separately by tests.
