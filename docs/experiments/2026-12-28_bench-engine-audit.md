# Repository refactor verification

[PR 20](https://github.com/xingjian-zhang/doudizhu-ai-cli/pull/20) extends the
[initial search review](2026-12-28_bench-search-refactor.md) through `cc6740d`.
The baseline is `2cc2fe4`. Both engines used the bundled checkpoints, Python 3.12
and the same C++ library on Linux CPU nodes. No model or threshold was retuned.

## What changed

| Python source | Baseline | After initial review | After audit |
| --- | ---: | ---: | ---: |
| Engine | 12,196 | 11,951 | 11,677 |
| Research | 7,836 | 7,836 | 7,721 |
| Scripts | 712 | 775 | 756 |
| Tests | 3,336 | 3,467 | 3,694 |

The runtime, research and tools together lost 590 lines. Tests grew by 358.
Function spans measured from the Python syntax tree include comments and nested
helpers. Play fell from 776 lines to 82, bidding from 202 to 116, doubling from
299 to 82 and determinization from 258 to 120. Some logic moved to helpers.
The number of functions spanning at least 100 lines fell from 39 to 36.

## Correctness and reproducibility

- The full suite passed 243 tests. Two comparisons need external DouZero and
  AlphaDou checkouts. A separate portable build passed 74 native and rollout
  tests with the hardware timing assertion deselected.
- The comparison below matched 200 sets of eight sampled worlds, 400 instant
  responses with and without root blending, 50 instant bids and doubles, 16
  rollout decisions and 50 exact decisions. Search clock reads advance 10 ms.
  Response comparisons omit elapsed time and node counts. Native solver timeouts
  still use a real clock. Python and C++ agreed on legal moves for all 200 states.
- Regenerating all three suites produced identical bytes. Replaying the 100
  endgames from the initial hands reproduced every final state. The first eight
  puzzles against raw ResNet at 0.5 s per move, seed 42, yielded eight split
  pairs for each version, 16 games per version and unit ADP 0 with paired SE 0.
  No non-forced turn overrode the raw leader. This small check cannot establish
  playing strength.
- Four generators ran on tiny inputs. Five distillation games in two shards gave
  byte-identical NPZ files with one and two workers. Two one-epoch CPU runs using
  those shards, seed 42 and batch size 9, produced identical Bid17 and Double20
  checkpoints and metrics. Other trainers were checked through their entry points
  and shared split validation. No production training was performed.
- One-deal runs exercised the bidding cache and integrated verifier, belief
  head-to-head, full evaluation and scaling benchmark. The regenerated HTML
  matched the checked-in file. The slide changes were checked as XML, without
  visual review. The separate paper and hosted page were outside this run.

## Timing

Each cell lists two process medians in run order for that version. Each process
warmed the case once, then ran 51 instant or seven searched samples with one
worker. The rollout budgets were 0.5 s. The exact budget was 1 s. Fixed work
uses 60 and 25 ms per scheduling clock read for opening and midgame respectively.

| Case | Baseline | Revision |
| --- | ---: | ---: |
| Bid, ms | 1.577 / 1.476 | 1.497 / 1.579 |
| Double, ms | 0.801 / 0.804 | 0.805 / 0.805 |
| Instant play, ms | 32.50 / 33.22 | 32.66 / 33.78 |
| Opening, worlds/s | 34.3 / 32.9 | 33.6 / 32.8 |
| Midgame, worlds/s | 133.7 / 130.1 | 124.9 / 141.8 |
| Exact, ms | 17.11 / 18.03 | 17.60 / 17.64 |
| Peak RSS, MiB | 486 / 471 | 470 / 468 |
| Fixed opening, 25 worlds, ms | 579 / 589 | 595 / 593 |
| Fixed midgame, 235 worlds, ms | 1,717 / 1,957 | 1,808 / 1,722 |
| Fixed run peak RSS, MiB | 616 / 614 | 641 / 659 |

Fixed opening latency increased slightly and fixed-run peak memory rose by
25–45 MiB. Midgame throughput varied between runs. These samples cover one
position per case on shared hardware. They cannot guarantee equal performance
on other positions or machines.

## Reproduce

Use a fresh directory inside a CPU allocation with four cores and 8 GiB.
The baseline needs its own evaluation module for the original game class.
Run the scripts by path so each package resolves from the intended checkout.

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
make -C cpp
.venv/bin/pytest -q -rs
mkdir -p build
out=$(mktemp -d build/audit.XXXXXX)
mkdir "$out/base"
git archive 2cc2fe4 doudizhu_ai research/eval_suite.py | tar -x -C "$out/base"
ln -s "$PWD/weights" "$out/base/weights"
ln -s "$PWD/cpp" "$out/base/cpp"
for version in base current; do
    PYTHONPATH="$PWD/$out/$version:$PWD" .venv/bin/python scripts/check_decisions.py > "$out/$version.jsonl"
done
cmp "$out/base.jsonl" "$out/current.jsonl"
for mode in fixed wall; do
    flag=""
    if [ "$mode" = fixed ]; then flag=--fixed; fi
    i=0
    for version in base current current base; do
        i=$((i + 1))
        PYTHONPATH="$PWD/$out/$version:$PWD" .venv/bin/python scripts/bench_decisions.py $flag \
            --samples "$out/$mode-$version-$i.json"
    done
done
.venv/bin/python -m research.eval_suite eval --label audit --suite research/endgame_dev100.json \
    --mode endgame --limit 8 --budget 0.5 --seed 42 --procs 4 --json-out "$out/pairs.json"
```

See [research instructions](../../research/README.md) for generation, training
and reporting commands.
