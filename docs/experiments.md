# Engine verification runs

| Date | Run | Purpose | Outcome |
| --- | --- | --- | --- |
| 2026-12-29 | [bench-hidden-hands](experiments/2026-12-29_bench-hidden-hands.md) | Compare six settings against the same opponent | Learned sampling gained 0.14075 points per game over rules (paired SE 0.01902) on 2,000 deals. |
| 2026-12-29 | [bench-search-followup](experiments/2026-12-29_bench-search-followup.md) | Test hidden-hand inference head to head and at fixed sample counts | +0.119 per game over 2,000 paired deals. Three continuation policies agreed on the direction over 1,858 decisions. |
| 2026-12-29 | [bench-belief-mixture](experiments/2026-12-29_bench-belief-mixture.md) | Check the 5% mixture selected on development deals | −0.00450 ± 0.00501 paired SE on 2,000 fresh deals. |
| 2026-12-28 | [bench-engine-audit](experiments/2026-12-28_bench-engine-audit.md) | Verify the wider repository refactor against 2cc2fe4 | 716 identical records, three byte-identical regenerated suites and 243 passing tests. |
| 2026-12-28 | [bench-search-refactor](experiments/2026-12-28_bench-search-refactor.md) | Check the search refactor against 2cc2fe4 | 466 matching play responses under controlled conditions. Wall-clock throughput varied. |

## Check the December 29 experiments

Run from the repository root with Python 3.10 or newer. The checker uses only the standard library. Omit `--summary` for JSON with additional diagnostics.

```sh
python research/report_check.py --summary
```

Each batch below uses a separate deal seed. In whole games, one observation is the mean of the two scores after swapping sides, in points per farmer. For comparisons against raw ResNet, subtract the two settings' scores on each deal before computing the standard error. The direct match already reports the learned sampler's score against its opponent.

| Data | Deal seed | What the rows represent |
| --- | --- | --- |
| [Six settings](experiments/report-20261229.csv) · [metadata](experiments/report-20261229.json) | 2026122901 | 2,000 deals × 2 sides × 6 settings against raw ResNet. Compare `learned` with `rules` or `uniform` at one second per move with both exact paths disabled. |
| [Direct match](experiments/duel.csv) · [metadata](experiments/duel.json) | 2026122905 | 2,000 deals × 2 sides. Learned vs uniform at one second per move. |
| [Mixture](experiments/mixture-scores.csv) · [metadata](experiments/mixture-summary.json) | 2026122902 | 2,000 deals × 2 sides × 2 settings at 250 ms against raw ResNet. Only 5% vs 0% was tested after the [pilot](policy-notes.md). |
| [Fixed draws](experiments/fixed.csv) · [small network](experiments/fixed-student.csv) · [ResNet](experiments/fixed-resnet.csv) | 2026122906 | 1,858 eligible positions out of 2,000 deals. Each policy evaluates the same positions with 96 draws per choice. Scores measure changing one decision. |
| [Hidden-card events](experiments/exact-events.csv) | 2026122903 | 180 deals. Average the Brier scores of undetermined events within each deal before averaging across deals. |

The one-second search comparisons enable the bundled root blend. They do not reproduce the historical v1.0 vs v0.0 match or isolate Transformer architecture. The linked run notes give commands, controls and limitations for each experiment. Wall-clock reruns may complete different numbers of simulations.
