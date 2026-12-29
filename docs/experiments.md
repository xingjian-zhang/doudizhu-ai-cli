# Engine verification runs

| Date | Run | Purpose | Outcome |
| --- | --- | --- | --- |
| 2026-12-29 | [bench-belief-mixture](experiments/2026-12-29_bench-belief-mixture.md) | Verify the 5% development result | −0.00450 ± 0.00501 paired SE on 2,000 fresh deals. |
| 2026-12-28 | [bench-search-refactor](experiments/2026-12-28_bench-search-refactor.md) | Check the search refactor against 2cc2fe4 | 466 matching play responses under controlled conditions. Wall-clock throughput varied. |
| 2026-12-28 | [bench-engine-audit](experiments/2026-12-28_bench-engine-audit.md) | Verify the wider repository refactor against 2cc2fe4 | 716 identical records, three byte-identical regenerated suites and 243 passing tests. |
| 2026-12-29 | [bench-hidden-hands](experiments/2026-12-29_bench-hidden-hands.md) | Separate sampling, search and perfect-information solving | Six paired configurations and independent decision replays. |
| 2026-12-29 | [bench-search-followup](experiments/2026-12-29_bench-search-followup.md) | Test hidden-hand inference head to head and at fixed sample counts | +0.119 per game over 2,000 paired deals. Three continuation policies agreed on the direction over 1,858 decisions. |
