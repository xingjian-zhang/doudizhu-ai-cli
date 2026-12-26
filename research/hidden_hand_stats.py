#!/usr/bin/env python3
"""Count the hidden hands that fit what a player sees before the first card is played.

For each deal in a suite and each seat, count the distinct ways to split the unseen cards between the
other two players (suits ignored, the landlord's three bottom cards known). Used in technical-report/.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

SEATS = ("landlord", "landlord_down", "landlord_up")


def count_splits(free: Counter[int], size: int) -> int:
    """Number of rank-count vectors with `size` cards drawn from the multiset `free`."""
    ways = [1] + [0] * size
    for n in free.values():
        ways = [sum(ways[t - k] for k in range(min(n, t) + 1)) for t in range(size + 1)]
    return ways[size]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default=str(Path(__file__).parent / "deals_dev100.json"))
    args = ap.parse_args()
    deals = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    for seat in SEATS:
        counts = []
        for deal in deals:
            others = [p for p in SEATS if p != seat]
            free = Counter(deal[others[0]]) + Counter(deal[others[1]])
            if seat != "landlord":
                free -= Counter(deal["three_landlord_cards"])
            # One farmer always holds 17 free cards; the rest belong to the other player.
            counts.append(count_splits(free, 17))
        print(
            f"{seat:14s} deals={len(counts)} median={statistics.median(counts):,.0f} "
            f"min={min(counts):,} max={max(counts):,} "
            f"mean_log2={statistics.mean(math.log2(c) for c in counts):.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
