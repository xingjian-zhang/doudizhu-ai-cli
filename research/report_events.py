"""Recheck the six Brier questions against exact uniform probabilities."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from math import comb
from pathlib import Path
import statistics
import sys

from doudizhu_ai.belief import _sampling_pool
from research import report_eval as bench
from research.report_diagnostics import EVENTS, events
from research.report_duel import estimate

METHODS = ("exact", "uniform", "rules", "learned")


def event_probs(pool: list[int], need: int, locked: list[int]) -> list[float]:
    """Count subsets of physical cards. The recipient already holds locked."""
    size = len(pool)
    total = comb(size, need)
    free = Counter(pool)
    held = Counter(locked)

    def at_least(rank, threshold=1):
        n = free[rank]
        return (
            sum(
                comb(n, k) * comb(size - n, need - k)
                for k in range(min(n, need) + 1)
                if k + held[rank] >= threshold
            )
            / total
        )

    # Count all selections that avoid a four of a kind, one rank at a time.
    ways = [1] + [0] * need
    for rank in sorted(free.keys() | held.keys()):
        n = free[rank]
        following = [0] * (need + 1)
        for have, count in enumerate(ways):
            for k in range(min(n, need - have, 3 - held[rank]) + 1):
                following[have + k] += count * comb(n, k)
        ways = following
    bomb = (total - ways[need]) / total

    missing = [rank for rank in (20, 30) if not held[rank]]
    rocket = 0.0
    if need >= len(missing) and all(free[r] for r in missing):
        rocket = comb(size - len(missing), need - len(missing)) / total
    return [at_least(20), at_least(30), at_least(17), at_least(14, 2), bomb, rocket]


def replay(rows):
    """Match the saved predictions to the exact public history before scoring."""
    saved = {(r["deal"], r["turn"]): r for r in rows}
    if len(saved) != len(rows):
        raise ValueError("duplicate position")
    bench.initialize()
    seats = bench.suite.POSITIONS
    for i, deal in enumerate(bench.deals(2026122903, 180)):
        game = bench.suite.game_from_deal(deal)
        while True:
            s = game.to_state()
            if i < 4 or game.turns % 6 == i % 6:
                record = saved.pop((i, game.turns))
                seat = seats.index(game.pos)
                target, other = seats[(seat + 1) % 3], seats[(seat + 2) % 3]
                pool, locked, need, _ = _sampling_pool(s, target, other)
                probs = event_probs(pool, need, locked if target == "landlord" else [])
                if (
                    record["seat"] != game.pos
                    or record["target"] != target
                    or record["left"] != sum(s.cards_left.values())
                    or record["truth"] != events(game.hands[target])
                ):
                    raise ValueError("different position on replay")
                yield dict(**record, exact=probs)
            if game.step(bench.suite.choose_resnet_action(s, bench.raw)):
                break
    if saved:
        raise ValueError("unmatched predictions")


def audit(rows, path):
    by_deal = defaultdict(list)
    certain = 0
    late_known = late_all = 0
    for row in rows:
        late = row["left"] <= 18
        late_all += len(EVENTS) if late else 0
        for j, name in enumerate(EVENTS):
            y = int(row["truth"][j])
            if row["exact"][j] in (0, 1):
                if any(row[m][j] != y for m in METHODS):
                    raise ValueError(f"inconsistent public event {name}")
                certain += 1
                late_known += int(late)
                continue
            by_deal[row["deal"]].append([(row[m][j] - y) ** 2 for m in METHODS])
    if set(by_deal) != set(range(180)):
        raise ValueError("incomplete deals")
    averages = []
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["deal", "questions", *METHODS])
        for i, records in sorted(by_deal.items()):
            averages.append(
                [statistics.mean(col) for col in zip(*records, strict=True)]
            )
            writer.writerow([i, len(records), *averages[-1]])
    return dict(
        determined=certain,
        late=dict(questions=late_all, determined=late_known),
        uncertain=sum(map(len, by_deal.values())),
        average=dict(zip(METHODS, map(statistics.mean, zip(*averages)), strict=True)),
        improvement=estimate([r[0] - r[3] for r in averages]),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            audit(replay(json.loads(Path(sys.argv[1]).read_text())), Path(sys.argv[2]))
        )
    )
