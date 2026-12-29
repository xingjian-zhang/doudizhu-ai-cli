"""Offline diagnostics. Only the evaluator sees the actual hidden cards."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import statistics

from research import report_eval as bench
from research.eval_suite import POSITIONS, game_from_deal, choose_resnet_action
from research.provenance import write_json
from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.root_blend import score_play_root
from doudizhu_ai.search import (
    _play_payload,
    _eval_play_world_batch,
    _position_unit,
    _RolloutMove,
)
from doudizhu_ai.state import GameState

EVENTS = ("BJ", "RJ", "2", "AA", "bomb", "rocket")
SAMPLERS = ("uniform", "rules", "learned")


def events(hand):
    counts = Counter(hand)
    return [
        20 in counts,
        30 in counts,
        17 in counts,
        counts[14] >= 2,
        4 in counts.values(),
        20 in counts and 30 in counts,
    ]


def forecasts(state, target, seed, n=128):
    output = {}
    for name in SAMPLERS:
        hands, info = sample_determinizations(
            state, n, random.Random(seed), config=bench.configs[name]
        )
        output[name] = [
            sum(col) / n for col in zip(*(events(w[target]) for w in hands))
        ]
        output[name + "_backend"] = info["belief_backend"]
    return output


def replay(item):
    idx, deal = item
    game = game_from_deal(deal)
    rows = []
    while True:
        state = game.to_state()
        if idx < 4 or game.turns % 6 == idx % 6:
            target = POSITIONS[(POSITIONS.index(game.pos) + 1) % 3]
            row = dict(
                deal=idx,
                turn=game.turns,
                seat=game.pos,
                target=target,
                left=sum(state.cards_left.values()),
                truth=events(game.hands[target]),
                **forecasts(state, target, 1000 * idx + game.turns),
            )
            if idx < 4:
                row.update(state=state.to_dict(), actual=list(game.hands[target]))
            rows.append(row)
        move = choose_resnet_action(state, bench.raw)
        if game.step(move):
            return rows


def calibration(rows):
    results = {}
    for name in SAMPLERS:
        losses = [[(p - y) ** 2 for p, y in zip(r[name], r["truth"])] for r in rows]
        by_event = dict(zip(EVENTS, map(statistics.mean, zip(*losses))))
        bins = [[] for _ in range(10)]
        for r in rows:
            for p, y in zip(r[name], r["truth"]):
                bins[min(9, int(p * 10))].append((p, int(y)))
        results[name] = dict(
            brier=by_event,
            mean=statistics.mean(by_event.values()),
            bins=[[len(b), *map(statistics.mean, zip(*b))] for b in bins],
            backends=dict(Counter(r[name + "_backend"] for r in rows)),
        )
    return dict(count=len(rows), models=results)


def evaluate(state, moves, n, seed):
    worlds, _ = sample_determinizations(
        state, n, random.Random(seed), config=bench.configs["learned"]
    )
    payload = _play_payload(state, solve_leaves=False)
    return [
        row
        for i in range(0, n, 32)
        for row in _eval_play_world_batch(
            payload, worlds[i : i + 32], moves, "adp", registry=bench.model
        )
    ]


def compare(task):
    idx, source = task
    state = GameState.from_dict(source["state"])
    priors = score_play_root(
        state, bench.model, legal_actions(state.hand, state.last_move)
    )
    top, value = max(priors, key=lambda it: it[1])
    chosen = source["result"]["best_action"]["cards"]
    if top == chosen:
        return None
    alternative = next(s for a, s in priors if a == chosen)
    moves = [top, chosen]
    # Match the live prior and uncertainty floor before normalizing for display.
    factor = _position_unit(state) * state.base_score
    unit = factor * 2**state.bomb_count
    rows = evaluate(state, moves, 768, 310000 + idx)
    diffs = [(b[0] - a[0]) / unit for a, b in rows]
    mean = statistics.mean(diffs)
    se = statistics.stdev(diffs) / len(rows) ** 0.5
    train = evaluate(state, moves, 192, 750000 + idx)
    first = _RolloutMove(top, value)
    other = _RolloutMove(chosen, alternative)
    m = 22 if state.position == "landlord" else 20
    points = []
    for i, (a, b) in enumerate(train, 1):
        other.count = i
        other.differences.append(b[0] - a[0])
        other.win_differences.append(b[1] - a[1])
        if i % 8 == 0:
            d = other.mean_difference() / unit
            independent = (
                statistics.mean(
                    (train[j + 96][1][0] - train[j][0][0]) / unit for j in range(i)
                )
                if i <= 96
                else None
            )
            points.append(
                dict(
                    n=i,
                    difference=d,
                    se=statistics.stdev(other.differences) / math.sqrt(i) / unit,
                    independent=independent,
                    weighted=(i * d + m * 8 * factor / unit * (alternative - value))
                    / (i + m),
                    switch=other.rank(first, 8 * factor, m, 0.045 * factor) > 0,
                )
            )
    a, b = zip(*rows)
    variance = sum(statistics.variance(x[0] / unit for x in col) for col in (a, b))
    return dict(
        source=source,
        moves=moves,
        points=points,
        mean=mean,
        se=se,
        independent_variance=variance,
        paired_variance=statistics.variance(diffs),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--procs", type=int, default=8)
    args = parser.parse_args()
    with mp.get_context("spawn").Pool(args.procs, bench.initialize) as pool:
        if args.traces:
            records = [
                r
                for i in range(48)
                for r in json.loads((args.traces / f"learned-{i}.json").read_text())
                if r["result"]["strategy_used"] == "pimc_rollout"
            ]
            cases = [c for c in pool.map(compare, enumerate(records), chunksize=1) if c]
            write_json(args.out, cases)
            print(len(cases), "changes from the blended prior")
        else:
            items = bench.deals(2026122903, 180)
            rows = sum(pool.map(replay, enumerate(items)), [])
            write_json(args.out, rows)
            groups = {
                "all": rows,
                **{p: [r for r in rows if r["seat"] == p] for p in POSITIONS},
                "early": [r for r in rows if r["left"] > 36],
                "middle": [r for r in rows if 18 < r["left"] <= 36],
                "late": [r for r in rows if r["left"] <= 18],
            }
            write_json(
                args.out.with_suffix(".metrics.json"),
                {k: calibration(v) for k, v in groups.items()},
            )
            print(len(rows), "positions")


if __name__ == "__main__":
    main()
