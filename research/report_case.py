"""How much does the advice after the landlord's ace depend on who plays next?"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
import random

from research import report_eval as bench
from research.provenance import write_json
from research.report_duel import estimate, verify_backend
from research.report_replay import finish
from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.search import _eval_play_world_batch, _play_payload
from doudizhu_ai.simulation import game_from_deal

MOVES = [[17], []]
POLICIES = ("hybrid", "student", "raw")
BATCH = 32


def example():
    game = game_from_deal(bench.deals(2026122901, 26)[25])
    prefix = [[5], [8], [10], [12], [14], [], [20], [30], [], [], [5], [9], [14]]
    for action in prefix:
        if action not in legal_actions(game.hands[game.pos], game.last_move):
            raise ValueError("wrong deal")
        game.step(action)
    assert game.pos == "landlord_down"
    assert game.hands[game.pos] == [3, 3, 6, 6, 7, 7, 7, 9, 9, 9, 10, 12, 17]
    assert game.hands["landlord"].count(17) == 2
    return game


def score(game, worlds):
    """Keep the same allocation for both moves and all three continuations."""
    state = game.to_state()
    payload = _play_payload(state, solve_leaves=False)
    hybrid, student = [
        _eval_play_world_batch(payload, worlds, MOVES, policy, registry=bench.model)
        for policy in ("adp", "student")
    ]
    result = []
    for hands, a, b in zip(worlds, hybrid, student, strict=True):
        public_game = replace(game, hands=hands)
        raw = [finish(public_game, move, game.pos) for move in MOVES]
        pair = hands["landlord"].count(17)
        result.append(
            dict(
                twos=pair,
                hybrid=[x[0] for x in a],
                student=[x[0] for x in b],
                raw=[r["score"] for r in raw],
                teammate_covers=raw[1]["history"][1][1] == [17],
            )
        )
    return result


def run(item):
    game, arm, i = item
    state = game.to_state()
    worlds, info = sample_determinizations(
        state, BATCH, random.Random(810000 + i), config=bench.configs[arm]
    )
    verify_backend(arm, info["belief_backend"])
    return [
        dict(arm=arm, idx=i * BATCH + k, **row)
        for k, row in enumerate(score(game, worlds))
    ]


def summary(rows):
    results = {}
    for arm in ("uniform", "learned"):
        group = [r for r in rows if r["arm"] == arm]
        metrics = {}
        for name in POLICIES:
            metrics[name] = estimate([r[name][1] - r[name][0] for r in group])
        metrics["raw_vs_hybrid"] = estimate(
            [
                (r["raw"][1] - r["raw"][0]) - (r["hybrid"][1] - r["hybrid"][0])
                for r in group
            ]
        )
        metrics["teammate_covers"] = sum(r["teammate_covers"] for r in group)
        metrics["landlord_twos"] = {}
        for k in range(4):
            subset = [r for r in group if r["twos"] == k]
            metrics["landlord_twos"][k] = dict(
                n=len(subset),
                **{
                    name: estimate([r[name][1] - r[name][0] for r in subset])
                    for name in POLICIES
                    if len(subset) > 1
                },
            )
        results[arm] = metrics
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--batches", type=int, default=128)
    args = p.parse_args()
    game = example()
    jobs = [
        (game, name, i) for i in range(args.batches) for name in ("uniform", "learned")
    ]
    rows = []
    with mp.get_context("spawn").Pool(args.procs, bench.initialize) as pool:
        for batch in pool.imap(run, jobs):
            rows.extend(batch)
            if len(rows) % 1024 == 0:
                print(len(rows), flush=True)
    bench.initialize()
    actual = score(game, [game.hands])[0]
    assert actual["raw"] == [2, -2]
    results = summary(rows)
    write_json(args.output.with_suffix(".json"), dict(actual=actual, **results))
    with args.output.with_suffix(".csv").open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ["sampler", "index", "twos", "teammate_covers_raw"]
            + [p + "_" + m for p in POLICIES for m in ("two", "pass")]
        )
        for r in rows:
            out.writerow(
                [r["arm"], r["idx"], r["twos"], int(r["teammate_covers"])]
                + [x for p in POLICIES for x in r[p]]
            )
    print(json.dumps(dict(actual=actual, **results)))
