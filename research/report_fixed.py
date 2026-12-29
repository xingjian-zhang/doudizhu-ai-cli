"""Compare decisions at one pre-outcome position per deal, without a wall clock."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import multiprocessing as mp
from pathlib import Path
import random
import statistics

from research import report_eval as bench
from research.report_duel import estimate, fresh, verify_backend
from research.report_replay import finish
from research.provenance import write_json
from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.root_blend import score_play_root
from doudizhu_ai.search import (
    _eval_play_world_batch,
    _play_payload,
    _position_unit,
    _RolloutMove,
    _select_top_k_candidates,
)
from doudizhu_ai.simulation import game_from_deal, choose_resnet_action

METHODS = ("prior", "uniform", "learned", "uniform_mean", "learned_mean")


def candidates(state):
    actions = legal_actions(state.hand, state.last_move)
    if len(actions) < 2 or any(len(a) == len(state.hand) for a in actions):
        return []
    scores = sorted(score_play_root(state, bench.model, actions), key=lambda x: -x[1])
    farmer = state.position != "landlord"
    return _select_top_k_candidates(
        scores,
        len(state.hand),
        6 if farmer else 4,
        gap_cutoff=0.075 if farmer else 0.055,
        special_margin=0.035,
    )


def choose_position(idx, deal):
    """Start after 6–17 public actions. No filtering on search or future results."""
    game = game_from_deal(deal)
    while True:
        state = game.to_state()
        if game.turns >= 6 + idx % 12:
            selected = candidates(state)
            if len(selected) >= 2:
                return game, selected
        if game.step(choose_resnet_action(state, bench.raw)):
            return None


def rank(state, selected, rows):
    moves = [_RolloutMove(a, prior) for a, prior in selected]
    for row in rows:
        for move, (score, won) in zip(moves, row, strict=True):
            move.score += score
            move.count += 1
            move.differences.append(score - row[0][0])
            move.win_differences.append(won - row[0][1])
    unit = state.base_score * _position_unit(state)
    prior_n = 22 if state.position == "landlord" else 20
    ranks = [m.rank(moves[0], 8 * unit, prior_n, 0.045 * unit) for m in moves]
    means = [m.score / m.count / unit for m in moves]
    return (
        max(range(len(moves)), key=ranks.__getitem__),
        max(range(len(moves)), key=means.__getitem__),
        means,
    )


def compare(state, selected, idx, policy):
    """Only the public state and fixed candidates can reach either sampler."""
    model = bench.raw if policy == "resnet" else bench.model
    choices = {"prior": 0}
    predictions = {}
    actions = [a for a, prior in selected]
    for name in ("uniform", "learned"):
        worlds, info = sample_determinizations(
            state, 96, random.Random(420000 + idx), config=bench.configs[name]
        )
        verify_backend(name, info["belief_backend"])
        payload = _play_payload(state, solve_leaves=False)
        rows = [
            row
            for k in range(0, 96, 32)
            for row in _eval_play_world_batch(
                payload, worlds[k : k + 32], actions, policy, registry=model
            )
        ]
        if len(rows) != 96:
            raise ValueError("incomplete samples")
        choices[name], choices[name + "_mean"], predictions[name] = rank(
            state, selected, rows
        )
    return choices, predictions


def run(item):
    idx, deal, policy = item
    position = choose_position(idx, deal)
    if position is None:
        return dict(idx=idx, skipped=True)
    game, selected = position
    choices, predictions = compare(game.to_state(), selected, idx, policy)
    # Reveal only after all five choices have been frozen. Cache repeated choices.
    scores = {
        i: finish(game, selected[i][0], game.pos)["score"]
        for i in sorted(set(choices.values()))
    }
    return dict(
        idx=idx,
        turn=game.turns,
        seat=game.pos,
        left=sum(map(len, game.hands.values())),
        bombs=game.bomb_count,
        actions=[a for a, _ in selected],
        predicted=predictions,
        choices=choices,
        scores={k: scores[i] for k, i in choices.items()},
    )


def summarize(rows, count):
    if sorted(r["idx"] for r in rows) != list(range(count)):
        raise ValueError("missing or repeated deals")
    used = [r for r in rows if not r.get("skipped")]

    def contrast(a, b):
        ds = [r["scores"][a] - r["scores"][b] for r in used]
        return dict(
            **estimate(ds),
            disagree=sum(r["choices"][a] != r["choices"][b] for r in used),
            better=sum(v > 0 for v in ds),
            worse=sum(v < 0 for v in ds),
        )

    return dict(
        n=len(used),
        skipped=count - len(used),
        seats=dict(Counter(r["seat"] for r in used)),
        candidates=statistics.mean(len(r["actions"]) for r in used),
        differences={
            a + "-" + b: contrast(a, b)
            for a, b in [
                ("learned", "uniform"),
                ("learned", "prior"),
                ("uniform", "prior"),
                ("learned", "learned_mean"),
                ("uniform", "uniform_mean"),
                ("learned_mean", "uniform_mean"),
                ("learned_mean", "prior"),
                ("uniform_mean", "prior"),
            ]
        },
    )


def export(output, rows):
    fields = ["deal", "seat", "turn", "cards", "candidates", "bombs"]
    with output.with_suffix(".csv").open("x", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(
            fields + [m + "_" + v for m in METHODS for v in ("choice", "score")]
        )
        for r in rows:
            if r.get("skipped"):
                table.writerow(
                    [r["idx"], "skipped"] + [""] * (len(fields) + 2 * len(METHODS) - 2)
                )
            else:
                table.writerow(
                    [
                        r["idx"],
                        r["seat"],
                        r["turn"],
                        r["left"],
                        len(r["actions"]),
                        r["bombs"],
                    ]
                    + [r[k][m] for m in METHODS for k in ("choices", "scores")]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2026122906)
    p.add_argument("--policy", choices=["adp", "resnet", "student"], default="adp")
    args = p.parse_args()
    deals = fresh(args.seed, args.count)
    rows = []
    with (
        mp.get_context("spawn").Pool(args.procs, bench.initialize) as pool,
        args.output.with_suffix(".jsonl").open("x") as log,
    ):
        jobs = ((i, d, args.policy) for i, d in enumerate(deals))
        for row in pool.imap_unordered(run, jobs):
            rows.append(row)
            print(json.dumps(row), file=log, flush=True)
            if len(rows) % 200 == 0:
                print(len(rows), "/", args.count, flush=True)
    rows.sort(key=lambda r: r["idx"])
    summary = summarize(rows, args.count)
    export(args.output, rows)
    write_json(
        args.output.with_suffix(".json"),
        dict(seed=args.seed, policy=args.policy, **summary),
    )
    print(json.dumps(summary))
