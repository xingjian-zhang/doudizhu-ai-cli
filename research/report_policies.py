"""Two experimental policies for the essay, isolated from production defaults."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import statistics
import time

from research import eval_suite as suite
from research.provenance import write_json
from doudizhu_ai.belief import BeliefConfig
from doudizhu_ai.belief_net import get_default_belief_net
from doudizhu_ai.belief_transformer_v2 import build_features_v3_single_np
from doudizhu_ai.cards import is_bomb_or_rocket, legal_actions
from doudizhu_ai.root_blend import blend_root_scores
from doudizhu_ai.search import search_play
import numpy as np


class Mixture:
    """Mix complete allocations, not per-rank marginals. Uses search's random.Random."""

    def __init__(self, net, alpha: float):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha out of range")
        self.net, self.alpha, self.temperature = net, alpha, net.temperature

    def sample_worlds_v2_np(self, *, canon, n_samples, rng, **kwargs):
        samples, ess = self.net.sample_worlds_v2_np(
            canon=canon, n_samples=n_samples, rng=rng, **kwargs
        )
        replace = [i for i in range(n_samples) if rng.random() < self.alpha]
        if replace:
            _, _, _, pool, need, _ = build_features_v3_single_np(
                canon["seat"],
                canon["my_hand"],
                canon["played"],
                canon["bottom"],
                canon["seq32"],
                canon["cards_left"],
            )
            cards = np.repeat(np.arange(15), pool.astype(int)).tolist()
            for i in replace:
                samples[i] = np.bincount(rng.sample(cards, int(need)), minlength=15)
        return samples, ess  # Base model diagnostic, unused in this comparison.


def seconds(gap, disagree, bomb, remaining):
    if gap > 0.075:
        return 0
    if disagree and bomb:
        return 2
    if disagree or (bomb and gap <= 0.01):
        return 1
    if gap <= 0.01:
        return 0.5
    return 0.1 if remaining <= 22 or gap > 0.03 else 0.25


def allocate(state, model):
    actions = legal_actions(state.hand, state.last_move)
    if len(actions) == 1 or any(len(a) == len(state.hand) for a in actions):
        return 0
    raw = model.score_actions_resnet(state, actions)
    top = max(raw, key=lambda x: x[1])[0]
    a, b = sorted(blend_root_scores(state, model, raw), key=lambda x: -x[1])[:2]
    return seconds(
        a[1] - b[1],
        top != a[0],
        any(is_bomb_or_rocket(x[0]) for x in (a, b)),
        sum(state.cards_left.values()),
    )


def initialize():
    global configs
    import os

    os.environ["DOUDIZHU_ROOT_STUDENT_DIR"] = "bundled"
    suite._init_worker()
    net = get_default_belief_net()
    if net is None:
        raise RuntimeError("missing sampler")
    configs = {a: BeliefConfig(Mixture(net, a) if a else net) for a in configs_alpha()}


def run(task):
    times = []

    def move(agent, state, budget, k, seed):
        if agent == "resnet":
            return suite.choose_resnet_action(state, suite._ORIG_REG), None
        start = time.perf_counter()
        if agent == "adaptive":
            budget = max(
                0, allocate(state, suite._CUR_REG) - (time.perf_counter() - start)
            )
        res = search_play(
            state,
            suite._CUR_REG,
            budget_sec=budget,
            workers=1,
            top_k=k,
            seed=seed,
            belief_config=configs[task["alpha"]],
        )
        times.append(time.perf_counter() - start)
        return res["best_action"]["cards"], res

    return task["cand_agent"], suite.play_pair(task, move), times


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--procs", type=int, default=8)
    args = p.parse_args()
    deals = json.loads(Path("research/deals_dev100.json").read_text())
    settings = [("adaptive", 0, 0)] + [(str(a), a, 0.25) for a in configs_alpha()]
    settings.append(("fixed-450ms", 0, 0.45))
    tasks = [
        dict(
            idx=i,
            item=d,
            is_endgame=False,
            top_k=6,
            seed=42,
            cand_agent=name,
            opp_agent="resnet",
            alpha=a,
            budget_sec=b,
        )
        for i, d in enumerate(deals)
        for name, a, b in settings
    ]
    with mp.get_context("spawn").Pool(args.procs, initialize) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    results = {}
    for name, _, _ in settings:
        pairs = [pair for label, pair, t in rows if label == name]
        times = [v for label, pair, t in rows if label == name for v in t]
        stats = suite.summarize(pairs, name, sum(times), dict(seed=42))
        results[name] = dict(
            adp=stats["overall_unit_adp"],
            se=stats["paired_se"],
            mean=statistics.mean(times),
            p95=float(np.quantile(times, 0.95)),
            pairs=pairs,
        )
        print(name, {k: v for k, v in results[name].items() if k != "pairs"})
    write_json(args.output, results)


def configs_alpha():
    return 0, 0.05, 0.1, 0.2


if __name__ == "__main__":
    main()
