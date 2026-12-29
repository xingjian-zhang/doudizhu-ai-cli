"""Paired comparisons for the Chinese essay. Run as python -m research.report_eval."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from research import eval_suite as suite
from research.provenance import digest, write_json
from doudizhu_ai.belief import BeliefConfig
from doudizhu_ai.belief_net import get_default_belief_net
from doudizhu_ai.endgame import _load_library
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_play

ARMS = ("sft", "blend", "uniform", "rules", "learned", "full")
SIDES = ("landlord", "peasants")


def deals(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    result = [suite.random_deal(rng) for _ in range(count)]
    known = set()
    for name in ("dev100", "test200"):
        for d in json.loads(Path(f"research/deals_{name}.json").read_text()):
            known.add(tuple(tuple(d[p]) for p in suite.POSITIONS))
    for d in result:
        key = tuple(tuple(d[p]) for p in suite.POSITIONS)
        if key in known:
            raise ValueError(
                "Duplicate deal or overlap with historical full-game suite"
            )
        known.add(key)
    return result


def initialize() -> None:
    global raw, model, configs
    raw = ModelRegistry(resnet_sft_dir="off", student_dir="off", root_student_dir="off")
    model = ModelRegistry(root_student_dir="bundled")
    raw.load_resnet()
    model.load_resnet()
    model.preload_root_student()
    model.load_adp()
    _load_library()
    net = get_default_belief_net()
    if net is None or model.root_student is None or not model.has_student():
        raise RuntimeError("Missing neural sampler or student")
    configs = dict(
        uniform=BeliefConfig(None, uniform=True),
        rules=BeliefConfig(None),
        learned=BeliefConfig(net),
        full=BeliefConfig(net),
    )


def options(arm: str, budget: float) -> dict:
    return dict(
        mode="auto" if arm == "full" else "pimc",
        solve_leaves=arm == "full",
        budget_sec=0 if arm == "blend" else budget,
    )


def run_pair(task: dict) -> dict:
    backends = Counter()
    trace = []
    arm = task["cand_agent"]

    def move(agent, state, budget, k, seed):
        if agent in ("resnet", "sft"):
            return suite.choose_resnet_action(
                state, raw if agent == "resnet" else model
            ), None
        result = search_play(
            state,
            model,
            **options(agent, budget),
            top_k=k,
            workers=1,
            seed=seed,
            belief_config=configs.get(agent),
        )
        stats = result["stats"]
        backend = stats.get("belief", {}).get("belief_backend")
        if backend:
            backends[backend] += 1
        if task["idx"] < 48 and agent in ("learned", "full"):
            trace.append(dict(state=state.to_dict(), seed=seed, result=result))
        return result["best_action"]["cards"], result

    pair = suite.play_pair(task, move)
    if trace:
        write_json(Path(task["directory"]) / f"{arm}-{task['idx']}.json", trace)
    return dict(arm=arm, backends=dict(backends), **pair)


def score(pair: dict) -> float:
    return sum(pair[s]["unit_score"] for s in SIDES) / 2


def summary(rows: list[dict], arms: list[str], count: int) -> dict:
    results = {}
    values = {}
    for arm in arms:
        group = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["idx"])
        if [r["idx"] for r in group] != list(range(count)):
            raise ValueError(f"Incomplete or repeated pairs in {arm}")
        values[arm] = [score(r) for r in group]
        stats = suite.summarize(group, arm, 0, {})
        results[arm] = {
            k: stats[k]
            for k in ("overall_unit_adp", "paired_se", "overall_wp", "telemetry")
        }
        backends = Counter()
        for r in group:
            backends.update(r["backends"])
        results[arm]["backends"] = dict(backends)
    differences = {}
    for a, b in (
        ("blend", "sft"),
        ("uniform", "blend"),
        ("learned", "uniform"),
        ("learned", "rules"),
        ("learned", "blend"),
        ("full", "learned"),
    ):
        if a in values and b in values:
            ds = [x - y for x, y in zip(values[a], values[b])]
            differences[f"{a}-{b}"] = [
                statistics.mean(ds),
                statistics.stdev(ds) / count**0.5,
            ]
    return dict(results=results, differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--deal-seed", type=int, default=2026122901)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=float, default=1)
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    args = parser.parse_args()
    if args.count < 2 or len(set(args.arms)) != len(args.arms) or args.budget <= 0.05:
        parser.error("need >=2 new deals, distinct arms and budget >0.05")
    items = deals(args.deal_seed, args.count)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "deals.json", items)
    meta = {
        **vars(args),
        "out": str(args.out),
        "suite_hash": digest(args.out / "deals.json"),
        "weights": {
            str(p): digest(p) for p in sorted(Path("weights").rglob("*")) if p.is_file()
        },
    }
    write_json(args.out / "meta.json", meta)
    tasks = [
        dict(
            idx=i,
            is_endgame=False,
            item=item,
            cand_agent=arm,
            opp_agent="resnet",
            budget_sec=args.budget,
            top_k=6,
            seed=args.seed,
            directory=str(args.out),
        )
        for i, item in enumerate(items)
        for arm in args.arms
    ]
    start = time.monotonic()
    rows = []
    with (
        mp.get_context("spawn").Pool(args.procs, initialize) as pool,
        (args.out / "pairs.jsonl").open("x") as f,
    ):
        for row in pool.imap_unordered(run_pair, tasks):
            rows.append(row)
            print(json.dumps(row), file=f, flush=True)
            if len(rows) % 100 == 0:
                print(
                    len(rows),
                    "/",
                    len(tasks),
                    round(time.monotonic() - start),
                    "s",
                    flush=True,
                )
    report = summary(rows, args.arms, args.count)
    write_json(args.out / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
