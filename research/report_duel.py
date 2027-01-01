"""Direct, side-swapped match with matched clocks and no exact solving."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
import statistics
import time

from research import eval_suite as suite
from research import report_eval as bench
from research.provenance import digest, write_json

NAMES = {"learned": "neural_transformer_ar", "uniform": "rule_v0_uniform"}


def estimate(data):
    mean = statistics.mean(data)
    se = statistics.stdev(data) / math.sqrt(len(data))
    return dict(n=len(data), mean=mean, se=se, ci=[mean - 1.96 * se, mean + 1.96 * se])


def verify_backend(agent, backend):
    if backend not in (NAMES[agent], "deterministic"):
        raise ValueError(f"Unexpected {agent} backend {backend}")


def run(task):
    costs = {k: Counter() for k in NAMES}

    def move(agent, state, budget, k, seed):
        start = time.monotonic()
        result = bench.search_play(
            state,
            bench.model,
            **bench.options(agent, budget),
            top_k=k,
            workers=1,
            seed=seed,
            belief_config=bench.configs[agent],
        )
        counts = costs[agent]
        counts["seconds"] += time.monotonic() - start
        counts["turns"] += 1
        strategy = result["strategy_used"]
        counts[strategy] += 1
        if strategy == "pimc_rollout":
            stats = result["stats"]
            backend = stats["belief"]["belief_backend"]
            verify_backend(agent, backend)
            counts[backend] += 1
            counts["worlds"] += stats["worlds_evaluated"]
        elif strategy not in {"forced_single_legal", "base_resnet"}:
            raise ValueError(strategy)
        return result["best_action"]["cards"], result

    pair = suite.play_pair(task, move)
    return dict(
        idx=task["idx"], costs=costs, **{s: pair[s]["unit_score"] for s in bench.SIDES}
    )


def deal_key(d):
    return tuple(tuple(sorted(d[p])) for p in suite.POSITIONS)


def fresh(seed, count):
    deals = bench.deals(seed, count)
    seen = {deal_key(d) for d in bench.deals(2026122901, 2000)}
    for d in deals:
        key = deal_key(d)
        if key in seen:
            raise ValueError("duplicate deal")
        seen.add(key)
    return deals


def schedule(deals, args):
    return [
        dict(
            idx=i,
            item=d,
            is_endgame=False,
            seed=42,
            cand_agent="learned",
            opp_agent="uniform",
            budget_sec=args.budget,
            top_k=6,
        )
        for i, d in enumerate(deals)
        if i % args.parts == args.part
    ]


def execute(args):
    deals = fresh(args.seed, args.count)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "deals.json", deals)
    meta = dict(
        count=args.count,
        seed=args.seed,
        move_seed=42,
        budget=args.budget,
        parts=args.parts,
        part=args.part,
        procs=args.procs,
        deals=digest(args.output / "deals.json"),
        weights={
            str(p): digest(p) for p in sorted(Path("weights").rglob("*")) if p.is_file()
        },
    )
    write_json(args.output / "meta.json", meta)
    jobs = schedule(deals, args)
    with (
        mp.get_context("spawn").Pool(args.procs, bench.initialize) as pool,
        (args.output / "rows.jsonl").open("x") as out,
    ):
        for n, row in enumerate(pool.imap_unordered(run, jobs), 1):
            print(json.dumps(row), file=out, flush=True)
            if n % 100 == 0 or n == len(jobs):
                print(n, "/", len(jobs), flush=True)


def summarize(rows, count):
    rows = sorted(rows, key=lambda r: r["idx"])
    if [r["idx"] for r in rows] != list(range(count)):
        raise ValueError("missing or repeated pairs")
    timing = {}
    for agent, backend in NAMES.items():
        costs = Counter()
        for row in rows:
            costs.update(row["costs"][agent])
        if not costs[backend]:
            raise ValueError("missing sampler")
        timing[agent] = dict(
            costs,
            mean_seconds=costs["seconds"] / costs["turns"],
            mean_worlds=costs["worlds"] / costs["pimc_rollout"],
        )

    def paired(fn):
        return estimate([sum(fn(r[s]) for s in bench.SIDES) / 2 for r in rows])

    return dict(
        score=paired(float),
        win_rate=paired(lambda x: x > 0),
        by_side={s: estimate([r[s] for r in rows]) for s in bench.SIDES},
        timing=timing,
    )


def merge(args):
    rows = []
    common = None
    for folder in args.merge:
        meta = json.loads((folder / "meta.json").read_text())
        if digest(folder / "deals.json") != meta["deals"]:
            raise ValueError("deals changed")
        part = meta.pop("part")
        if common is not None and meta != common:
            raise ValueError("incompatible metadata")
        common = meta
        with (folder / "rows.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                if row["idx"] % meta["parts"] != part:
                    raise ValueError("wrong shard")
                rows.append(row)
    result = summarize(rows, common["count"])
    print(json.dumps(result))
    write_json(args.output.with_suffix(".json"), dict(meta=common, **result))
    with args.output.with_suffix(".csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["deal", *bench.SIDES])
        for r in sorted(rows, key=lambda row: row["idx"]):
            w.writerow([r["idx"], *(r[s] for s in bench.SIDES)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--budget", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026122905)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--merge", nargs="+", type=Path)
    args = p.parse_args()
    if not 0 <= args.part < args.parts <= args.count or args.budget <= 0.05:
        p.error("invalid shard or budget")
    if args.merge:
        merge(args)
    else:
        execute(args)
