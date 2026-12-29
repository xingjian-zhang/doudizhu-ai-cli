"""Single pre-specified 5% mixture check. Reuse the unchanged development policies."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import statistics

from research import report_policies as policy
from research.provenance import digest, write_json

ARMS = ("0", "0.05")
SIDES = ("landlord", "peasants")


def key(d):
    return tuple(tuple(sorted(d[s])) for s in policy.suite.POSITIONS)


def sample(seed, count):
    seen = set()
    for name in ("dev100", "test200"):
        for d in json.loads(Path(f"research/deals_{name}.json").read_text()):
            seen.add(key(d))
    for prior in (2026122901, 2026122905, 2026122906):
        rng = random.Random(prior)
        seen.update(key(policy.suite.random_deal(rng)) for _ in range(2000))
    rng = random.Random(seed)
    for i in range(count):
        deal = policy.suite.random_deal(rng)
        if key(deal) in seen:
            raise ValueError("duplicate deal")
        seen.add(key(deal))
        yield deal


def jobs(deals):
    for i, d in enumerate(deals):
        for name in ARMS if i % 2 == 0 else ARMS[::-1]:
            yield dict(
                idx=i,
                item=d,
                seed=42,
                is_endgame=False,
                top_k=6,
                cand_agent=name,
                opp_agent="resnet",
                alpha=float(name),
                budget_sec=0.25,
            )


def summarize(rows, n):
    if sorted(rows) != sorted((i, arm) for i in range(n) for arm in ARMS):
        raise ValueError("missing pairs")
    diff = []
    for i in range(n):
        a, b = (rows[i, k] for k in ARMS)
        diff.append(sum(b[s]["unit_score"] - a[s]["unit_score"] for s in SIDES) / 2)
    m = statistics.mean(diff)
    se = statistics.stdev(diff) / math.sqrt(n)
    return dict(
        n=n,
        mean=m,
        se=se,
        ci=[m - 1.96 * se, m + 1.96 * se],
        positive=sum(x > 0 for x in diff),
        negative=sum(x < 0 for x in diff),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    folder = args.folder
    folder.mkdir(exist_ok=False, parents=True)
    seed, n = (41231, 4) if args.smoke else (2026122902, 2000)
    deals = list(sample(seed, n))
    write_json(folder / "deals.json", deals)
    times = {k: [] for k in ARMS}
    rows = {}
    with (
        mp.get_context("spawn").Pool(args.procs, policy.initialize) as pool,
        (folder / "rows.jsonl").open("x") as f,
    ):
        for name, row, t in pool.imap_unordered(policy.run, jobs(deals)):
            k = row["idx"], name
            if k in rows:
                raise ValueError("duplicate result")
            rows[k] = row
            times[name].extend(t)
            print(json.dumps([name, row, t]), file=f, flush=True)
            if len(rows) % 200 == 0:
                print(len(rows), "/", n * 2, flush=True)
    report = dict(
        deal_seed=seed,
        move_seed=42,
        deal_hash=digest(folder / "deals.json"),
        difference=summarize(rows, n),
    )
    for k in ARMS:
        group = [rows[i, k] for i in range(n)]
        stats = policy.suite.summarize(group, k, sum(times[k]), dict(seed=42))
        report[k] = dict(
            adp=stats["overall_unit_adp"],
            se=stats["paired_se"],
            mean=statistics.mean(times[k]),
            p95=float(policy.np.quantile(times[k], 0.95)),
            telemetry=stats["telemetry"],
        )
    write_json(folder / "summary.json", report)
    with (folder / "scores.csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["deal"] + [k + "_" + s for k in ARMS for s in SIDES])
        for i in range(n):
            w.writerow([i] + [rows[i, k][s]["unit_score"] for k in ARMS for s in SIDES])
    print(json.dumps(report))


if __name__ == "__main__":
    main()
