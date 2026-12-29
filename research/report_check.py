"""Recheck the article's key comparisons from CSV files, with only Python's standard library."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import sys


def read(path, n):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n or any(int(r["deal"]) != i for i, r in enumerate(rows)):
        raise ValueError(f"misaligned deal indices in {path}")
    return rows


def stats(values):
    m = statistics.mean(values)
    n = len(values)
    se = statistics.stdev(values) / math.sqrt(n)
    return dict(
        n=n,
        mean=m,
        se=se,
        ci=[m - 1.96 * se, m + 1.96 * se],
        gains=sum(v > 0 for v in values),
        losses=sum(v < 0 for v in values),
        max_abs=max(map(abs, values)),
        leave_one_out=[
            (sum(values) - max(values)) / (n - 1),
            (sum(values) - min(values)) / (n - 1),
        ],
    )


def diagnostic(a, b, x="learned", y="learned"):
    pairs = []
    for u, v in zip(a, b, strict=True):
        for key in (
            "deal",
            "seat",
            "turn",
            "cards",
            "bombs",
            "candidates",
            "prior_score",
        ):
            if u[key] != v[key]:
                raise ValueError("position mismatch")
        if u["seat"] != "skipped":
            pairs.append((u, v))

    def side(r, k):
        return float(r[k + "_score"])

    ds = [side(u, x) - side(v, y) for u, v in pairs]
    for (u, v), d in zip(pairs, ds, strict=True):
        if u[x + "_choice"] == v[y + "_choice"] and d:
            raise ValueError("inconsistent outcome for same action")
    return dict(
        **stats(ds),
        disagree=sum(u[x + "_choice"] != v[y + "_choice"] for u, v in pairs),
        win_delta=statistics.mean(
            int(side(u, x) > 0) - int(side(v, y) > 0) for u, v in pairs
        ),
    )


def ace(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 8192:
        raise ValueError("expected two sets of 4,096 draws")
    out = {}
    for sampler in ["learned", "uniform"]:
        group = [r for r in rows if r["sampler"] == sampler]
        if [int(r["index"]) for r in group] != list(range(4096)):
            raise ValueError("case draw IDs changed")
        diffs = {
            name: [float(r[name + "_pass"]) - float(r[name + "_two"]) for r in group]
            for name in ("hybrid", "student", "raw")
        }
        diffs["raw_minus_hybrid"] = [
            a - b for a, b in zip(diffs["raw"], diffs["hybrid"])
        ]
        out[sampler] = {k: stats(v) for k, v in diffs.items()}
        out[sampler]["two_or_more"] = statistics.mean(
            int(r["twos"]) >= 2 for r in group
        )
    return out


def tail(rows, replay):
    """Identify the most influential position independently of the replay."""
    deltas = {
        int(r["deal"]): float(r["learned_mean_score"]) - float(r["learned_score"])
        for r in rows
        if r["seat"] != "skipped"
    }
    idx = max(deltas, key=lambda i: abs(deltas[i]))
    result = dict(idx=idx, n=len(deltas), total=sum(deltas.values()), delta=deltas[idx])
    if any(replay[k] != v for k, v in result.items()):
        raise ValueError("outlier replay disagrees with the fixed-count study")
    for policy in ("learned", "learned_mean"):
        if replay[policy]["score"] != float(rows[idx][policy + "_score"]):
            raise ValueError("outlier score mismatch")
    result["without"] = (result["total"] - result["delta"]) / (len(deltas) - 1)
    return result


def check(folder):
    out = {}
    events = read(folder / "exact-events.csv", 180)
    out["events"] = dict(
        questions=sum(int(r["questions"]) for r in events),
        scores={
            k: statistics.mean(float(r[k]) for r in events)
            for k in ("exact", "uniform", "rules", "learned")
        },
        improvement=stats([float(r["exact"]) - float(r["learned"]) for r in events]),
    )
    primary = read(folder / "report-20261229.csv", 2000)
    sides = ["landlord", "peasants"]
    for a, b in [
        ("full", "blend"),
        ("learned", "uniform"),
        ("full", "learned"),
        ("uniform", "blend"),
    ]:
        out[a + "-" + b] = stats(
            [
                sum(float(r[a + "_" + s]) - float(r[b + "_" + s]) for s in sides) / 2
                for r in primary
            ]
        )
    match = read(folder / "duel.csv", 2000)
    out["direct"] = stats([sum(float(r[s]) for s in sides) / 2 for r in match])
    out["direct-wins"] = stats([sum(float(r[s]) > 0 for s in sides) / 2 for r in match])
    base = read(folder / "fixed.csv", 2000)
    for policy in ["student", "resnet"]:
        other = read(folder / f"fixed-{policy}.csv", 2000)
        out[policy + "-hybrid"] = diagnostic(other, base)
        out[policy + "-samplers"] = diagnostic(other, other, "learned", "uniform")
    out["fixed-samplers"] = diagnostic(base, base, "learned", "uniform")
    out["fixed-gate"] = diagnostic(base, base, "learned", "learned_mean")
    out["tail"] = tail(base, json.loads((folder / "tail.json").read_text()))
    out["ace"] = ace(folder / "two.csv")
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/experiments")
    print(json.dumps(check(root), indent=2))
