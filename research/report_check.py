"""Recompute the paired experiments from the published scores with the standard library."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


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


def paired_difference(rows: list[dict], a: str, b: str) -> dict:
    """Average the two seats before computing uncertainty across deals."""
    return stats(
        [
            sum(
                float(r[f"{a}_{side}"]) - float(r[f"{b}_{side}"])
                for side in ("landlord", "peasants")
            )
            / 2
            for r in rows
        ]
    )


def verify(name: str, observed: dict, expected: dict) -> None:
    for key in ("mean", "se"):
        if not math.isclose(observed[key], expected[key], abs_tol=1e-12):
            raise ValueError(f"{name}: {key} disagrees with archived summary")


def check(folder: Path) -> dict:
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
    saved = json.loads((folder / "report-20261229.json").read_text())
    for name, (mean, se) in saved["differences"].items():
        a, b = name.split("-")
        out[name] = paired_difference(primary, a, b)
        verify(name, out[name], {"mean": mean, "se": se})
    out["full-blend"] = paired_difference(primary, "full", "blend")

    mixture = read(folder / "mixture-scores.csv", 2000)
    out["mixture"] = paired_difference(mixture, "0.05", "0")
    confirmation = json.loads((folder / "mixture-summary.json").read_text())
    verify("mixture", out["mixture"], confirmation["difference"])

    sides = ["landlord", "peasants"]
    match = read(folder / "duel.csv", 2000)
    out["direct"] = stats([sum(float(r[s]) for s in sides) / 2 for r in match])
    out["direct-wins"] = stats([sum(float(r[s]) > 0 for s in sides) / 2 for r in match])
    duel = json.loads((folder / "duel.json").read_text())
    verify("direct", out["direct"], duel["score"])
    verify("direct-wins", out["direct-wins"], duel["win_rate"])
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


def print_summary(results: dict) -> None:
    print(
        "Comparison                               N      Mean       SE   Approx. 95% CI"
    )
    for key, label in (
        ("learned-rules", "Learned - rules vs ResNet"),
        ("learned-uniform", "Learned - uniform vs ResNet"),
        ("full-learned", "Both solver paths on - off"),
        ("direct", "Learned vs uniform head to head"),
        ("mixture", "5% mix - learned vs ResNet"),
        ("fixed-samplers", "Learned - uniform per position"),
        ("events", "Brier reduction per deal"),
    ):
        row = results["events"]["improvement"] if key == "events" else results[key]
        low, high = row["ci"]
        print(
            f"{label:36} {row['n']:5} {row['mean']:+.5f}  {row['se']:.5f}"
            f"  [{low:+.5f}, {high:+.5f}]"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=Path("docs/experiments")
    )
    parser.add_argument("--summary", action="store_true", help="show a compact table")
    args = parser.parse_args()
    results = check(args.folder)
    if args.summary:
        print_summary(results)
    else:
        print(json.dumps(results, indent=2))
