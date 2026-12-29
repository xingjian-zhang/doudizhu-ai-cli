"""Merge aligned runs, keeping compact per-deal scores for independent checks."""

import argparse
import csv
import json
from pathlib import Path

from research.report_eval import ARMS, SIDES, summary
from research.provenance import digest, write_json


def merge(folders):
    rows = []
    common = None
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text())
        if digest(folder / "deals.json") != meta["suite_hash"]:
            raise ValueError("deals changed")
        keys = {
            k: meta[k]
            for k in ("count", "suite_hash", "weights", "seed", "budget", "deal_seed")
        }
        if common is None:
            common = keys
        if keys != common:
            raise ValueError("incompatible run metadata")
        with (folder / "pairs.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                if row["arm"] not in meta["arms"] or row["arm"] not in ARMS:
                    raise ValueError("unknown arm")
                rows.append(row)
    report = summary(rows, ARMS, common["count"])
    for arm in ("uniform", "rules", "learned"):
        if report["results"][arm]["telemetry"]["endgame_exact_turns"]:
            raise ValueError("unexpected exact path")
    for arm in ("full", "learned"):
        if not report["results"][arm]["backends"].get("neural_transformer_ar"):
            raise ValueError("missing neural model")
    if set(report["results"]["uniform"]["backends"]) - {
        "rule_v0_uniform",
        "deterministic",
    }:
        raise ValueError("unexpected soft prior")
    return dict(meta=common, **report), rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    report, rows = merge(args.folders)
    write_json(args.output.with_suffix(".json"), report)
    table = {(r["idx"], r["arm"]): r for r in rows}
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["deal"] + [f"{a}_{s}" for a in ARMS for s in SIDES])
        for i in range(report["meta"]["count"]):
            writer.writerow(
                [i] + [table[i, a][s]["unit_score"] for a in ARMS for s in SIDES]
            )
    print(report["differences"])
