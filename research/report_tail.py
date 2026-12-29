"""Reconstruct the largest gated vs greedy disagreement from the fixed-count run."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

from doudizhu_ai.cards import is_bomb_or_rocket
from research import report_fixed as fixed
from research import report_eval as bench
from research.provenance import write_json
from research.report_replay import finish


def difference(row):
    return int(float(row["learned_mean_score"]) - float(row["learned_score"]))


def replay(path: Path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    rows = [r for r in data if r["seat"] != "skipped"]
    outlier = max(rows, key=lambda r: abs(difference(r)))
    idx = int(outlier["deal"])
    bench.initialize()
    game, selected = fixed.choose_position(idx, fixed.fresh(2026122906, len(data))[idx])
    choices, predictions = fixed.compare(game.to_state(), selected, idx, "adp")
    result = {}
    for key in ("learned", "learned_mean"):
        i = choices[key]
        if i != int(outlier[key + "_choice"]):
            raise ValueError("decision failed to reproduce")
        move = selected[i][0]
        run = finish(game, move, game.pos)
        if run["score"] != float(outlier[key + "_score"]):
            raise ValueError("score failed to reproduce")
        bombs = [action for _, action in run["history"] if is_bomb_or_rocket(action)]
        result[key] = dict(
            action=move, simulated=predictions["learned"][i], bombs=bombs, **run
        )
    return dict(
        idx=idx,
        n=len(rows),
        total=sum(map(difference, rows)),
        delta=difference(outlier),
        earlier_bombs=game.bomb_count,
        hands=game.hands,
        **result,
    )


if __name__ == "__main__":
    write_json(Path(sys.argv[2]), replay(Path(sys.argv[1])))
