"""Hold back outcomes until after selecting a deterministic subset of intermediate decisions."""

import json
import sys
from pathlib import Path
import multiprocessing as mp

from research import report_eval as bench
from research.report_diagnostics import evaluate
from research.provenance import write_json
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.root_blend import score_play_root
from doudizhu_ai.search import _select_top_k_candidates, _mean_and_error
from doudizhu_ai.state import GameState


def inspect(item):
    idx, state = item
    legal = legal_actions(state.hand, state.last_move)
    scores = sorted(score_play_root(state, bench.model, legal), key=lambda x: -x[1])
    farmer = state.position != "landlord"
    subset = _select_top_k_candidates(
        scores,
        len(state.hand),
        6 if farmer else 4,
        gap_cutoff=0.075 if farmer else 0.055,
        special_margin=0.035,
    )
    keep = [a for a, _ in subset]
    results = evaluate(state, legal, 96, 82000 + idx)
    means = [sum(x[0] for x in col) / len(col) for col in zip(*results)]
    best = max(range(len(legal)), key=means.__getitem__)
    inside = max((legal.index(a) for a in keep), key=means.__getitem__)
    diff = [0, 0]
    if means[best] > means[inside]:
        fresh = evaluate(state, [legal[best], legal[inside]], 384, 91000 + idx)
        diff = _mean_and_error([a[0] - b[0] for a, b in fresh])
    return dict(
        deal=idx,
        legal=len(legal),
        kept=len(keep),
        tied=means[best] == means[inside],
        best=legal[best],
        inside=legal[inside],
        check=diff,
    )


if __name__ == "__main__":
    tasks = []
    for i in range(48):
        trace = json.loads((Path(sys.argv[1]) / f"learned-{i}.json").read_text())
        for r in trace:
            s = GameState.from_dict(r["state"])
            if (
                3 <= len(legal_actions(s.hand, s.last_move)) <= 16
                and sum(s.cards_left.values()) > 22
            ):
                tasks.append((i, s))
                break
    with mp.get_context("spawn").Pool(10, bench.initialize) as pool:
        out = pool.map(inspect, tasks, chunksize=1)
    write_json(Path(sys.argv[2]), out)
    print(
        len(out),
        sum(x["tied"] for x in out),
        sum(x["check"][0] > 1.96 * x["check"][1] for x in out),
    )
