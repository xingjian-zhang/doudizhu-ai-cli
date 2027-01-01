"""Compare rankings at fixed sample count. These are decisions, not full games."""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import statistics
import sys
from pathlib import Path

from research import report_eval as bench
from research.report_diagnostics import evaluate
from research.provenance import write_json
from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.endgame import solve_perfect_endgame
from doudizhu_ai.root_blend import score_play_root
from doudizhu_ai.search import (
    _endgame_row,
    _eval_play_world_batch,
    _mean_and_error,
    _play_payload,
    _position_unit,
    _select_top_k_candidates,
    _shrink_difference,
)
from doudizhu_ai.simulation import MutableGame


def analyze(item):
    idx, record = item
    state = MutableGame.from_dict(record).to_state()
    farmer = state.position != "landlord"
    unit = _position_unit(state) * state.base_score
    scored = score_play_root(
        state, bench.model, legal_actions(state.hand, state.last_move)
    )
    selected = _select_top_k_candidates(
        sorted(scored, key=lambda x: -x[1]),
        len(state.hand),
        6,
        gap_cutoff=0.1,
        special_margin=0.06,
        min_keep=2,
    )
    actions = [a for a, _ in selected]
    if len(actions) < 2:
        return dict(idx=idx, skip="forced")
    keys = list(map(tuple, actions))
    worlds, _ = sample_determinizations(
        state, 48, random.Random(5000 + idx), config=bench.configs["learned"]
    )
    complete, exact = [], []
    for w in worlds:
        result = solve_perfect_endgame(
            w,
            state.position,
            state.last_move,
            state.last_move_pos,
            state.bomb_count,
            state.landlord_moves_count,
            state.peasant_moves_count,
            candidate_actions=actions,
            time_limit_ms=80,
        )
        row = _endgame_row(result, state, keys)
        if row:
            complete.append(w)
            exact.append(row)
    if len(exact) < 39:
        return dict(idx=idx, skip="coverage", n=len(exact))
    sims = _eval_play_world_batch(
        _play_payload(state, solve_leaves=False),
        complete,
        actions,
        "adp",
        registry=bench.model,
    )
    n = len(exact)
    means = [statistics.mean(col) for col in zip(*exact)]
    rank = [0.0]
    for i in range(1, len(actions)):
        m, e = _mean_and_error([row[i] - row[0] for row in exact])
        adj, se = _shrink_difference(
            m,
            e,
            n,
            8 * unit * (selected[i][1] - selected[0][1]),
            n * (0.125 if farmer else 0.0625),
        )
        rank.append(adj - (0.75 if farmer else 0.35) * se)

    def best(vals):
        return max(range(len(vals)), key=vals.__getitem__)

    blind = best([statistics.mean(score for score, _ in col) for col in zip(*sims)])
    direct, shrunk = best(means), best(rank)
    verified = shrunk
    if (farmer and shrunk) or (
        not farmer and not shrunk and means[direct] > means[0] + 0.05
    ):
        i = shrunk if farmer else direct
        check = evaluate(state, [actions[0], actions[i]], 96, 6000 + idx)
        mean, se = _mean_and_error([b[0] - a[0] for a, b in check])
        if farmer and mean < -se:
            verified = 0
        elif not farmer and mean > 0.5 * se:
            verified = i
    return dict(
        idx=idx,
        seat=state.position,
        left=sum(state.cards_left.values()),
        actions=actions,
        n=n,
        blind=blind,
        direct=direct,
        shrunk=shrunk,
        verified=verified,
    )


if __name__ == "__main__":
    items = json.loads(Path("research/endgame_dev100.json").read_text())
    with mp.get_context("spawn").Pool(8, bench.initialize) as pool:
        rows = pool.map(analyze, enumerate(items), chunksize=1)
    write_json(Path(sys.argv[1]), rows)
    good = [r for r in rows if "skip" not in r]
    print(len(good), "comparable")
    for seat in bench.suite.POSITIONS:
        subset = [r for r in good if r["seat"] == seat]
        print(
            seat,
            len(subset),
            [
                sum(r[a] != r[b] for r in subset)
                for a, b in [
                    ("blind", "direct"),
                    ("direct", "shrunk"),
                    ("shrunk", "verified"),
                ]
            ],
        )
