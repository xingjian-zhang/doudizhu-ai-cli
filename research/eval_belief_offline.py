#!/usr/bin/env python3
"""Offline held-out evaluation comparing Uniform vs v0.0 Rule-Based Belief vs Neural Belief Net.

Runs across N CPU workers on the locked validation shards (`belief_shard_068..071.npz`).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.belief import (
    POSITIONS,
    _extract_pass_constraints,
    _score_world_log_weight,
)
from doudizhu_ai.belief_net import (
    _CODES,
    _DECK_COUNTS,
    FastBeliefNetV1,
    build_features_single_np,
)
from doudizhu_ai.state import GameState


def _counts_to_cards(cnt: np.ndarray) -> list[int]:
    out: list[int] = []
    for r in range(15):
        c = int(cnt[r])
        if c > 0:
            out.extend([int(_CODES[r])] * c)
    return out


def _reconstruct_gamestate(row: dict[str, np.ndarray]) -> GameState:
    seat = int(row["seat"])
    my_hand = _counts_to_cards(row["my_hand"])
    played = {POSITIONS[i]: _counts_to_cards(row["played"][i]) for i in range(3)}
    # Reconstruct three_landlord_cards = bottom_rem + played_landlord_subset (remaining locked is bottom_rem)
    # Wait: _extract_locked_landlord_cards computes max(0, bottom - played[0]), so passing
    # bottom_rem + played[0] would reconstruct bottom_rem cleanly; simpler: just add played[0]
    # cards? No! If we pass three_landlord_cards = bottom_rem + played_landlord_matching?
    # Even cleaner: row['bottom'] is ALREADY remaining locked landlord cards, which we enforce directly!
    cards_left = {POSITIONS[i]: int(row["cards_left"][i]) for i in range(3)}
    seq32 = row["seq32"]
    step_sums = seq32.sum(axis=1)
    nz = np.nonzero(step_sums > 0)[0]
    t_max = int(nz[-1]) if len(nz) > 0 else -1
    action_seq: list[tuple[str, list[int]]] = []
    for t in range(t_max, -1, -1):
        act_seat = (seat - 1 - t) % 3
        action_seq.append((POSITIONS[act_seat], _counts_to_cards(seq32[t])))

    return GameState(
        position=POSITIONS[seat],
        hand=my_hand,
        three_landlord_cards=[],
        played_cards=played,
        action_seq=action_seq,
        cards_left=cards_left,
    )


def _eval_v0_chunk(args: tuple[dict[str, np.ndarray], int, int]) -> dict[str, float]:
    chunk, n_proposals, seed = args
    rng = random.Random(seed)
    N = len(chunk["seat"])

    marg_nll_sum = 0.0
    marg_rank_cnt = 0
    card_brier_sum = 0.0
    card_cnt = 0

    top_ranks = (14, 13, 12, 11)
    top_acc = {r: 0.0 for r in top_ranks}
    top_brier = {r: 0.0 for r in top_ranks}
    top_nll = {r: 0.0 for r in top_ranks}
    top_cnt = {r: 0 for r in top_ranks}

    pass_rj_acc = pass_rj_brier = 0.0
    pass_rj_cnt = 0
    pass_bj_acc = pass_bj_brier = 0.0
    pass_bj_cnt = 0

    for i in range(N):
        seat = int(chunk["seat"][i])
        opp0 = (seat + 1) % 3
        opp1 = (seat + 2) % 3
        my_hand = chunk["my_hand"][i].astype(np.int32)
        played = chunk["played"][i].astype(np.int32)
        bottom = chunk["bottom"][i].astype(np.int32)
        seq32 = chunk["seq32"][i].astype(np.int32)
        cards_left = chunk["cards_left"][i].astype(np.int32)
        true_opp0 = chunk["opp0"][i].astype(np.int32)

        unseen = _DECK_COUNTS - my_hand - played.sum(axis=0)
        locked0 = bottom if opp0 == 0 else np.zeros(15, dtype=np.int32)
        locked1 = bottom if opp1 == 0 else np.zeros(15, dtype=np.int32)
        free_pool = np.maximum(0, unseen - locked0 - locked1)
        free0_true = np.maximum(0, true_opp0 - locked0)
        need0 = int(cards_left[opp0]) - int(locked0.sum())
        need1 = int(cards_left[opp1]) - int(locked1.sum())
        if need0 <= 0 or need1 <= 0:
            continue

        # Also extract pass_single_above for identical subset tracking
        _, static_x, _, _, _ = build_features_single_np(seat, my_hand, played, bottom, seq32, cards_left)
        rank_f = static_x[:450].reshape(15, 30)
        has_pass_single = (rank_f[:, 24] > 0.0) | (rank_f[:, 25] > 0.0)

        row = {k: chunk[k][i] for k in ("seat", "my_hand", "played", "bottom", "seq32", "cards_left")}
        gs = _reconstruct_gamestate(row)
        p0_name, p1_name = POSITIONS[opp0], POSITIONS[opp1]
        pass_constraints = _extract_pass_constraints(gs, [p0_name, p1_name])

        if not pass_constraints:
            # Exact analytical hypergeometric marginals when v0.0 has 0 pass constraints!
            tot = int(free_pool.sum())
            marginals = np.zeros((15, 5), dtype=np.float64)
            denom = math.comb(tot, need0)
            for r in range(15):
                u = int(free_pool[r])
                for k in range(u + 1):
                    if 0 <= need0 - k <= tot - u:
                        marginals[r, k] = math.comb(u, k) * math.comb(tot - u, need0 - k) / denom
        else:
            # Importance-weighted marginal estimation matching v0.0 SIR posterior
            pool_cards = _counts_to_cards(free_pool)
            lock0_cards = _counts_to_cards(locked0)
            lock1_cards = _counts_to_cards(locked1)
            buf = list(pool_cards)
            lws = np.empty(n_proposals, dtype=np.float64)
            k0_mat = np.zeros((n_proposals, 15), dtype=np.int32)
            for p_idx in range(n_proposals):
                rng.shuffle(buf)
                f0 = buf[:need0]
                f1 = buf[need0:]
                h0 = f0 + lock0_cards if lock0_cards else f0
                h1 = f1 + lock1_cards if lock1_cards else f1
                lws[p_idx] = _score_world_log_weight(
                    hands_by_pos={p0_name: h0, p1_name: h1},
                    free_landlord_cards=[],
                    pass_constraints=pass_constraints,
                    bid_prior_strength=0.0,
                )
                for c in f0:
                    # fast rank lookup
                    if c <= 14:
                        k0_mat[p_idx, c - 3] += 1
                    elif c == 17:
                        k0_mat[p_idx, 12] += 1
                    elif c == 20:
                        k0_mat[p_idx, 13] += 1
                    else:
                        k0_mat[p_idx, 14] += 1
            w = np.exp(lws - np.max(lws))
            w /= np.sum(w)
            marginals = np.zeros((15, 5), dtype=np.float64)
            for r in range(15):
                u = int(free_pool[r])
                if u == 0:
                    marginals[r, 0] = 1.0
                else:
                    for k in range(u + 1):
                        marginals[r, k] = float(w[k0_mat[:, r] == k].sum())
            # Tiny Laplace floor for numerical safety in NLL (1e-4 over legal entries)
            for r in range(15):
                u = int(free_pool[r])
                marginals[r, : u + 1] = marginals[r, : u + 1] * 0.999 + 0.001 / (u + 1)

        k_arr = np.arange(5, dtype=np.float64)
        for r in range(15):
            u = int(free_pool[r])
            if u == 0:
                continue
            kt = int(free0_true[r])
            pt = max(1e-7, float(marginals[r, kt]))
            nll_r = -math.log(pt)
            marg_nll_sum += nll_r
            marg_rank_cnt += 1

            p_frac = float(np.dot(marginals[r], k_arr)) / float(u)
            y_frac = float(kt) / float(u)
            br = (p_frac - y_frac) ** 2
            card_brier_sum += br * float(u)
            card_cnt += u

            if r in top_ranks:
                top_cnt[r] += 1
                top_nll[r] += nll_r
                top_brier[r] += br
                if r in (13, 14):
                    acc = 1.0 if ((marginals[r, 1] >= 0.5) == (kt == 1)) else 0.0
                    top_acc[r] += acc
                    if has_pass_single[r]:
                        if r == 14:
                            pass_rj_acc += acc
                            pass_rj_brier += br
                            pass_rj_cnt += 1
                        else:
                            pass_bj_acc += acc
                            pass_bj_brier += br
                            pass_bj_cnt += 1
                else:
                    pred_k = int(np.argmax(marginals[r]))
                    top_acc[r] += 1.0 if pred_k == kt else 0.0

    return {
        "marg_nll_sum": marg_nll_sum,
        "marg_rank_cnt": float(marg_rank_cnt),
        "card_brier_sum": card_brier_sum,
        "card_cnt": float(card_cnt),
        **{f"acc_{r}": top_acc[r] for r in top_ranks},
        **{f"brier_{r}": top_brier[r] for r in top_ranks},
        **{f"nll_{r}": top_nll[r] for r in top_ranks},
        **{f"cnt_{r}": float(top_cnt[r]) for r in top_ranks},
        "pass_rj_acc": pass_rj_acc,
        "pass_rj_brier": pass_rj_brier,
        "pass_rj_cnt": float(pass_rj_cnt),
        "pass_bj_acc": pass_bj_acc,
        "pass_bj_brier": pass_bj_brier,
        "pass_bj_cnt": float(pass_bj_cnt),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate v0.0 rule-based belief on held-out val shards")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--val-shards", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--proposals", type=int, default=256)
    parser.add_argument("--procs", type=int, default=32)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    val_files = sorted(glob.glob(str(Path(args.data_dir) / "belief_shard_*.npz")))[-args.val_shards :]
    keys = ("seat", "my_hand", "played", "bottom", "seq32", "cards_left", "opp0", "opp1")
    bufs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for f in val_files:
        d = np.load(f)
        for k in keys:
            bufs[k].append(d[k])
    data = {k: np.concatenate(bufs[k], axis=0) for k in keys}
    N_all = len(data["seat"])
    if args.max_samples and args.max_samples < N_all:
        rng = np.random.default_rng(2026)
        idx = np.sort(rng.choice(N_all, size=args.max_samples, replace=False))
        data = {k: v[idx] for k, v in data.items()}
    N = len(data["seat"])
    print(f"Evaluating v0.0 rule-based belief on {N:,} val states ({args.proposals} proposals, {args.procs} procs)...", flush=True)

    t0 = time.perf_counter()
    splits = np.array_split(np.arange(N), args.procs)
    tasks = [({k: v[sp] for k, v in data.items()}, args.proposals, 1000 + i) for i, sp in enumerate(splits) if len(sp) > 0]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.procs, len(tasks))) as pool:
        parts = pool.map(_eval_v0_chunk, tasks)

    agg: dict[str, float] = {}
    for k in parts[0]:
        agg[k] = sum(p[k] for p in parts)

    names = {14: "rj", 13: "bj", 12: "two", 11: "ace"}
    res: dict[str, Any] = {
        "model": "v0.0_rule_based",
        "n_samples": N,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "marg_nll": round(agg["marg_nll_sum"] / max(1.0, agg["marg_rank_cnt"]), 5),
        "card_brier": round(agg["card_brier_sum"] / max(1.0, agg["card_cnt"]), 5),
    }
    for r, nm in names.items():
        c = max(1.0, agg[f"cnt_{r}"])
        res[f"{nm}_acc"] = round(agg[f"acc_{r}"] / c, 5)
        res[f"{nm}_brier"] = round(agg[f"brier_{r}"] / c, 5)
        res[f"{nm}_nll"] = round(agg[f"nll_{r}"] / c, 5)
    res["pass_rj_acc"] = round(agg["pass_rj_acc"] / max(1.0, agg["pass_rj_cnt"]), 5)
    res["pass_rj_brier"] = round(agg["pass_rj_brier"] / max(1.0, agg["pass_rj_cnt"]), 5)
    res["pass_rj_cnt"] = int(agg["pass_rj_cnt"])
    res["pass_bj_acc"] = round(agg["pass_bj_acc"] / max(1.0, agg["pass_bj_cnt"]), 5)
    res["pass_bj_brier"] = round(agg["pass_bj_brier"] / max(1.0, agg["pass_bj_cnt"]), 5)
    res["pass_bj_cnt"] = int(agg["pass_bj_cnt"])

    print(json.dumps(res, indent=2), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
