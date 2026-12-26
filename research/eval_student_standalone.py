#!/usr/bin/env python3
"""Standalone evaluation of distilled Rollout Student vs DouZero-ADP and DouZero_ResNet.

Measures:
  1. Held-out distillation validation metrics (Top-1 agreement, Gap>=0.005/0.020 Top-1, Mean Regret)
     for Student vs DouZero-ADP against DouZero_ResNet teacher.
  2. Symmetric 200-deal CPU self-play matches (budget=0):
     - Student vs ADP
     - Student vs ResNet
     - ADP vs ResNet (reference baseline)
  3. Batched single-thread CPU latency (ms/game and ms/batch) for Student vs ADP vs ResNet.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import statistics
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
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.cards import legal_actions
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.rollout import (
    _DECK_COUNTS,
    _encode_cards,
    _one_hot,
    simulate_batch,
)
from doudizhu_ai.rollout_student import (
    encode_student_actions_counts,
    encode_student_state_counts,
)
from doudizhu_ai.state import POSITIONS, classic_terminal_score
from research.eval_suite import MutableGame, game_from_deal

_REG: ModelRegistry | None = None


def _init_worker(student_dir: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _REG
    _REG = ModelRegistry(student_dir=student_dir)
    _REG.load_resnet()
    _REG.load_adp()
    _REG.load_student()


def _choose_action(agent: str, state, reg: ModelRegistry) -> list[int]:
    actions = legal_actions(state.hand, state.last_move)
    if len(actions) == 1:
        return list(actions[0])
    hand_len = len(state.hand)
    for a in actions:
        if len(a) == hand_len:
            return list(a)
    if agent == "resnet":
        return list(max(reg.score_actions_resnet(state, actions), key=lambda x: x[1])[0])
    if agent == "student":
        return reg.best_action_student(state, actions)
    if agent == "adp":
        return reg.best_action_adp(state, actions)
    raise ValueError(agent)


def _play_pair(task: tuple[int, dict[str, list[int]], str, str]) -> dict[str, Any]:
    idx, deal, cand, opp = task
    assert _REG is not None
    base = game_from_deal(deal)
    out: dict[str, Any] = {"idx": idx}
    for cand_side in ("landlord", "peasants"):
        g = base.clone()
        while True:
            is_cand = (cand_side == "landlord" and g.pos == "landlord") or (
                cand_side == "peasants" and g.pos != "landlord"
            )
            act = _choose_action(cand if is_cand else opp, g.to_state(), _REG)
            winner = g.step(act)
            if winner is not None:
                sc = classic_terminal_score(
                    winner=winner,
                    bomb_count=g.bomb_count,
                    landlord_moves=g.landlord_moves,
                    peasant_moves=g.peasant_moves,
                )
                table_sc = (
                    sc["landlord"]
                    if cand_side == "landlord"
                    else (sc["landlord_down"] + sc["landlord_up"])
                )
                out[cand_side] = {
                    "won": winner == cand_side,
                    "unit_score": float(table_sc) / 2.0,
                }
                break
    return out


def _summarize_match(pairs: list[dict[str, Any]], label: str, elapsed: float) -> dict[str, Any]:
    n = len(pairs)
    ll_w = sum(1 for p in pairs if p["landlord"]["won"])
    fm_w = sum(1 for p in pairs if p["peasants"]["won"])
    ll_s = [p["landlord"]["unit_score"] for p in pairs]
    fm_s = [p["peasants"]["unit_score"] for p in pairs]
    deltas = [(a + b) / 2.0 for a, b in zip(ll_s, fm_s)]
    mean_d = statistics.mean(deltas)
    se = statistics.stdev(deltas) / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean_d / se if se > 1e-12 else 0.0
    sweeps = sum(1 for p in pairs if p["landlord"]["won"] and p["peasants"]["won"])
    losses = sum(1 for p in pairs if not p["landlord"]["won"] and not p["peasants"]["won"])
    return {
        "label": label,
        "deals": n,
        "games": 2 * n,
        "elapsed_sec": round(elapsed, 2),
        "overall_wp": round((ll_w + fm_w) / (2 * n), 4),
        "overall_unit_adp": round(mean_d, 4),
        "paired_se": round(se, 4),
        "paired_t": round(t_stat, 3),
        "as_landlord_wp": round(ll_w / n, 4),
        "as_landlord_unit_adp": round(statistics.mean(ll_s), 4),
        "as_farmers_wp": round(fm_w / n, 4),
        "as_farmers_unit_adp": round(statistics.mean(fm_s), 4),
        "deal_pairs": f"{sweeps}W / {n - sweeps - losses}D / {losses}L",
    }


@torch.inference_mode()
def eval_val_agreement(student_dir: str, data_dir: str, val_shards: int = 4) -> dict[str, Any]:
    reg = ModelRegistry(student_dir=student_dir)
    reg.load_adp()
    reg.load_student()
    shards = sorted(glob.glob(os.path.join(data_dir, "distill_shard_*.npz")))[-val_shards:]
    out: dict[str, Any] = {}
    for seat_id, seat_name in enumerate(POSITIONS):
        stu_hits = adp_hits = total = 0
        g005_n = g005_stu = g005_adp = 0
        g020_n = g020_stu = g020_adp = 0
        stu_reg = adp_reg = 0.0

        for path in shards:
            if total >= 8000:
                break
            d = np.load(path)
            idx = np.nonzero(d["seat"] == seat_id)[0]
            if len(idx) == 0:
                continue
            if total + len(idx) > 8000:
                idx = idx[: 8000 - total]
            offsets = d["offsets"]
            for st_i in range(0, len(idx), 512):
                b_idx = idx[st_i : st_i + 512]
                hand = d["hand"][b_idx].astype(np.int16)
                played = d["played"][b_idx].astype(np.int16)
                last = d["last"][b_idx].astype(np.int16)
                last_by = d["last_by"][b_idx].astype(np.int16)
                seq15 = d["seq15"][b_idx].astype(np.int16)
                left = d["cards_left"][b_idx].astype(np.int16)
                bombs = d["bombs"][b_idx].astype(np.int16)

                acts_l, scores_l, counts_l = [], [], []
                for i in b_idx:
                    s, e = int(offsets[i]), int(offsets[i + 1])
                    acts_l.append(d["actions"][s:e])
                    scores_l.append(d["scores"][s:e])
                    counts_l.append(e - s)
                acts = np.concatenate(acts_l).astype(np.int16)
                t_scores = np.concatenate(scores_l)
                counts = np.array(counts_l, dtype=np.int32)
                owner = np.repeat(np.arange(len(b_idx), dtype=np.int64), counts)

                # Student
                fast_s = reg.fast_student(seat_name)
                use_bot = bool(getattr(fast_s, "use_bottom", False))
                bot = d["bottom"][b_idx].astype(np.int16) if (use_bot and "bottom" in d) else (
                    np.zeros_like(hand) if use_bot else None
                )
                r_nlc, g_f = encode_student_state_counts(
                    hand, played, last, last_by, seq15, left, bombs, bottom=bot
                )
                a_f = encode_student_actions_counts(hand[owner], acts)
                p_stu = fast_s(
                    torch.from_numpy(r_nlc), torch.from_numpy(g_f),
                    torch.from_numpy(a_f), torch.from_numpy(owner)
                ).view(-1).numpy()

                # ADP
                other = np.clip(_DECK_COUNTS - hand - played.sum(axis=1), 0, 4)
                bombs_oh = _one_hot(np.minimum(bombs, 14) + 1, 15)
                if seat_id == 0:
                    x_adp = np.hstack((
                        _encode_cards(hand), _encode_cards(other), _encode_cards(last),
                        _encode_cards(played[:, 2]), _encode_cards(played[:, 1]),
                        _one_hot(left[:, 2], 17), _one_hot(left[:, 1], 17), bombs_oh,
                    ))
                else:
                    mate = 2 if seat_id == 1 else 1
                    x_adp = np.hstack((
                        _encode_cards(hand), _encode_cards(other),
                        _encode_cards(played[:, 0]), _encode_cards(played[:, mate]),
                        _encode_cards(last),
                        _encode_cards(last_by[:, 0]), _encode_cards(last_by[:, mate]),
                        _one_hot(left[:, 0], 20), _one_hot(left[:, mate], 17), bombs_oh,
                    ))
                z_adp = _encode_cards(seq15).reshape(-1, 5, 162)
                p_adp = reg.fast_adp(seat_name)(
                    torch.from_numpy(z_adp), torch.from_numpy(x_adp),
                    torch.from_numpy(_encode_cards(acts)), torch.from_numpy(owner)
                ).view(-1).numpy()

                pos = 0
                for c in counts:
                    ts = t_scores[pos : pos + c]
                    ps = p_stu[pos : pos + c]
                    pa = p_adp[pos : pos + c]
                    tb = int(ts.argmax())
                    sb = int(ps.argmax())
                    ab = int(pa.argmax())
                    total += 1
                    stu_hits += int(sb == tb)
                    adp_hits += int(ab == tb)
                    stu_reg += float(ts[tb] - ts[sb])
                    adp_reg += float(ts[tb] - ts[ab])
                    if c >= 2:
                        top2 = np.partition(ts, -2)[-2:]
                        gap = float(top2[1] - top2[0])
                        if gap >= 0.005:
                            g005_n += 1
                            g005_stu += int(sb == tb)
                            g005_adp += int(ab == tb)
                        if gap >= 0.020:
                            g020_n += 1
                            g020_stu += int(sb == tb)
                            g020_adp += int(ab == tb)
                    pos += int(c)

        out[seat_name] = {
            "n_states": total,
            "student_top1": round(stu_hits / max(1, total), 4),
            "adp_top1": round(adp_hits / max(1, total), 4),
            "student_top1_gap005": round(g005_stu / max(1, g005_n), 4),
            "adp_top1_gap005": round(g005_adp / max(1, g005_n), 4),
            "student_top1_gap020": round(g020_stu / max(1, g020_n), 4),
            "adp_top1_gap020": round(g020_adp / max(1, g020_n), 4),
            "student_regret_8x": round(8.0 * stu_reg / max(1, total), 4),
            "adp_regret_8x": round(8.0 * adp_reg / max(1, total), 4),
        }
    return out


def bench_rollout_speed(student_dir: str, deals: list[dict[str, list[int]]]) -> dict[str, Any]:
    torch.set_num_threads(1)
    reg = ModelRegistry(student_dir=student_dir)
    reg.load_resnet()
    reg.load_adp()
    reg.load_student()

    worlds = [
        {"landlord": d["landlord"], "landlord_down": d["landlord_down"], "landlord_up": d["landlord_up"]}
        for d in deals[:32]
    ]
    bottoms = [d["three_landlord_cards"] for d in deals[:32]]
    out: dict[str, Any] = {}
    for pol in ("student", "adp", "hybrid_student", "hybrid"):
        # Warmup
        simulate_batch(
            worlds=worlds[:4], start_pos="landlord", three_landlord_cards=bottoms[:4],
            played_cards={p: [] for p in POSITIONS}, action_seq=[], last_move=[],
            last_move_pos=None, bomb_count=0, landlord_moves_count=0, peasant_moves_count=0,
            first_actions=None, registry=reg, rollout_policy=pol,
        )
        t0 = time.perf_counter()
        simulate_batch(
            worlds=worlds, start_pos="landlord", three_landlord_cards=bottoms,
            played_cards={p: [] for p in POSITIONS}, action_seq=[], last_move=[],
            last_move_pos=None, bomb_count=0, landlord_moves_count=0, peasant_moves_count=0,
            first_actions=None, registry=reg, rollout_policy=pol,
        )
        el_ms = (time.perf_counter() - t0) * 1000.0
        out[pol] = {
            "batch32_ms": round(el_ms, 1),
            "ms_per_game": round(el_ms / len(worlds), 2),
        }
    out["speedup_student_vs_adp"] = round(out["adp"]["ms_per_game"] / max(1e-6, out["student"]["ms_per_game"]), 2)
    out["speedup_hybrid_student_vs_hybrid"] = round(out["hybrid"]["ms_per_game"] / max(1e-6, out["hybrid_student"]["ms_per_game"]), 2)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--deals", default=str(_REPO_ROOT / "research" / "deals_test200.json"))
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args()

    deals = json.loads(Path(args.deals).read_text(encoding="utf-8"))
    print(f"Loaded {len(deals)} deals from {args.deals}", flush=True)

    print("1) Benchmarking batched rollout speed (1 CPU thread)...", flush=True)
    speed = bench_rollout_speed(args.student_dir, deals)
    print(json.dumps(speed, indent=2), flush=True)

    if args.skip_val:
        val_agree = {}
    else:
        print("2) Evaluating held-out val agreement (Student vs ADP vs ResNet teacher)...", flush=True)
        val_agree = eval_val_agreement(args.student_dir, args.data_dir, val_shards=4)
        print(json.dumps(val_agree, indent=2), flush=True)

    print(f"3) Running 200-deal symmetric self-play matches across {args.procs} CPUs...", flush=True)
    matches: dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.procs, initializer=_init_worker, initargs=(args.student_dir,)) as pool:
        for label, cand, opp in (
            ("student_vs_adp", "student", "adp"),
            ("student_vs_resnet", "student", "resnet"),
            ("adp_vs_resnet", "adp", "resnet"),
        ):
            t0 = time.perf_counter()
            tasks = [(i, d, cand, opp) for i, d in enumerate(deals)]
            res = list(pool.imap_unordered(_play_pair, tasks))
            res.sort(key=lambda r: r["idx"])
            matches[label] = _summarize_match(res, label, time.perf_counter() - t0)
            m = matches[label]
            print(
                f"  [{label}] WP={100*m['overall_wp']:.2f}%, unit_ADP={m['overall_unit_adp']:+.4f} "
                f"± {m['paired_se']:.4f} (t={m['paired_t']:+.2f}), pairs={m['deal_pairs']} ({m['elapsed_sec']}s)",
                flush=True,
            )

    summary = {
        "student_dir": args.student_dir,
        "speed": speed,
        "val_agreement": val_agree,
        "matches_200_deals": matches,
    }
    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
