#!/usr/bin/env python3
"""Reproducible, parallel symmetric benchmark harness for doudizhu-ai auto-research.

Supports:
  - generate: create locked dev100, test200, and endgame_dev100 suites.
  - eval: run symmetric full-game or endgame matches of the current engine against the original
    Raw DouZero_ResNet across N CPU processes. (To compare against the frozen v0.0 engine, check out
    tag `v0.0-baseline` in a separate worktree and run the same suites there.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Pin single-threaded BLAS/OpenMP before importing torch/numpy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.cards import legal_actions
from doudizhu_ai.simulation import MutableGame, choose_resnet_action, game_from_deal, random_deal
from doudizhu_ai.models import ModelRegistry
from research.provenance import digest, resnet_hashes, write_json
from doudizhu_ai.search import search_play
from doudizhu_ai.state import POSITIONS, GameState, classic_terminal_score


# ---------------------------------------------------------------------------
# Worker Globals & Execution
# ---------------------------------------------------------------------------

_CUR_REG: ModelRegistry | None = None
_ORIG_REG: ModelRegistry | None = None


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _CUR_REG, _ORIG_REG
    _CUR_REG = ModelRegistry()
    _CUR_REG.load_resnet()
    _CUR_REG.load_adp()
    _CUR_REG.preload_root_student()
    _ORIG_REG = ModelRegistry(resnet_sft_dir="off", student_dir="off", root_student_dir="off")
    _ORIG_REG.load_resnet()


def _run_agent_move(
    agent: str,
    state: GameState,
    budget_sec: float,
    top_k: int,
    seed: int,
) -> tuple[list[int], dict[str, Any] | None]:
    assert _CUR_REG is not None
    if agent == "resnet":
        assert _ORIG_REG is not None
        return choose_resnet_action(state, _ORIG_REG), None
    if agent == "sft":
        # Same base weights as the candidate, bypassing the optional root blend.
        return choose_resnet_action(state, _CUR_REG), None
    if agent == "current":
        res = search_play(
            state=state,
            registry=_CUR_REG,
            budget_sec=budget_sec,
            top_k=top_k,
            workers=1,
            mode="auto",
            rollout_policy="adp",
            seed=seed,
        )
        return list(res["best_action"]["cards"]), res
    raise ValueError(f"Unknown agent: {agent}")


def _play_pair_task(task: dict[str, Any]) -> dict[str, Any]:
    return play_pair(task, _run_agent_move)


def play_pair(task: dict[str, Any], run_move) -> dict[str, Any]:
    """Swap sides, replay the same deal and record changes from the raw ResNet leader."""
    idx = task["idx"]
    is_endgame = task["is_endgame"]
    base_game = (
        MutableGame.from_dict(task["item"])
        if is_endgame
        else game_from_deal(task["item"])
    )
    cand_agent = task["cand_agent"]
    opp_agent = task["opp_agent"]
    budget_sec = task["budget_sec"]
    top_k = task["top_k"]
    base_seed = task["seed"]

    pair_out: dict[str, Any] = {"idx": idx}
    for side_idx, cand_side in enumerate(("landlord", "peasants")):
        g = base_game.clone()
        rng = random.Random(base_seed * 100003 + idx * 17 + side_idx)
        telemetry = {
            "total_turns": 0,
            "forced": 0,
            "base_resnet": 0,
            "pimc": 0,
            "endgame_exact": 0,
            "pimc_worlds": 0,
            "endgame_worlds": 0,
            "endgame_nodes": 0,
            "pimc_ms": 0.0,
            "endgame_ms": 0.0,
            "overrides": 0,
            "non_forced": 0,
        }
        while True:
            state = g.to_state()
            is_cand_turn = (
                (cand_side == "landlord" and g.pos == "landlord")
                or (cand_side == "peasants" and g.pos != "landlord")
            )
            agent = cand_agent if is_cand_turn else opp_agent
            move_seed = rng.randint(0, 2**31 - 1)
            chosen, res = run_move(agent, state, budget_sec, top_k, move_seed)
            if is_cand_turn and res is not None:
                telemetry["total_turns"] += 1
                strat = res.get("strategy_used", "")
                st = res.get("stats", {})
                if strat == "forced_single_legal":
                    telemetry["forced"] += 1
                else:
                    telemetry["non_forced"] += 1
                    # Count changes from the unblended leader, including changes by the blend.
                    if chosen != st["resnet_best_action"]:
                        telemetry["overrides"] += 1
                    if strat == "endgame_exact":
                        telemetry["endgame_exact"] += 1
                        telemetry["endgame_worlds"] += int(st.get("worlds_evaluated", 0))
                        telemetry["endgame_nodes"] += int(st.get("nodes_searched", 0))
                        telemetry["endgame_ms"] += float(st.get("elapsed_ms", 0.0))
                    elif strat in ("pimc_rollout", "pimc_search"):
                        telemetry["pimc"] += 1
                        telemetry["pimc_worlds"] += int(st.get("worlds_evaluated", 0))
                        telemetry["pimc_ms"] += float(st.get("elapsed_ms", 0.0))
                    else:
                        telemetry["base_resnet"] += 1

            winner = g.step(chosen)
            if winner is not None:
                scores = classic_terminal_score(
                    winner=winner,
                    bomb_count=g.bomb_count,
                    landlord_moves=g.landlord_moves,
                    peasant_moves=g.peasant_moves,
                )
                cand_won = winner == cand_side
                table_score = (
                    scores["landlord"]
                    if cand_side == "landlord"
                    else (scores["landlord_down"] + scores["landlord_up"])
                )
                pair_out[cand_side] = {
                    "won": cand_won,
                    "unit_score": float(table_score) / 2.0,
                    "table_score": float(table_score),
                    "bombs": g.bomb_count,
                    "turns": g.turns,
                    "telemetry": telemetry,
                }
                break

    return pair_out


def summarize(
    pairs: list[dict[str, Any]],
    label: str,
    elapsed_sec: float,
    meta: dict[str, Any],
) -> dict[str, Any]:
    n_deals = len(pairs)
    n_games = 2 * n_deals
    ll_wins = sum(1 for p in pairs if p["landlord"]["won"])
    fm_wins = sum(1 for p in pairs if p["peasants"]["won"])
    total_wins = ll_wins + fm_wins

    ll_scores = [p["landlord"]["unit_score"] for p in pairs]
    fm_scores = [p["peasants"]["unit_score"] for p in pairs]
    deal_deltas = [(a + b) / 2.0 for a, b in zip(ll_scores, fm_scores)]
    overall_unit_adp = (sum(ll_scores) + sum(fm_scores)) / n_games
    paired_mean = statistics.mean(deal_deltas)
    paired_sd = statistics.stdev(deal_deltas) if n_deals > 1 else 0.0
    paired_se = paired_sd / math.sqrt(n_deals) if n_deals > 1 else 0.0
    paired_t = paired_mean / paired_se if paired_se > 1e-12 else 0.0

    sweeps = sum(1 for p in pairs if p["landlord"]["won"] and p["peasants"]["won"])
    losses = sum(1 for p in pairs if not p["landlord"]["won"] and not p["peasants"]["won"])
    splits = n_deals - sweeps - losses

    # Aggregate telemetry
    tel_keys = [
        "total_turns", "forced", "non_forced", "base_resnet", "pimc",
        "endgame_exact", "pimc_worlds", "endgame_worlds", "endgame_nodes",
        "pimc_ms", "endgame_ms", "overrides",
    ]
    agg = {k: 0.0 for k in tel_keys}
    for p in pairs:
        for side in ("landlord", "peasants"):
            t = p[side]["telemetry"]
            for k in tel_keys:
                agg[k] += t[k]

    pimc_n = max(1.0, agg["pimc"])
    eg_n = max(1.0, agg["endgame_exact"])
    nf_n = max(1.0, agg["non_forced"])

    return {
        "label": label,
        "meta": meta,
        "deals": n_deals,
        "games": n_games,
        "elapsed_sec": round(elapsed_sec, 2),
        "overall_wp": round(total_wins / n_games, 4),
        "overall_wins": total_wins,
        "overall_losses": n_games - total_wins,
        "overall_unit_adp": round(overall_unit_adp, 4),
        "paired_se": round(paired_se, 4),
        "paired_t": round(paired_t, 3),
        "ci95": [
            round(paired_mean - 1.96 * paired_se, 4),
            round(paired_mean + 1.96 * paired_se, 4),
        ],
        "as_landlord_wp": round(ll_wins / n_deals, 4),
        "as_landlord_unit_adp": round(statistics.mean(ll_scores), 4),
        "as_farmers_wp": round(fm_wins / n_deals, 4),
        "as_farmers_unit_adp": round(statistics.mean(fm_scores), 4),
        "deal_pairs": f"{sweeps}W / {splits}D / {losses}L",
        "sweeps_2_0": sweeps,
        "splits_1_1": splits,
        "losses_0_2": losses,
        "telemetry": {
            "total_turns": int(agg["total_turns"]),
            "non_forced_turns": int(agg["non_forced"]),
            "base_resnet_turns": int(agg["base_resnet"]),
            "pimc_turns": int(agg["pimc"]),
            "endgame_exact_turns": int(agg["endgame_exact"]),
            "override_rate": round(agg["overrides"] / nf_n, 4),
            "avg_pimc_worlds": round(agg["pimc_worlds"] / pimc_n, 1) if agg["pimc"] else 0.0,
            "mean_pimc_ms": round(agg["pimc_ms"] / pimc_n, 1) if agg["pimc"] else 0.0,
            "avg_endgame_worlds": round(agg["endgame_worlds"] / eg_n, 1) if agg["endgame_exact"] else 0.0,
            "mean_endgame_ms": round(agg["endgame_ms"] / eg_n, 1) if agg["endgame_exact"] else 0.0,
        },
    }


def _write_suite(path: Path, records: list[dict[str, Any]]) -> None:
    frozen = json.loads((_REPO_ROOT / "research/frozen.json").read_text())
    if hashlib.sha256(json.dumps(records).encode()).hexdigest() != frozen[f"research/{path.name}"]:
        raise ValueError(f"Generated {path.name} differs from the frozen suite. Refusing to overwrite.")
    write_json(path, records)


def cmd_generate(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_path = out_dir / "deals_dev100.json"
    if not dev_path.exists() or args.force:
        rng = random.Random(20260101)
        deals = [random_deal(rng) for _ in range(100)]
        _write_suite(dev_path, deals)
        print(f"Wrote {dev_path} ({len(deals)} deals)")

    test_path = out_dir / "deals_test200.json"
    if not test_path.exists() or args.force:
        rng = random.Random(20260202)
        deals = [random_deal(rng) for _ in range(200)]
        _write_suite(test_path, deals)
        print(f"Wrote {test_path} ({len(deals)} deals)")

    eg_path = out_dir / "endgame_dev100.json"
    if not eg_path.exists() or args.force:
        rng = random.Random(20260303)
        reg = ModelRegistry(resnet_dir=_REPO_ROOT / "weights/resnet", root_student_dir="off")
        frozen = json.loads((_REPO_ROOT / "research/frozen.json").read_text())
        for seat, actual in resnet_hashes(reg).items():
            if actual != frozen[f"weights/resnet/{seat}.ckpt"]:
                raise ValueError(f"Unexpected frozen ResNet weights for {seat}")
        reg.load_resnet()
        puzzles: list[dict[str, Any]] = []
        tried = 0
        while len(puzzles) < 100 and tried < 500:
            tried += 1
            g = game_from_deal(random_deal(rng))
            while True:
                total_left = sum(len(g.hands[p]) for p in POSITIONS)
                if total_left <= 22:
                    acts = legal_actions(g.hands[g.pos], g.last_move)
                    hand_len = len(g.hands[g.pos])
                    has_instant_win = any(len(a) == hand_len for a in acts)
                    if len(acts) >= 2 and not has_instant_win and total_left >= 8:
                        puzzles.append(g.to_dict())
                        break
                chosen = choose_resnet_action(g.to_state(), reg)
                if g.step(chosen) is not None:
                    break
        if len(puzzles) != 100:
            raise RuntimeError("Could not generate 100 endgame puzzles")
        _write_suite(eg_path, puzzles)
        print(f"Wrote {eg_path} ({len(puzzles)} puzzles from {tried} deals)")

    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    # Validate in the parent so bad paths cannot cause repeated worker restarts.
    registry = ModelRegistry()
    if args.opp == "sft":
        sft = registry.resnet_sft_dir
        if sft is None or not (sft / "landlord.ckpt").is_file():
            raise ValueError("--opp sft requires the Landlord SFT checkpoint")
    items = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    if args.limit and args.limit < len(items):
        items = items[: args.limit]
    is_endgame = args.mode == "endgame"

    tasks = [
        {
            "idx": i,
            "item": item,
            "is_endgame": is_endgame,
            "cand_agent": args.cand,
            "opp_agent": args.opp,
            "budget_sec": args.budget,
            "top_k": args.top_k,
            "seed": args.seed,
        }
        for i, item in enumerate(items)
    ]

    t0 = time.perf_counter()
    procs = max(1, min(int(args.procs), len(tasks)))
    if procs == 1:
        _init_worker()
        results = [_play_pair_task(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=procs, initializer=_init_worker, initargs=()) as pool:
            results = []
            for done_i, r in enumerate(pool.imap_unordered(_play_pair_task, tasks), 1):
                results.append(r)
                if done_i % 20 == 0 or done_i == len(tasks):
                    el = time.perf_counter() - t0
                    w = sum(int(x["landlord"]["won"]) + int(x["peasants"]["won"]) for x in results)
                    adp = sum(x["landlord"]["unit_score"] + x["peasants"]["unit_score"] for x in results) / (2 * len(results))
                    print(
                        f"[{args.label}] {done_i}/{len(tasks)} deals ({el:.1f}s): "
                        f"WP={100.0*w/(2*len(results)):.1f}%, unit_ADP={adp:+.4f}",
                        flush=True,
                    )
        results.sort(key=lambda r: r["idx"])

    elapsed = time.perf_counter() - t0
    summary = summarize(
        results,
        label=args.label,
        elapsed_sec=elapsed,
        meta={
            "suite": str(args.suite),
            "suite_sha256": digest(Path(args.suite)),
            "current_resnet_sha256": resnet_hashes(registry),
            "original_resnet_sha256": resnet_hashes(ModelRegistry(resnet_sft_dir="off", root_student_dir="off")),
            "mode": args.mode,
            "cand": args.cand,
            "opp": args.opp,
            "budget_sec": args.budget,
            "top_k": args.top_k,
            "procs": procs,
            "seed": args.seed,
        },
    )
    summary["pairs"] = results
    if registry.root_student is not None:
        summary["meta"]["root_student_dir"] = str(registry.root_student.student_dir)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "pairs"}, indent=2), flush=True)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {out_p}", flush=True)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="doudizhu-ai auto-research benchmark harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--out-dir", default=str(_REPO_ROOT / "research"))
    p_gen.add_argument("--force", action="store_true")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--label", required=True)
    p_ev.add_argument("--suite", required=True)
    p_ev.add_argument("--mode", choices=("full", "endgame"), default="full")
    p_ev.add_argument("--cand", choices=("current", "resnet"), default="current")
    p_ev.add_argument("--opp", choices=("resnet", "sft"), default="resnet")
    p_ev.add_argument("--budget", type=float, default=1.0)
    p_ev.add_argument("--top-k", type=int, default=6)
    p_ev.add_argument("--procs", type=int, default=32)
    p_ev.add_argument("--limit", type=int, default=0)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.add_argument("--json-out", type=str, default=None)

    args = parser.parse_args()
    if args.cmd == "generate":
        return cmd_generate(args)
    return cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
