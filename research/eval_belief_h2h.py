#!/usr/bin/env python3
"""Direct symmetric Head-to-Head benchmark between two Neural Belief checkpoints (A vs B).

Both agents run the exact same `search_play` engine, differing ONLY in `DOUDIZHU_BELIEF_PATH`
(and optional temperature). Supports running across `deals_dev100.json`, `deals_test200.json`,
or both combined (300 deals = 600 games) in parallel across 36 CPUs.
"""

from __future__ import annotations

import argparse
import json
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

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai import belief_net as bn_mod
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_play
from doudizhu_ai.state import classic_terminal_score
from doudizhu_ai.simulation import game_from_deal
from research.eval_suite import summarize

_REG: ModelRegistry | None = None
_NET_A: Any = None
_NET_B: Any = None
_TEMP_A: float | None = None
_TEMP_B: float | None = None
_STRAT_A: bool = False
_STRAT_B: bool = False


def _init_h2h(
    path_a: str,
    path_b: str,
    temp_a: float | None,
    temp_b: float | None,
    strat_a: bool = False,
    strat_b: bool = False,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _REG, _NET_A, _NET_B, _TEMP_A, _TEMP_B, _STRAT_A, _STRAT_B
    _REG = ModelRegistry()
    _REG.load_resnet()
    _REG.load_adp()
    _NET_A = bn_mod.load_fast_belief_net(path_a)
    _NET_B = bn_mod.load_fast_belief_net(path_b)
    _TEMP_A = temp_a
    _TEMP_B = temp_b
    _STRAT_A = strat_a
    _STRAT_B = strat_b


def _set_active_net(net: Any, temp: float | None, strat: bool = False) -> None:
    bn_mod._DEFAULT_BELIEF_NET = net
    bn_mod._DEFAULT_BELIEF_NET_PATH = "__h2h_injected__"
    os.environ["DOUDIZHU_BELIEF_PATH"] = "__h2h_injected__"
    os.environ["DOUDIZHU_BELIEF_STRATIFIED"] = "1" if strat else "0"
    if temp is not None:
        os.environ["DOUDIZHU_BELIEF_TEMP"] = str(temp)
    else:
        os.environ.pop("DOUDIZHU_BELIEF_TEMP", None)


def _play_pair(task: dict[str, Any]) -> dict[str, Any]:
    assert _REG is not None
    idx = task["idx"]
    base_game = game_from_deal(task["deal"])
    budget_sec = task["budget_sec"]
    top_k = task["top_k"]
    base_seed = task["seed"]

    # Monkeypatch get_default_belief_net to return _DEFAULT_BELIEF_NET directly
    bn_mod.get_default_belief_net = lambda: bn_mod._DEFAULT_BELIEF_NET  # type: ignore[assignment]
    from doudizhu_ai import rollout as _rmod
    if not getattr(_rmod, "_h2h_fallback_wrapped", False):
        _orig_lm = _rmod._legal_moves

        def _safe_lm(hands, lasts):
            try:
                return _orig_lm(hands, lasts)
            except ValueError:
                import numpy as _np
                from doudizhu_ai.cards import legal_actions as _py_legal_actions

                rows = []
                offsets = [0]
                for hand, last in zip(hands, lasts):
                    moves = _py_legal_actions(
                        _np.repeat(_rmod._CODES, hand).tolist(),
                        _np.repeat(_rmod._CODES, last).tolist(),
                    )
                    rows.extend(_rmod.to_counts(m) for m in moves)
                    offsets.append(len(rows))
                return _np.array(rows, dtype=_np.int16).reshape(-1, 15), _np.array(offsets)

        _rmod._legal_moves = _safe_lm
        _rmod._h2h_fallback_wrapped = True

    pair_out: dict[str, Any] = {"idx": idx}
    for side_idx, cand_side in enumerate(("landlord", "peasants")):
        g = base_game.clone()
        rng = random.Random(base_seed * 100003 + idx * 17 + side_idx)
        telemetry = {
            "total_turns": 0, "forced": 0, "base_resnet": 0, "pimc": 0,
            "endgame_exact": 0, "pimc_worlds": 0, "endgame_worlds": 0,
            "endgame_nodes": 0, "pimc_ms": 0.0, "endgame_ms": 0.0,
            "overrides": 0, "non_forced": 0,
        }
        while True:
            state = g.to_state()
            is_a = (
                (cand_side == "landlord" and g.pos == "landlord")
                or (cand_side == "peasants" and g.pos != "landlord")
            )
            if is_a:
                _set_active_net(_NET_A, _TEMP_A, _STRAT_A)
            else:
                _set_active_net(_NET_B, _TEMP_B, _STRAT_B)
            move_seed = rng.randint(0, 2**31 - 1)
            res = search_play(
                state=state, registry=_REG, budget_sec=budget_sec, top_k=top_k,
                workers=1, mode="auto", rollout_policy="adp", seed=move_seed,
            )
            chosen = list(res["best_action"]["cards"])
            if is_a:
                telemetry["total_turns"] += 1
                strat = res.get("strategy_used", "")
                st = res.get("stats", {})
                if strat == "forced_single_legal":
                    telemetry["forced"] += 1
                else:
                    telemetry["non_forced"] += 1
                    cands = res.get("candidates", [])
                    if cands:
                        best_prior = max(cands, key=lambda c: c.get("base_score", -1e9))
                        if cands[0].get("cards") != best_prior.get("cards"):
                            telemetry["overrides"] += 1
                    if strat == "endgame_exact":
                        telemetry["endgame_exact"] += 1
                        telemetry["endgame_worlds"] += int(st.get("worlds_evaluated", 0))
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
                    winner=winner, bomb_count=g.bomb_count,
                    landlord_moves=g.landlord_moves, peasant_moves=g.peasant_moves,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Direct H2H between two belief checkpoints")
    parser.add_argument("--label", required=True)
    parser.add_argument("--path-a", required=True)
    parser.add_argument("--path-b", required=True)
    parser.add_argument("--temp-a", type=float, default=None)
    parser.add_argument("--temp-b", type=float, default=None)
    parser.add_argument("--strat-a", action="store_true")
    parser.add_argument("--strat-b", action="store_true")
    parser.add_argument("--suites", nargs="+", required=True)
    parser.add_argument("--budget", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args()

    deals: list[dict[str, Any]] = []
    for sp in args.suites:
        deals.extend(json.loads(Path(sp).read_text(encoding="utf-8")))

    tasks = [
        {"idx": i, "deal": d, "budget_sec": args.budget, "top_k": args.top_k, "seed": args.seed}
        for i, d in enumerate(deals)
    ]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=min(args.procs, len(tasks)),
        initializer=_init_h2h,
        initargs=(args.path_a, args.path_b, args.temp_a, args.temp_b, args.strat_a, args.strat_b),
    ) as pool:
        results = []
        for done_i, r in enumerate(pool.imap_unordered(_play_pair, tasks), 1):
            results.append(r)
            if done_i % 40 == 0 or done_i == len(tasks):
                el = time.perf_counter() - t0
                w = sum(int(x["landlord"]["won"]) + int(x["peasants"]["won"]) for x in results)
                adp = sum(x["landlord"]["unit_score"] + x["peasants"]["unit_score"] for x in results) / (2 * len(results))
                print(f"[{args.label}] {done_i}/{len(tasks)} deals ({el:.1f}s): WP={100*w/(2*len(results)):.1f}%, ADP={adp:+.4f}", flush=True)
    results.sort(key=lambda r: r["idx"])
    summary = summarize(
        results, label=args.label, elapsed_sec=time.perf_counter() - t0,
        meta={"path_a": args.path_a, "path_b": args.path_b, "suites": args.suites, "budget": args.budget},
    )
    print(json.dumps(summary, indent=2), flush=True)
    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
