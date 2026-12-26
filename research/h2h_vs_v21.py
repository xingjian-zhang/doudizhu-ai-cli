#!/usr/bin/env python3
"""Direct 600-game (dev100 + test200) symmetric H2H against authentic v2.1-belief-ar (d3472ab)."""

from __future__ import annotations

import argparse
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_play
from doudizhu_ai.state import classic_terminal_score
from research.eval_suite import game_from_deal

_CAND_REG: ModelRegistry | None = None
_BASE_REG: ModelRegistry | None = None
_CAND_CFG: dict[str, Any] = {}


def _init_worker(student_dir: str, sft_dir: str, rollout_mode: str, prior_alpha: float, z_lcb: float) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _CAND_REG, _BASE_REG, _CAND_CFG
    _CAND_REG = ModelRegistry(student_dir=student_dir, resnet_sft_dir=sft_dir)
    _CAND_REG.load_resnet()
    _CAND_REG.load_adp()
    if _CAND_REG.has_student():
        _CAND_REG.load_student()

    _BASE_REG = ModelRegistry(student_dir="off", resnet_sft_dir="off")
    _BASE_REG.load_resnet()
    _BASE_REG.load_adp()

    _CAND_CFG = {
        "rollout_mode": rollout_mode,
        "prior_alpha": prior_alpha,
        "z_lcb": z_lcb,
    }


def _play_pair(task: tuple[int, dict[str, Any], float, int]) -> dict[str, Any]:
    idx, deal, budget, base_seed = task
    assert _CAND_REG is not None and _BASE_REG is not None
    base = game_from_deal(deal)
    out: dict[str, Any] = {"idx": idx}

    for side_i, cand_side in enumerate(("landlord", "peasants")):
        g = base.clone()
        rng = random.Random(base_seed * 100003 + idx * 17 + side_i)
        while True:
            st = g.to_state()
            is_c = (cand_side == "landlord" and g.pos == "landlord") or (
                cand_side == "peasants" and g.pos != "landlord"
            )
            ms = rng.randint(0, 2**31 - 1)
            if is_c:
                os.environ["DOUDIZHU_PIMC_PRIOR_ALPHA"] = str(_CAND_CFG["prior_alpha"])
                os.environ["DOUDIZHU_PIMC_Z_LCB"] = str(_CAND_CFG["z_lcb"])
                rpol = _CAND_CFG["rollout_mode"] if _CAND_REG.has_student() else "adp"
                try:
                    res = search_play(st, _CAND_REG, budget_sec=budget, top_k=6, workers=1, mode="auto", rollout_policy=rpol, seed=ms)
                except ValueError:
                    res = search_play(st, _CAND_REG, budget_sec=0.0, top_k=6, workers=1, mode="fast", seed=ms)
            else:
                os.environ["DOUDIZHU_PIMC_PRIOR_ALPHA"] = "0.0"
                os.environ["DOUDIZHU_PIMC_Z_LCB"] = "1.85"
                try:
                    res = search_play(st, _BASE_REG, budget_sec=budget, top_k=6, workers=1, mode="auto", rollout_policy="adp", seed=ms)
                except ValueError:
                    res = search_play(st, _BASE_REG, budget_sec=0.0, top_k=6, workers=1, mode="fast", seed=ms)
            w = g.step(list(res["best_action"]["cards"]))
            if w is not None:
                sc = classic_terminal_score(w, g.bomb_count, g.landlord_moves, g.peasant_moves)
                ts = sc["landlord"] if cand_side == "landlord" else (sc["landlord_down"] + sc["landlord_up"])
                out[cand_side] = {"won": w == cand_side, "unit_score": float(ts) / 2.0}
                break
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--student-dir", default="off")
    p.add_argument("--sft-dir", default="off")
    p.add_argument("--rollout-mode", default="hybrid_student")
    p.add_argument("--prior-alpha", type=float, default=0.0)
    p.add_argument("--z-lcb", type=float, default=1.85)
    p.add_argument("--budget", type=float, default=1.0)
    p.add_argument("--procs", type=int, default=36)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label", required=True)
    p.add_argument("--json-out", required=True)
    args = p.parse_args()

    deals = (
        json.loads((_REPO_ROOT / "research" / "deals_dev100.json").read_text())
        + json.loads((_REPO_ROOT / "research" / "deals_test200.json").read_text())
    )
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    tasks = [(i, d, args.budget, args.seed) for i, d in enumerate(deals)]
    init_args = (args.student_dir, args.sft_dir, args.rollout_mode, args.prior_alpha, args.z_lcb)
    with ctx.Pool(processes=args.procs, initializer=_init_worker, initargs=init_args) as pool:
        res = list(pool.imap_unordered(_play_pair, tasks))
    res.sort(key=lambda r: r["idx"])

    n = len(res)
    ll_w = sum(1 for r in res if r["landlord"]["won"])
    fm_w = sum(1 for r in res if r["peasants"]["won"])
    ll_s = [r["landlord"]["unit_score"] for r in res]
    fm_s = [r["peasants"]["unit_score"] for r in res]
    deltas = [(a + b) / 2.0 for a, b in zip(ll_s, fm_s)]
    m = statistics.mean(deltas)
    se = statistics.stdev(deltas) / math.sqrt(n)
    t = m / se if se > 1e-12 else 0.0
    sw = sum(1 for r in res if r["landlord"]["won"] and r["peasants"]["won"])
    lo = sum(1 for r in res if not r["landlord"]["won"] and not r["peasants"]["won"])
    summary = {
        "label": args.label,
        "deals": n,
        "games": 2 * n,
        "overall_wp": round((ll_w + fm_w) / (2 * n), 4),
        "overall_unit_adp": round(m, 4),
        "paired_se": round(se, 4),
        "paired_t": round(t, 3),
        "as_landlord_wp": round(ll_w / n, 4),
        "as_landlord_unit_adp": round(statistics.mean(ll_s), 4),
        "as_farmers_wp": round(fm_w / n, 4),
        "as_farmers_unit_adp": round(statistics.mean(fm_s), 4),
        "deal_pairs": f"{sw}W / {n - sw - lo}D / {lo}L",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
