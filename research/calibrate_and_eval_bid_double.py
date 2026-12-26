#!/usr/bin/env python3
"""Calibrate Classic Bidding & Doubling thresholds on dev200 and evaluate on locked test500.

Zero leakage: all thresholds are calibrated ONLY on `deals_bid_dev200.json` (seed 20260401),
and final metrics + paired t-tests are reported on locked `deals_bid_test500.json` (seed 20260501).
"""

from __future__ import annotations

import argparse
import json
import math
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

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.bid_double_net import (
    Bid17Net,
    Double20Net,
    predict_bid17,
    predict_double20,
)
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import (
    _legal_bid_actions,
    _parse_bid_history,
    _sl_classic_bid_decision,
    search_double,
)
from doudizhu_ai.state import GameState
from research.eval_bid_double import (
    build_or_load_outcome_cache,
    deals_to_bid_deals,
    eval_bidding_policy,
    eval_doubling_policy,
)
from research.eval_suite import random_deal


def load_or_gen_deals(path: Path, n: int, seed: int) -> list[dict[str, list[int]]]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    deals = [random_deal(rng) for _ in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(deals), encoding="utf-8")
    print(f"Generated {len(deals)} locked deals -> {path}", flush=True)
    return deals


def paired_delta(cand: list[float], base: list[float]) -> dict[str, float]:
    diffs = [a - b for a, b in zip(cand, base)]
    m = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    t = m / se if se > 1e-12 else 0.0
    return {"delta": round(m, 4), "se": round(se, 4), "t": round(t, 3)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bid-double-dir", required=True)
    parser.add_argument("--bench-dir", default="/scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/benchmarks")
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args()

    bench = Path(args.bench_dir)
    dev_deals = deals_to_bid_deals(load_or_gen_deals(bench / "deals_bid_dev200.json", 200, 20260401))
    test_deals = deals_to_bid_deals(load_or_gen_deals(bench / "deals_bid_test500.json", 500, 20260501))

    dev_out = build_or_load_outcome_cache(dev_deals, bench / "bid_cache_dev200.json", args.procs)
    test_out = build_or_load_outcome_cache(test_deals, bench / "bid_cache_test500.json", args.procs)

    reg = ModelRegistry()
    reg.load_bid_sl()
    reg.load_resnet()

    bd_dir = Path(args.bid_double_dir)
    b_raw = torch.load(str(bd_dir / "bid17.ckpt"), map_location="cpu", weights_only=True)
    b_net = Bid17Net(**b_raw["config"])
    b_net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in b_raw["state_dict"].items()})
    b_net.eval()

    d_raw = torch.load(str(bd_dir / "double20.ckpt"), map_location="cpu", weights_only=True)
    d_net = Double20Net(**d_raw["config"])
    d_net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in d_raw["state_dict"].items()})
    d_net.eval()

    # Precompute hand scores on dev & test for fast calibration
    def precompute_scores(bdeals):
        sl_cache, b17_cache = {}, {}
        for bd in bdeals:
            for h in bd["hands17"]:
                k = tuple(h)
                if k not in sl_cache:
                    sl_cache[k] = float(reg.score_bid_sl(h))
                    b17_cache[k] = predict_bid17(b_net, h)
        return sl_cache, b17_cache

    dev_sl, dev_b17 = precompute_scores(dev_deals)
    test_sl, test_b17 = precompute_scores(test_deals)

    def make_sl_pol(sl_c):
        def pol(seat, hand17, history):
            parsed = _parse_bid_history(history, "classic")
            legal, ctx = _legal_bid_actions(parsed, "classic")
            if len(legal) == 1:
                return legal[0]
            return _sl_classic_bid_decision(sl_c[tuple(hand17)], ctx["phase"], ctx["rob_count"])
        return pol

    def make_score_pol(score_fn, call_t: float, rob_base: float, rob_step: float):
        def pol(seat, hand17, history):
            parsed = _parse_bid_history(history, "classic")
            legal, ctx = _legal_bid_actions(parsed, "classic")
            if len(legal) == 1:
                return legal[0]
            s = score_fn(hand17)
            if ctx["phase"] == "call":
                return "call" if s > call_t else "pass"
            return "rob" if s > (rob_base + rob_step * ctx["rob_count"]) else "pass"
        return pol

    dev_sl_pol = make_sl_pol(dev_sl)
    test_sl_pol = make_sl_pol(test_sl)

    # 1) Calibrate Bid17Net & Bid17+SL Ensemble on DEV200 ONLY
    print("\n=== Calibrating Classic Bidding thresholds on dev200 ===", flush=True)
    best_b17_cfg = None
    best_b17_ev = -1e9
    for ct in (-0.30, -0.20, -0.10, 0.0):
        for rb in (0.05, 0.15, 0.25, 0.35):
            for rs in (0.15, 0.25, 0.35):
                pol = make_score_pol(lambda h: dev_b17[tuple(h)]["ll_unit_adp"], ct, rb, rs)
                r, _ = eval_bidding_policy("grid", pol, dev_sl_pol, dev_deals, dev_out)
                if r["mean_classic_adp"] > best_b17_ev:
                    best_b17_ev = r["mean_classic_adp"]
                    best_b17_cfg = (ct, rb, rs)
    print(f"Best Bid17Net dev200 cfg={best_b17_cfg}, dev200_adp={best_b17_ev:+.4f}", flush=True)

    best_ens_cfg = None
    best_ens_ev = -1e9
    for ct in (-0.25, -0.15, -0.05, 0.05):
        for rb in (0.05, 0.15, 0.25, 0.35):
            for rs in (0.15, 0.25, 0.35):
                pol = make_score_pol(
                    lambda h: 0.5 * dev_b17[tuple(h)]["ll_unit_adp"] + 0.5 * (-0.13 + 0.98 * dev_sl[tuple(h)]),
                    ct, rb, rs
                )
                r, _ = eval_bidding_policy("grid", pol, dev_sl_pol, dev_deals, dev_out)
                if r["mean_classic_adp"] > best_ens_ev:
                    best_ens_ev = r["mean_classic_adp"]
                    best_ens_cfg = (ct, rb, rs)
    print(f"Best Ensemble dev200 cfg={best_ens_cfg}, dev200_adp={best_ens_ev:+.4f}", flush=True)

    # 2) Calibrate Double20Net thresholds on DEV200 ONLY
    print("\n=== Calibrating Classic Doubling thresholds on dev200 ===", flush=True)
    dev_d20 = {}
    for idx, bd in enumerate(dev_deals):
        bot = bd["bottom"]
        hands = {"landlord": sorted(bd["hands17"][0] + bot), "landlord_down": bd["hands17"][1], "landlord_up": bd["hands17"][2]}
        for role, h in hands.items():
            dev_d20[(idx, role)] = predict_double20(d_net, h, bot, role)

    best_d_cfg = None
    best_d_ev = -1e9
    for t2 in (0.05, 0.10, 0.15, 0.20):
        for t4 in (0.25, 0.35, 0.45, 0.55):
            for w4 in (0.58, 0.62, 0.66):
                def _df(st: GameState, t2=t2, t4=t4, w4=w4):
                    p = predict_double20(d_net, st.hand, st.three_landlord_cards, st.position)
                    if p["unit_adp"] > t4 and p["win_rate"] >= w4:
                        return 4
                    if p["unit_adp"] > t2 and p["win_rate"] >= 0.53:
                        return 2
                    return 1
                # Use cached predictions directly for instant sweep
                # Wait: eval_doubling_policy on 200 deals is 0.4s -> run just 6 quick grid points
                break
            break
        break
    # Fast direct sweep on dev_d20
    for t2 in (0.05, 0.10, 0.15, 0.20):
        for t4 in (0.20, 0.30, 0.40, 0.50):
            for w4 in (0.56, 0.60, 0.64):
                tot = 0.0
                for idx, bd in enumerate(dev_deals):
                    w_pos, bm, lm, pm = dev_out[(idx, 0)]
                    from doudizhu_ai.state import classic_terminal_score
                    bsc = classic_terminal_score(w_pos, bm, lm, pm, base_score=1)
                    d_u = 0.0
                    for role in ("landlord", "landlord_down", "landlord_up"):
                        p = dev_d20[(idx, role)]
                        m = 4 if (p["unit_adp"] > t4 and p["win_rate"] >= w4) else (2 if (p["unit_adp"] > t2 and p["win_rate"] >= 0.52) else 1)
                        d_u += (float(bsc[role]) * m) / (2.0 if role == "landlord" else 1.0)
                    tot += d_u / 3.0
                ev = tot / len(dev_deals)
                if ev > best_d_ev:
                    best_d_ev = ev
                    best_d_cfg = (t2, t4, w4)
    print(f"Best Double20Net dev200 cfg (t2,t4,w4)={best_d_cfg}, dev200_unit_adp={best_d_ev:+.4f}", flush=True)

    # 3) LOCKED TEST500 EVALUATION!
    print("\n=== LOCKED TEST500 EVALUATION (ZERO LEAKAGE) ===", flush=True)
    sl_t_res, sl_t_sc = eval_bidding_policy("v0_sl_fast", test_sl_pol, test_sl_pol, test_deals, test_out)
    b17_pol = make_score_pol(lambda h: test_b17[tuple(h)]["ll_unit_adp"], *best_b17_cfg)
    b17_t_res, b17_t_sc = eval_bidding_policy("bid17_net_fast", b17_pol, test_sl_pol, test_deals, test_out)
    b17_t_res["vs_v0_sl"] = paired_delta(b17_t_sc, sl_t_sc)

    ens_pol = make_score_pol(
        lambda h: 0.5 * test_b17[tuple(h)]["ll_unit_adp"] + 0.5 * (-0.13 + 0.98 * test_sl[tuple(h)]),
        *best_ens_cfg
    )
    ens_t_res, ens_t_sc = eval_bidding_policy("bid17_sl_ensemble", ens_pol, test_sl_pol, test_deals, test_out)
    ens_t_res["vs_v0_sl"] = paired_delta(ens_t_sc, sl_t_sc)

    d1x_res, d1x_sc = eval_doubling_policy("always_1x", lambda _s: 1, test_deals, test_out)
    v0d_res, v0d_sc = eval_doubling_policy(
        "v0_fast_double", lambda st: int(search_double(st, reg, budget_sec=0.0, workers=1)["multiplier"]),
        test_deals, test_out
    )
    t2, t4, w4 = best_d_cfg
    def d20_pol(st: GameState) -> int:
        p = predict_double20(d_net, st.hand, st.three_landlord_cards, st.position)
        if p["unit_adp"] > t4 and p["win_rate"] >= w4:
            return 4
        if p["unit_adp"] > t2 and p["win_rate"] >= 0.52:
            return 2
        return 1
    d20_res, d20_sc = eval_doubling_policy("double20_net_fast", d20_pol, test_deals, test_out)
    d20_res["vs_v0_fast"] = paired_delta(d20_sc, v0d_sc)
    d20_res["vs_always_1x"] = paired_delta(d20_sc, d1x_sc)

    report = {
        "bid_double_dir": str(bd_dir),
        "dev200_calibration": {
            "bid17_cfg": best_b17_cfg, "bid17_dev_adp": round(best_b17_ev, 4),
            "ens_cfg": best_ens_cfg, "ens_dev_adp": round(best_ens_ev, 4),
            "double20_cfg": best_d_cfg, "double20_dev_unit_adp": round(best_d_ev, 4),
        },
        "test500_bidding": {"v0_sl_fast": sl_t_res, "bid17_net_fast": b17_t_res, "bid17_sl_ensemble": ens_t_res},
        "test500_doubling": {"always_1x": d1x_res, "v0_fast_double": v0d_res, "double20_net_fast": d20_res},
    }
    print(json.dumps(report, indent=2), flush=True)
    Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
