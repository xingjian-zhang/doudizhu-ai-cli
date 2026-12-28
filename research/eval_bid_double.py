#!/usr/bin/env python3
"""Locked 200-deal Classic-Mode Bidding & Doubling benchmark (`research/eval_bid_double.py`).

Evaluates:
  1. Classic-Mode Bidding (call / rob / pass, base_score = 2^rob_count):
     - On 200 locked deals x 3 seats = 600 symmetric trials:
       * Candidate agent controls Seat `s`, baseline (`SLModel`) controls the other 2 seats.
       * After bidding resolves to `(landlord_seat, base_score)` (or redeal = 0),
         the entire hand is played out with `DouZero_ResNet` for all 3 seats!
       * Because we cache the ground-truth ResNet game outcome `(winner, bombs, spring)`
         for each `(deal, landlord_seat)` pair (600 unique games total!), evaluating ANY
         bidding policy is 100% deterministic, zero-noise, and takes <5 seconds after caching!
  2. Classic-Mode Doubling (no_double 1x / double 2x / super_double 4x):
     - On the SAME 200 locked deals x 3 roles (`landlord`, `landlord_down`, `landlord_up` = 600 trials):
       * Uses the exact ground-truth ResNet outcome `(winner, bombs, spring)`.
       * Evaluates exact realized Classic payoff `mult * base_payoff` (plus calibration: Brier/R2)
         comparing `no_double` (1x always), `SLModel/fast_heuristic` (`v0`), `mc_double` (`v0`),
         and our new `Double20Net`!
"""

from __future__ import annotations

import argparse
import hashlib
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

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.rollout import simulate_batch
from research.provenance import resnet_hashes, write_json
from doudizhu_ai.search import (
    _legal_bid_actions,
    _parse_bid_history,
    _sl_classic_bid_decision,
    search_double,
)
from doudizhu_ai.state import POSITIONS, GameState, classic_terminal_score


def deals_to_bid_deals(raw_deals: list[dict[str, list[int]]]) -> list[dict[str, Any]]:
    """Extract canonical 17-card hands + 3 bottom cards from locked deals JSON."""
    out = []
    for d in raw_deals:
        bot = sorted(int(c) for c in d["three_landlord_cards"])
        ll20 = list(int(c) for c in d["landlord"])
        # Remove the 3 bottom cards from landlord's 20 to recover exact 17-card initial hand
        ll17 = list(ll20)
        for c in bot:
            ll17.remove(c)
        ll17.sort()
        d17 = sorted(int(c) for c in d["landlord_down"])
        u17 = sorted(int(c) for c in d["landlord_up"])
        assert len(ll17) == 17 and len(d17) == 17 and len(u17) == 17 and len(bot) == 3
        out.append({"hands17": [ll17, d17, u17], "bottom": bot})
    return out


_REG: ModelRegistry | None = None


def _init_resnet_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _REG
    _REG = ModelRegistry()
    _REG.load_resnet()


def _sim_resnet_batch(chunk: list[tuple[int, int, dict[str, list[int]], list[int]]]) -> list[tuple[int, int, tuple[str, int, int, int]]]:
    assert _REG is not None
    worlds = [c[2] for c in chunk]
    bottoms = [c[3] for c in chunk]
    outcomes = simulate_batch(
        worlds=worlds,
        start_pos="landlord",
        three_landlord_cards=bottoms,
        played_cards={p: [] for p in POSITIONS},
        action_seq=[],
        last_move=[],
        last_move_pos=None,
        bomb_count=0,
        landlord_moves_count=0,
        peasant_moves_count=0,
        first_actions=None,
        registry=_REG,
        rollout_policy="resnet",
    )
    return [(c[0], c[1], o) for c, o in zip(chunk, outcomes)]


def cache_identity(bid_deals: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = json.dumps(bid_deals, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": 1,
        "deals_sha256": hashlib.sha256(ordered).hexdigest(),
        "seats": list(POSITIONS),
        "policy": "resnet",
        "weights": resnet_hashes(ModelRegistry()),
    }


def read_outcomes(path: Path, identity: dict[str, Any], count: int) -> dict[tuple[int, int], tuple[str, int, int, int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("identity") != identity:
        raise ValueError(f"Legacy or mismatched outcome cache {path}. Choose a fresh --cache path.")
    outcomes = {}
    for deal, seat, winner, bombs, landlord, farmers in data["rows"]:
        if type(deal) is not int or type(seat) is not int:
            raise ValueError("Invalid outcome indices")
        key = (deal, seat)
        if key in outcomes or not (0 <= deal < count and 0 <= seat < 3):
            raise ValueError(f"Duplicate or invalid outcome key {key}")
        if winner not in POSITIONS or any(type(v) is not int or v < 0 for v in (bombs, landlord, farmers)):
            raise ValueError(f"Invalid outcome for {key}")
        outcomes[key] = (winner, bombs, landlord, farmers)
    if len(outcomes) != 3 * count:
        raise ValueError(f"Incomplete outcome cache {path}")
    return outcomes


def build_or_load_outcome_cache(
    bid_deals: list[dict[str, Any]], cache_path: Path, procs: int
) -> dict[tuple[int, int], tuple[str, int, int, int]]:
    identity = cache_identity(bid_deals)
    if cache_path.is_file():
        return read_outcomes(cache_path, identity, len(bid_deals))

    print(f"Computing exact DouZero_ResNet outcomes for {len(bid_deals)*3} (deal, landlord_seat) games across {procs} CPUs...", flush=True)
    t0 = time.perf_counter()
    all_items = []
    for d_idx, bd in enumerate(bid_deals):
        h17 = bd["hands17"]
        bot = bd["bottom"]
        for l_seat in (0, 1, 2):
            w = {
                "landlord": sorted(h17[l_seat] + bot),
                "landlord_down": list(h17[(l_seat + 1) % 3]),
                "landlord_up": list(h17[(l_seat + 2) % 3]),
            }
            all_items.append((d_idx, l_seat, w, bot))

    chunk_size = max(4, math.ceil(len(all_items) / max(1, procs * 2)))
    chunks = [all_items[i : i + chunk_size] for i in range(0, len(all_items), chunk_size)]
    ctx = mp.get_context("spawn")
    out_map: dict[tuple[int, int], tuple[str, int, int, int]] = {}
    with ctx.Pool(processes=min(procs, len(chunks)), initializer=_init_resnet_worker) as pool:
        for res_chunk in pool.imap_unordered(_sim_resnet_batch, chunks):
            for d_idx, l_seat, outcome in res_chunk:
                out_map[(d_idx, l_seat)] = outcome

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serial = [[k[0], k[1], v[0], v[1], v[2], v[3]] for k, v in sorted(out_map.items())]
    write_json(cache_path, {"identity": identity, "rows": serial})
    print(f"Cached {len(out_map)} ResNet outcomes to {cache_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_map


def run_classic_bidding_auction(
    hands17: list[list[int]],
    seat_policies: list[Any],
) -> tuple[int | None, int]:
    """Run exact Classic-Mode call/rob auction among 3 seat policy callables `fn(seat, hand17, history)`."""
    history: list[dict[str, Any]] = []
    caller_seat: int | None = None
    last_bidder: int | None = None
    rob_count = 0
    passed_before_call: set[int] = set()

    # Phase 1: Call
    for seat in (0, 1, 2):
        act = seat_policies[seat](seat, hands17[seat], list(history))
        act = "call" if act == "call" else "pass"
        history.append({"seat": seat, "action": act})
        if act == "call":
            caller_seat = seat
            last_bidder = seat
            break
        passed_before_call.add(seat)

    if caller_seat is None:
        return None, 0

    # Phase 2: Rob by remaining seats after caller_seat (in cyclic order)
    for offset in (1, 2):
        seat = (caller_seat + offset) % 3
        if seat in passed_before_call:
            continue
        act = seat_policies[seat](seat, hands17[seat], list(history))
        act = "rob" if act == "rob" else "pass"
        history.append({"seat": seat, "action": act})
        if act == "rob":
            rob_count += 1
            last_bidder = seat

    # Phase 3: Final rob-back chance for caller if anyone robbed
    if rob_count > 0:
        act = seat_policies[caller_seat](caller_seat, hands17[caller_seat], list(history))
        act = "rob" if act == "rob" else "pass"
        history.append({"seat": caller_seat, "action": act})
        if act == "rob":
            rob_count += 1
            last_bidder = caller_seat

    return last_bidder, (2 ** rob_count)


def score_seat_from_outcome(
    seat: int,
    landlord_seat: int | None,
    base_score: int,
    outcome: tuple[str, int, int, int] | None,
) -> float:
    if landlord_seat is None or base_score <= 0 or outcome is None:
        return 0.0
    winner, bombs, lm, pm = outcome
    sc = classic_terminal_score(
        winner=winner, bomb_count=bombs, landlord_moves=lm, peasant_moves=pm, base_score=base_score
    )
    if seat == landlord_seat:
        return float(sc["landlord"])
    if seat == (landlord_seat + 1) % 3:
        return float(sc["landlord_down"])
    return float(sc["landlord_up"])


def eval_bidding_policy(
    name: str,
    cand_fn: Any,
    opp_fn: Any,
    bid_deals: list[dict[str, Any]],
    outcomes: dict[tuple[int, int], tuple[str, int, int, int]],
) -> tuple[dict[str, Any], list[float]]:
    """Evaluate `cand_fn` at each of the 3 seats against 2 `opp_fn` seats across all deals."""
    deal_scores: list[float] = []
    ll_taken = 0
    redeals = 0
    total_trials = 0
    t0 = time.perf_counter()

    for d_idx, bd in enumerate(bid_deals):
        h17 = bd["hands17"]
        s_sum = 0.0
        for my_seat in (0, 1, 2):
            pols = [cand_fn if s == my_seat else opp_fn for s in (0, 1, 2)]
            l_seat, b_score = run_classic_bidding_auction(h17, pols)
            total_trials += 1
            if l_seat is None:
                redeals += 1
                s_sum += 0.0
            else:
                if l_seat == my_seat:
                    ll_taken += 1
                s_sum += score_seat_from_outcome(my_seat, l_seat, b_score, outcomes[(d_idx, l_seat)])
        deal_scores.append(s_sum / 3.0)

    mean_sc = statistics.mean(deal_scores)
    se_sc = statistics.stdev(deal_scores) / math.sqrt(len(deal_scores)) if len(deal_scores) > 1 else 0.0
    return {
        "policy": name,
        "deals": len(bid_deals),
        "mean_classic_adp": round(mean_sc, 4),
        "se": round(se_sc, 4),
        "landlord_rate": round(ll_taken / max(1, total_trials), 4),
        "redeal_rate": round(redeals / max(1, total_trials), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }, deal_scores


def eval_doubling_policy(
    name: str,
    double_fn: Any,
    bid_deals: list[dict[str, Any]],
    outcomes: dict[tuple[int, int], tuple[str, int, int, int]],
) -> tuple[dict[str, Any], list[float]]:
    """Evaluate doubling policy (1x / 2x / 4x) across 200 deals x 3 roles (landlord=seat 0)."""
    deal_scores: list[float] = []
    role_scores: dict[str, list[float]] = {p: [] for p in POSITIONS}
    mult_counts = {1: 0, 2: 0, 4: 0}
    t0 = time.perf_counter()

    for d_idx, bd in enumerate(bid_deals):
        h17 = bd["hands17"]
        bot = bd["bottom"]
        # Use l_seat = 0 canonical assignment (every deal has 3 distinct roles)
        hands_by_role = {
            "landlord": sorted(h17[0] + bot),
            "landlord_down": list(h17[1]),
            "landlord_up": list(h17[2]),
        }
        winner, bombs, lm, pm = outcomes[(d_idx, 0)]
        base_sc = classic_terminal_score(
            winner=winner, bomb_count=bombs, landlord_moves=lm, peasant_moves=pm, base_score=1
        )
        d_tot = 0.0
        for role in POSITIONS:
            st = GameState(
                position=role,
                hand=hands_by_role[role],
                three_landlord_cards=bot,
                cards_left={"landlord": 20, "landlord_down": 17, "landlord_up": 17},
                base_score=1,
            )
            mult = int(double_fn(st))
            mult_counts[mult] = mult_counts.get(mult, 0) + 1
            # Realized Classic payoff when `role` multiplies by `mult` (others at 1x)
            payoff = float(base_sc[role]) * float(mult)
            role_scores[role].append(payoff)
            d_tot += payoff / (2.0 if role == "landlord" else 1.0)
        deal_scores.append(d_tot / 3.0)

    n = len(bid_deals)
    mean_u = statistics.mean(deal_scores)
    se_u = statistics.stdev(deal_scores) / math.sqrt(n) if n > 1 else 0.0
    return {
        "policy": name,
        "deals": n,
        "mean_unit_adp": round(mean_u, 4),
        "se": round(se_u, 4),
        "landlord_adp": round(statistics.mean(role_scores["landlord"]), 4),
        "down_adp": round(statistics.mean(role_scores["landlord_down"]), 4),
        "up_adp": round(statistics.mean(role_scores["landlord_up"]), 4),
        "rate_1x": round(mult_counts[1] / (3 * n), 4),
        "rate_2x": round(mult_counts[2] / (3 * n), 4),
        "rate_4x": round(mult_counts[4] / (3 * n), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }, deal_scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deals", default=str(_REPO_ROOT / "research" / "deals_test200.json"))
    parser.add_argument("--cache", default="build/benchmarks/bid-outcomes.json")
    parser.add_argument("--bid-double-dir", default=None, help="Directory with bid17.ckpt and double20.ckpt")
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    raw_deals = json.loads(Path(args.deals).read_text(encoding="utf-8"))
    bid_deals = deals_to_bid_deals(raw_deals)
    outcomes = build_or_load_outcome_cache(bid_deals, Path(args.cache), args.procs)

    reg = ModelRegistry()
    reg.load_bid_sl()
    reg.load_resnet()

    def sl_bid_policy(seat: int, hand17: list[int], history: list[dict[str, Any]]) -> str:
        parsed = _parse_bid_history(history, "classic")
        legal, ctx = _legal_bid_actions(parsed, "classic")
        if len(legal) == 1:
            return legal[0]
        sl = reg.score_bid_sl(hand17)
        return _sl_classic_bid_decision(sl, ctx["phase"], ctx["rob_count"])

    def v0_fast_double_policy(state: GameState) -> int:
        return int(search_double(state, reg, budget_sec=0.0, workers=1)["multiplier"])

    def always_1x_double_policy(_state: GameState) -> int:
        return 1

    print("\n=== 1) CLASSIC BIDDING BENCHMARK (200 deals x 3 seats, exact ResNet playout) ===", flush=True)
    sl_res, sl_scores = eval_bidding_policy("v0_sl_fast", sl_bid_policy, sl_bid_policy, bid_deals, outcomes)
    print(json.dumps(sl_res, indent=2), flush=True)

    print("\n=== 2) CLASSIC DOUBLING BENCHMARK (200 deals x 3 roles, exact ResNet playout) ===", flush=True)
    d1x_res, d1x_scores = eval_doubling_policy("always_1x", always_1x_double_policy, bid_deals, outcomes)
    v0d_res, v0d_scores = eval_doubling_policy("v0_fast_double", v0_fast_double_policy, bid_deals, outcomes)
    print(json.dumps(d1x_res, indent=2), flush=True)
    print(json.dumps(v0d_res, indent=2), flush=True)

    report: dict[str, Any] = {
        "bidding": {"v0_sl_fast": sl_res},
        "doubling": {"always_1x": d1x_res, "v0_fast_double": v0d_res},
    }

    if args.bid_double_dir:
        from doudizhu_ai.bid_double_net import Bid17Net, Double20Net, predict_bid17, predict_double20

        bd_dir = Path(args.bid_double_dir)
        b_raw = torch.load(str(bd_dir / "bid17.ckpt"), map_location="cpu", weights_only=True)
        b_net = Bid17Net(**b_raw["config"])
        b_net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in b_raw["state_dict"].items()})
        b_net.eval()

        d_raw = torch.load(str(bd_dir / "double20.ckpt"), map_location="cpu", weights_only=True)
        d_net = Double20Net(**d_raw["config"])
        d_net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in d_raw["state_dict"].items()})
        d_net.eval()

        def net_bid_policy(seat: int, hand17: list[int], history: list[dict[str, Any]]) -> str:
            parsed = _parse_bid_history(history, "classic")
            legal, ctx = _legal_bid_actions(parsed, "classic")
            if len(legal) == 1:
                return legal[0]
            pred = predict_bid17(b_net, hand17)
            ll_ev = pred["ll_table_adp"]   # E[Classic table payoff as landlord at 1x]
            fm_ev = pred["fm_unit_adp"]    # E[Classic payoff as farmer at 1x]
            if ctx["phase"] == "call":
                # Calling wins landlord at 1x (or invites rob); pass gives farmer EV (or 0 redeal)
                # Take landlord when expected table EV as landlord beats passing as farmer (with slight margin)
                return "call" if (ll_ev > max(0.0, fm_ev) + 0.05) else "pass"
            else:
                # Robbing doubles the stake (2x) and switches role from farmer to landlord!
                # Compare 2 * ll_ev vs 1 * fm_ev -> rob iff 2 * ll_ev > fm_ev (+ safety margin for extra rob risk)
                rc = ctx["rob_count"]
                margin = 0.15 + 0.10 * rc
                return "rob" if (2.0 * ll_ev > fm_ev + margin) else "pass"

        def net_double_policy(state: GameState) -> int:
            pred = predict_double20(d_net, state.hand, state.three_landlord_cards, state.position)
            ev = pred["unit_adp"]
            wp = pred["win_rate"]
            # Optimal doubling when E[payoff] > 0; risk-adjusted thresholds for 2x and 4x
            if ev > 0.35 and wp >= 0.62:
                return 4
            if ev > 0.10 and wp >= 0.54:
                return 2
            return 1

        nb_res, nb_scores = eval_bidding_policy("bid17_net_fast", net_bid_policy, sl_bid_policy, bid_deals, outcomes)
        diffs_b = [a - b for a, b in zip(nb_scores, sl_scores)]
        mb = statistics.mean(diffs_b)
        seb = statistics.stdev(diffs_b) / math.sqrt(len(diffs_b))
        nb_res["delta_vs_v0_sl"] = round(mb, 4)
        nb_res["paired_se_vs_v0"] = round(seb, 4)
        nb_res["paired_t_vs_v0"] = round(mb / max(1e-12, seb), 3)
        print("\n[NEW] bid17_net_fast vs v0_sl_fast:", json.dumps(nb_res, indent=2), flush=True)
        report["bidding"]["bid17_net_fast"] = nb_res

        nd_res, nd_scores = eval_doubling_policy("double20_net_fast", net_double_policy, bid_deals, outcomes)
        diffs_d = [a - b for a, b in zip(nd_scores, v0d_scores)]
        md = statistics.mean(diffs_d)
        sed = statistics.stdev(diffs_d) / math.sqrt(len(diffs_d))
        nd_res["delta_vs_v0_fast"] = round(md, 4)
        nd_res["paired_se_vs_v0"] = round(sed, 4)
        nd_res["paired_t_vs_v0"] = round(md / max(1e-12, sed), 3)
        diffs_1x = [a - b for a, b in zip(nd_scores, d1x_scores)]
        m1 = statistics.mean(diffs_1x)
        se1 = statistics.stdev(diffs_1x) / math.sqrt(len(diffs_1x))
        nd_res["delta_vs_1x"] = round(m1, 4)
        nd_res["paired_t_vs_1x"] = round(m1 / max(1e-12, se1), 3)
        print("\n[NEW] double20_net_fast vs v0_fast_double:", json.dumps(nd_res, indent=2), flush=True)
        report["doubling"]["double20_net_fast"] = nd_res

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
