"""Verify integrated `search_bid` & `search_double` APIs (budget=0.0s and 0.5s) on locked test500/test200."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from research.eval_bid_double import cache_identity, deals_to_bid_deals, read_outcomes

from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_bid, search_double
from doudizhu_ai.state import GameState, classic_terminal_score


_REG_ON: ModelRegistry | None = None
_REG_OFF: ModelRegistry | None = None


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _REG_ON, _REG_OFF
    _REG_ON = ModelRegistry()
    _REG_ON.load_adp()
    _REG_ON.load_resnet()
    _REG_ON.load_bid_sl()
    _REG_ON.load_bid17()
    _REG_ON.load_double20()

    _REG_OFF = ModelRegistry(bid_double_dir="off")
    _REG_OFF._adp = _REG_ON._adp
    _REG_OFF._fast_adp = _REG_ON._fast_adp
    _REG_OFF._resnet = _REG_ON._resnet
    _REG_OFF._fast_resnet = _REG_ON._fast_resnet
    _REG_OFF._bid_sl = _REG_ON._bid_sl


def _extract_hands17(deal: dict[str, Any]) -> tuple[list[list[int]], list[int]]:
    bot = list(deal["three_landlord_cards"])
    h0 = list(deal["landlord"])
    for c in bot:
        h0.remove(c)
    return [sorted(h0), sorted(deal["landlord_down"]), sorted(deal["landlord_up"])], bot


def _run_classic_auction(
    hands17: list[list[int]],
    cand_seat: int,
    cand_reg: ModelRegistry,
    opp_reg: ModelRegistry,
    budget_sec: float,
    seed_base: int,
) -> tuple[int | None, int]:
    """Run exact Classic call/rob auction with `cand_reg` at `cand_seat` and `opp_reg` at other seats."""
    pos_names = ("first", "second", "third")
    hist: list[dict[str, Any]] = []
    caller: int | None = None
    last_bidder: int | None = None
    rob_count = 0
    passed_before_call: set[int] = set()

    def _ask(seat: int, step_id: int) -> str:
        reg = cand_reg if seat == cand_seat else opp_reg
        b = budget_sec if seat == cand_seat else 0.0
        res = search_bid(
            hands17[seat],
            pos_names[seat],
            list(hist),
            "classic",
            reg,
            budget_sec=b,
            workers=1,
            seed=seed_base + step_id,
        )
        return str(res["best_action"])

    step = 0
    for seat in (0, 1, 2):
        act = _ask(seat, step)
        step += 1
        hist.append({"pos": pos_names[seat], "action": act})
        if act == "call":
            caller = seat
            last_bidder = seat
            break
        passed_before_call.add(seat)

    if caller is None:
        return None, 0

    for seat in (0, 1, 2):
        if seat == caller or seat in passed_before_call:
            continue
        act = _ask(seat, step)
        step += 1
        hist.append({"pos": pos_names[seat], "action": act})
        if act == "rob":
            rob_count += 1
            last_bidder = seat

    if rob_count > 0:
        act = _ask(caller, step)
        step += 1
        hist.append({"pos": pos_names[caller], "action": act})
        if act == "rob":
            rob_count += 1
            last_bidder = caller

    return last_bidder, (2 ** rob_count)


def _eval_deal_task(args: tuple[Any, ...]) -> dict[str, Any]:
    di, deal, cache_for_deal, budget_sec, run_bid, run_double = args
    assert _REG_ON is not None and _REG_OFF is not None
    hands17, bot = _extract_hands17(deal)

    out: dict[str, Any] = {"di": di}

    if run_bid:
        bid_on_scores, bid_off_scores = [], []
        bid_on_ll, bid_off_ll = [], []
        bid_on_rd, bid_off_rd = [], []
        for cand_seat in (0, 1, 2):
            for tag, reg, sc_list, ll_list, rd_list in [
                ("on", _REG_ON, bid_on_scores, bid_on_ll, bid_on_rd),
                ("off", _REG_OFF, bid_off_scores, bid_off_ll, bid_off_rd),
            ]:
                l_seat, b_score = _run_classic_auction(
                    hands17, cand_seat, reg, _REG_OFF, budget_sec, seed_base=di * 100 + cand_seat * 10
                )
                if l_seat is None or b_score == 0:
                    sc_list.append(0.0)
                    ll_list.append(0.0)
                    rd_list.append(1.0)
                else:
                    winner, bombs, lm, pm = cache_for_deal[l_seat]
                    scores = classic_terminal_score(winner, bombs, lm, pm, base_score=b_score)
                    role = (
                        "landlord"
                        if cand_seat == l_seat
                        else ("landlord_down" if cand_seat == (l_seat + 1) % 3 else "landlord_up")
                    )
                    sc_list.append(float(scores[role]))
                    ll_list.append(1.0 if cand_seat == l_seat else 0.0)
                    rd_list.append(0.0)
        out["bid_on"] = bid_on_scores
        out["bid_off"] = bid_off_scores
        out["bid_on_ll"] = bid_on_ll
        out["bid_off_ll"] = bid_off_ll
        out["bid_on_rd"] = bid_on_rd
        out["bid_off_rd"] = bid_off_rd

    if run_double:
        winner, bombs, lm, pm = cache_for_deal[0]
        base_sc = classic_terminal_score(winner, bombs, lm, pm, base_score=1)
        ll_u = float(base_sc["landlord"]) / 2.0
        role_hands = [
            ("landlord", sorted(deal["landlord"]), 1.0),
            ("landlord_down", sorted(deal["landlord_down"]), -1.0),
            ("landlord_up", sorted(deal["landlord_up"]), -1.0),
        ]
        dbl_on, dbl_off, dbl_1x = [], [], []
        m_on, m_off = [], []
        for r_idx, (pos, hand, sign) in enumerate(role_hands):
            st = GameState(
                position=pos,
                hand=hand,
                three_landlord_cards=bot,
                cards_left={"landlord": 20, "landlord_down": 17, "landlord_up": 17},
                base_score=1,
            )
            res_on = search_double(st, _REG_ON, budget_sec=budget_sec, workers=1, seed=di * 10 + r_idx)
            res_off = search_double(st, _REG_OFF, budget_sec=budget_sec, workers=1, seed=di * 10 + r_idx)
            true_u = sign * ll_u
            dbl_on.append(float(res_on["multiplier"]) * true_u)
            dbl_off.append(float(res_off["multiplier"]) * true_u)
            dbl_1x.append(true_u)
            m_on.append(int(res_on["multiplier"]))
            m_off.append(int(res_off["multiplier"]))
        out["dbl_on"] = dbl_on
        out["dbl_off"] = dbl_off
        out["dbl_1x"] = dbl_1x
        out["m_on"] = m_on
        out["m_off"] = m_off

    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deals", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--budget", type=float, default=0.0)
    p.add_argument("--procs", type=int, default=36)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    deals = json.loads(Path(args.deals).read_text(encoding="utf-8"))
    identity = cache_identity(deals_to_bid_deals(deals))
    outcomes = read_outcomes(Path(args.cache), identity, len(deals))
    deals = deals[:args.limit]
    cache_by_deal = [{seat: outcomes[i, seat] for seat in range(3)} for i in range(len(deals))]

    t0 = time.perf_counter()
    tasks = [(di, deals[di], cache_by_deal[di], args.budget, True, True) for di in range(len(deals))]
    with ProcessPoolExecutor(max_workers=args.procs, initializer=_init_worker) as ex:
        results = list(ex.map(_eval_deal_task, tasks, chunksize=max(1, len(tasks) // (args.procs * 2))))
    elapsed = time.perf_counter() - t0

    bid_on = np.concatenate([r["bid_on"] for r in results])
    bid_off = np.concatenate([r["bid_off"] for r in results])
    bid_diff = bid_on - bid_off
    bid_se = float(np.std(bid_diff, ddof=1) / np.sqrt(len(bid_diff)))
    bid_t = float(np.mean(bid_diff) / bid_se) if bid_se > 1e-12 else 0.0

    dbl_on = np.array([r["dbl_on"] for r in results])  # (N, 3)
    dbl_off = np.array([r["dbl_off"] for r in results])
    dbl_1x = np.array([r["dbl_1x"] for r in results])
    m_on = np.array([r["m_on"] for r in results]).flatten()
    m_off = np.array([r["m_off"] for r in results]).flatten()

    dbl_diff = (dbl_on - dbl_off).flatten()
    dbl_se = float(np.std(dbl_diff, ddof=1) / np.sqrt(len(dbl_diff)))
    dbl_t = float(np.mean(dbl_diff) / dbl_se) if dbl_se > 1e-12 else 0.0

    dbl_1x_diff = (dbl_on - dbl_1x).flatten()
    dbl_1x_se = float(np.std(dbl_1x_diff, ddof=1) / np.sqrt(len(dbl_1x_diff)))
    dbl_1x_t = float(np.mean(dbl_1x_diff) / dbl_1x_se) if dbl_1x_se > 1e-12 else 0.0

    summary = {
        "deals": len(deals),
        "budget_sec": args.budget,
        "elapsed_sec": round(elapsed, 2),
        "bidding": {
            "on_mean_adp": round(float(np.mean(bid_on)), 4),
            "off_mean_adp": round(float(np.mean(bid_off)), 4),
            "delta": round(float(np.mean(bid_diff)), 4),
            "se": round(bid_se, 4),
            "t": round(bid_t, 3),
            "on_ll_rate": round(float(np.mean([r["bid_on_ll"] for r in results])), 4),
            "off_ll_rate": round(float(np.mean([r["bid_off_ll"] for r in results])), 4),
            "on_redeal_rate": round(float(np.mean([r["bid_on_rd"] for r in results])), 4),
            "off_redeal_rate": round(float(np.mean([r["bid_off_rd"] for r in results])), 4),
        },
        "doubling": {
            "on_unit_adp": round(float(np.mean(dbl_on)), 4),
            "off_unit_adp": round(float(np.mean(dbl_off)), 4),
            "always_1x_unit_adp": round(float(np.mean(dbl_1x)), 4),
            "delta_vs_off": round(float(np.mean(dbl_diff)), 4),
            "se_vs_off": round(dbl_se, 4),
            "t_vs_off": round(dbl_t, 3),
            "delta_vs_1x": round(float(np.mean(dbl_1x_diff)), 4),
            "se_vs_1x": round(dbl_1x_se, 4),
            "t_vs_1x": round(dbl_1x_t, 3),
            "on_by_role_table_adp": {
                "landlord": round(float(np.mean(dbl_on[:, 0]) * 2.0), 4),
                "landlord_down": round(float(np.mean(dbl_on[:, 1])), 4),
                "landlord_up": round(float(np.mean(dbl_on[:, 2])), 4),
            },
            "off_by_role_table_adp": {
                "landlord": round(float(np.mean(dbl_off[:, 0]) * 2.0), 4),
                "landlord_down": round(float(np.mean(dbl_off[:, 1])), 4),
                "landlord_up": round(float(np.mean(dbl_off[:, 2])), 4),
            },
            "on_rates": {
                "1x": round(float(np.mean(m_on == 1)), 4),
                "2x": round(float(np.mean(m_on == 2)), 4),
                "4x": round(float(np.mean(m_on == 4)), 4),
            },
            "off_rates": {
                "1x": round(float(np.mean(m_off == 1)), 4),
                "2x": round(float(np.mean(m_off == 2)), 4),
                "4x": round(float(np.mean(m_off == 4)), 4),
            },
        },
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
