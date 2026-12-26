#!/usr/bin/env python3
"""Play one full game (deal, classic bidding, doubling, card play) with search on every seat.

Each seat only sees its own hand. Writes a JSON replay to --out.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from doudizhu_ai.cards import FULL_DECK, classify_move, is_bomb_or_rocket, legal_actions
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_bid, search_double, search_play, shutdown_worker_pool
from doudizhu_ai.state import NEXT_POS, POSITIONS, GameState, classic_terminal_score

SEATS = ("first", "second", "third")


def bid_round(hands, reg, budget, rng):
    """Classic call/rob. Returns (landlord_seat or None, base_score, log)."""
    hist, log = [], []

    def ask(seat):
        r = search_bid(hands[seat], SEATS[seat], list(hist), "classic", reg,
                       budget_sec=budget, seed=rng.randrange(2**31))
        act = r["best_action"]
        hist.append({"position": SEATS[seat], "action": act})
        log.append({"seat": seat, "action": act, "sl": r["sl_score"],
                    "cands": r["candidates"], "worlds": r["stats"]["worlds_evaluated"]})
        return act

    caller = next((s for s in range(3) if ask(s) == "call"), None)
    if caller is None:
        return None, 0, log
    landlord, robs = caller, 0
    for s in range(caller + 1, 3):  # seats before the caller already passed
        if ask(s) == "rob":
            landlord, robs = s, robs + 1
    if robs and ask(caller) == "rob":
        landlord, robs = caller, robs + 1
    return landlord, 2**robs, log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--budget", type=float, default=1.0, help="Seconds per decision")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    reg = ModelRegistry()
    t0 = time.perf_counter()

    # A budget of 2.5s or more is needed to start the process pool; later calls reuse it.
    warm = list(FULL_DECK)
    random.Random(0).shuffle(warm)
    search_bid(sorted(warm[:17]), "first", [], "classic", reg, budget_sec=4.0, workers=a.workers, seed=0)

    redeals = 0
    while True:
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        seat_hands = [sorted(deck[i * 17:(i + 1) * 17]) for i in range(3)]
        bottom = sorted(deck[51:])
        landlord, base, bids = bid_round(seat_hands, reg, a.budget, rng)
        if landlord is not None:
            break
        redeals += 1

    seat_of = {p: (landlord + i) % 3 for i, p in enumerate(POSITIONS)}
    hands = {p: list(seat_hands[seat_of[p]]) for p in POSITIONS}
    hands["landlord"] = sorted(hands["landlord"] + bottom)
    start = {p: list(h) for p, h in hands.items()}
    mult = {p: 1 for p in POSITIONS}
    played = {p: [] for p in POSITIONS}
    seq, bombs, moves = [], 0, {"landlord": 0, "peasants": 0}
    last, last_pos = [], None

    def view(pos):
        return GameState(
            position=pos, hand=list(hands[pos]), three_landlord_cards=list(bottom),
            played_cards={p: list(c) for p, c in played.items()}, action_seq=list(seq),
            cards_left={p: len(hands[p]) for p in POSITIONS}, last_move=list(last),
            last_move_pos=last_pos, bomb_count=bombs, base_score=base, multipliers=dict(mult),
            landlord_moves_count=moves["landlord"], peasant_moves_count=moves["peasants"])

    doubles = []
    for p in POSITIONS:
        r = search_double(view(p), reg, budget_sec=a.budget, workers=a.workers, seed=rng.randrange(2**31))
        doubles.append({"pos": p, "action": r["best_action"], "mult": r["multiplier"],
                        "wp": r["stats"]["win_rate"], "ev": r["stats"]["base_ev"]})
    for d in doubles:
        mult[d["pos"]] = d["mult"]

    plies, pos = [], "landlord"
    while True:
        r = search_play(view(pos), reg, budget_sec=a.budget, workers=a.workers, seed=rng.randrange(2**31))
        cards = r["best_action"]["cards"]
        assert cards in legal_actions(hands[pos], last)
        plies.append({"pos": pos, "cards": cards, "type": classify_move(cards)[0],
                      "lead": not last, "strategy": r["strategy_used"],
                      "cands": [{k: c[k] for k in ("cards", "base_score", "search_adp", "search_wp")}
                                for c in r["candidates"][:4]],
                      "stats": {k: r["stats"][k] for k in
                                ("elapsed_ms", "simulations_run", "worlds_evaluated", "nodes_searched")}})
        seq.append((pos, cards))
        if cards:
            for c in cards:
                hands[pos].remove(c)
            played[pos] += cards
            bombs += is_bomb_or_rocket(cards)
            moves["landlord" if pos == "landlord" else "peasants"] += 1
            last, last_pos = cards, pos
            if not hands[pos]:
                break
        pos = NEXT_POS[pos]
        if last_pos == pos:
            last, last_pos = [], None

    winner = "landlord" if pos == "landlord" else "peasants"
    scores = classic_terminal_score(winner, bombs, moves["landlord"], moves["peasants"], base, mult)
    out = {"seed": a.seed, "budget": a.budget, "workers": a.workers, "redeals": redeals,
           "seat_of": seat_of, "bottom": bottom, "seat_hands": seat_hands, "start": start,
           "bids": bids, "base": base, "doubles": doubles, "plies": plies, "winner": winner,
           "last_player": pos, "bombs": bombs, "moves": moves, "scores": scores,
           "elapsed_sec": round(time.perf_counter() - t0, 1)}
    a.out.write_text(json.dumps(out, ensure_ascii=False))
    shutdown_worker_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
