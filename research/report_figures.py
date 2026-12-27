#!/usr/bin/env python3
"""Check the example deal and compute the belief curve shown in technical-report/template.tex.

  .venv/bin/python research/report_figures.py example   # two deals behind one visible position
  .venv/bin/python research/report_figures.py bits      # bits needed for the true hidden hand

`bits` plays each deal of a suite once with the base policy choosing every move (no search). At every
turn it measures -log2 p(true hidden hand) for the player to move, under random dealing and under the
belief network. Later turns average over fewer deals because games end.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from doudizhu_ai.belief_net import _counts_from_cards, extract_canonical_state_np  # noqa: E402
from doudizhu_ai.belief_transformer_v2 import (  # noqa: E402
    BeliefNetTransformerV2,
    build_features_v3_single_np,
)
from doudizhu_ai.cards import legal_actions  # noqa: E402
from doudizhu_ai.endgame import solve_perfect_endgame  # noqa: E402
from doudizhu_ai.models import ModelRegistry  # noqa: E402
from doudizhu_ai.state import GameState  # noqa: E402

SEATS = ("landlord", "landlord_down", "landlord_up")


def run_example() -> None:
    """A farmer (landlord_down) holds 3 3 and the black joker (20) and leads."""
    names = {(3,): "lead 3", (3, 3): "lead 3 3", (20,): "lead black joker"}
    for title, landlord, partner in (
        ("deal A: landlord K K, partner 9 + red joker", [13, 13], [9, 30]),
        ("deal B: landlord 9 + red joker, partner K K", [9, 30], [13, 13]),
    ):
        res = solve_perfect_endgame(
            {"landlord": landlord, "landlord_down": [3, 3, 20], "landlord_up": partner},
            "landlord_down", [], None, landlord_moves=5, peasant_moves=5,
            candidate_actions=[list(k) for k in names],
        )
        assert res.solved
        print(title)
        for a in res.action_scores:
            print(f"  {names[tuple(a.action)]:18s} {'farmers win' if a.landlord_score < 0 else 'landlord wins'}")


def load_net(path: Path) -> BeliefNetTransformerV2:
    data = np.load(path)
    meta = {k: int(data[f"meta_{k}"][0]) for k in ("t_ch", "r_ch", "n_t_layers", "n_r_layers", "hidden", "n_blocks", "d_ar")}
    assert int(data["meta_arch"][0]) == 8 and float(data["meta_temperature"][0]) == 1.0
    net = BeliefNetTransformerV2(**meta)
    missing, unexpected = net.load_state_dict(
        {k: torch.from_numpy(data[k].astype(np.float32)) for k in data.files if not k.startswith("meta_")}, strict=False
    )
    assert not unexpected and all(k.startswith("aux_") for k in missing), (missing, unexpected)
    return net.eval()


def play_deal(deal: dict, registry: ModelRegistry) -> list[tuple[int, dict, np.ndarray]]:
    """Return (plays so far, canonical state, next player's true free rank counts) for every turn."""
    hands = {p: list(deal[p]) for p in SEATS}
    played: dict[str, list[int]] = {p: [] for p in SEATS}
    seq: list[tuple[str, list[int]]] = []
    last, last_pos, bombs, moves = [], None, 0, {"landlord": 0, "farmers": 0}
    out = []
    turn = 0
    while True:
        pos = SEATS[turn % 3]
        state = GameState(
            position=pos, hand=list(hands[pos]), three_landlord_cards=list(deal["three_landlord_cards"]),
            played_cards={p: list(played[p]) for p in SEATS}, action_seq=list(seq),
            cards_left={p: len(hands[p]) for p in SEATS}, last_move=list(last), last_move_pos=last_pos,
            bomb_count=bombs, landlord_moves_count=moves["landlord"], peasant_moves_count=moves["farmers"],
        )
        canon = extract_canonical_state_np(state)
        nxt = SEATS[(turn + 1) % 3]
        k = _counts_from_cards(hands[nxt])
        if nxt == "landlord":
            k = k - canon["bottom"]  # the landlord's unplayed public cards are known
        out.append((turn, canon, k))
        actions = legal_actions(state.hand, state.last_move)
        move = list(actions[0]) if len(actions) == 1 else list(max(registry.score_actions_resnet(state, actions), key=lambda a: a[1])[0])
        seq.append((pos, sorted(move)))
        if move:
            for c in move:
                hands[pos].remove(c)
            played[pos] += move
            last, last_pos = sorted(move), pos
            moves["landlord" if pos == "landlord" else "farmers"] += 1
            if (len(move) == 4 and len(set(move)) == 1) or sorted(move) == [20, 30]:
                bombs += 1
            if not hands[pos]:
                return out
        elif len(seq) >= 2 and not seq[-2][1]:
            last, last_pos = [], None
        turn += 1


def random_bits(free: np.ndarray, k: np.ndarray) -> float:
    ways = math.prod(math.comb(int(n), int(c)) for n, c in zip(free, k))
    return math.log2(math.comb(int(free.sum()), int(k.sum()))) - math.log2(ways)


def run_bits(suite: Path, step: int, last_turn: int) -> None:
    net = load_net(ROOT / "weights/belief/belief_v1.npz")
    registry = ModelRegistry(resnet_sft_dir="off")  # the original base policy
    deals = json.loads(suite.read_text(encoding="utf-8"))
    rows: list[tuple[int, int, float, float]] = []  # deal, turn, random, network
    for d, deal in enumerate(deals):
        states = play_deal(deal, registry)
        feats, ks, rnd = [], [], []
        for _, c, k in states:
            f = build_features_v3_single_np(c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"])
            assert int(k.sum()) == int(f[4]) and (k >= 0).all() and (k <= f[3]).all()
            feats.append(f)
            ks.append(k)
            rnd.append(random_bits(f[3], k))
        with torch.no_grad():
            nll = net.forward_teacher_forced(
                *(torch.from_numpy(np.stack([f[i] for f in feats])).float() for i in range(3)),
                torch.from_numpy(np.stack([f[3] for f in feats])).long(),
                torch.from_numpy(np.stack(ks)).long(),
                torch.tensor([int(f[4]) for f in feats]),
            )[0].numpy() / math.log(2)
        rows += [(d, t, r, float(n)) for (t, _, _), r, n in zip(states, rnd, nll)]
    print(f"{suite.name}: {len(deals)} deals, {len(rows)} states, mean random {statistics.mean(r[2] for r in rows):.2f}, "
          f"network {statistics.mean(r[3] for r in rows):.2f}, gain {statistics.mean(r[2] - r[3] for r in rows):.2f} bits")
    print("turn deals random network gain gain_se")
    for t in range(0, last_turn + 1, step):
        at = [r for r in rows if r[1] == t]
        gain = [r[2] - r[3] for r in at]
        se = statistics.stdev(gain) / math.sqrt(len(gain))
        print(f"{t:4d} {len(at):5d} {statistics.mean(r[2] for r in at):6.2f} {statistics.mean(r[3] for r in at):7.2f} "
              f"{statistics.mean(gain):5.2f} {se:7.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("example", "bits"))
    ap.add_argument("--suite", type=Path, default=ROOT / "research/deals_dev100.json")
    ap.add_argument("--step", type=int, default=3, help="print every STEP-th turn; 3 keeps only the landlord's")
    ap.add_argument("--last-turn", type=int, default=24)
    args = ap.parse_args()
    if args.what == "example":
        run_example()
    else:
        run_bits(args.suite, args.step, args.last_turn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
