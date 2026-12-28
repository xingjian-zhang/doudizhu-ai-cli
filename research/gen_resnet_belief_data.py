#!/usr/bin/env python3
"""High-skill ResNet-family self-play belief data generator (85% ResNet + 15% Temp-ResNet, 0% weak ADP)."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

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

from research.shards import plan_shards, record_shard

from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.rollout import SEATS, _Games, _is_bomb, _legal_moves, _score
from research.gen_selfplay_data import _random_batch_deals

_REG: ModelRegistry | None = None


def _shard_seed(shard_id: int) -> int:
    return 20269900 + shard_id * 7919


def _init_worker(orig_resnet: bool = False) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _REG
    _REG = ModelRegistry(resnet_sft_dir="off") if orig_resnet else ModelRegistry()
    _REG.load_resnet()


@torch.inference_mode()
def _run_shard(args: tuple[int, int, int, str, float, float]) -> dict[str, int]:
    shard_id, num_games, batch_size, out_dir_str, belief_prob, temp_ratio = args
    assert _REG is not None
    rng = np.random.default_rng(_shard_seed(shard_id))
    out_dir = Path(out_dir_str)

    b_seat: list[np.ndarray] = []
    b_my_hand: list[np.ndarray] = []
    b_played: list[np.ndarray] = []
    b_bottom: list[np.ndarray] = []
    b_seq: list[np.ndarray] = []
    b_cards_left: list[np.ndarray] = []
    b_opp0: list[np.ndarray] = []
    b_opp1: list[np.ndarray] = []

    games_done = 0
    while games_done < num_games:
        cur_b = min(batch_size, num_games - games_done)
        is_temp = rng.random() < temp_ratio
        worlds, bottoms, _ = _random_batch_deals(cur_b, rng)
        g = _Games(
            worlds=worlds,
            three_landlord_cards=bottoms,
            played_cards={p: [] for p in SEATS},
            action_seq=[],
            last_move=[],
            last_move_pos=None,
            bomb_count=0,
            landlord_moves_count=0,
            peasant_moves_count=0,
            max_plies=200,
        )

        seat = 0
        try:
            for ply in range(200):
                n = len(g.ids)
                if n == 0:
                    break
                if ply >= 1 and belief_prob > 0.0:
                    sel = np.nonzero(rng.random(n) < belief_prob)[0]
                    if len(sel) > 0:
                        opp0_seat = (seat + 1) % 3
                        opp1_seat = (seat + 2) % 3
                        left = g.hands[sel].sum(axis=2)
                        valid = (left[:, opp0_seat] > 0) & (left[:, opp1_seat] > 0)
                        sel = sel[valid]
                        if len(sel) > 0:
                            k = len(sel)
                            b_seat.append(np.full(k, seat, dtype=np.uint8))
                            b_my_hand.append(g.hands[sel, seat].astype(np.uint8))
                            b_played.append(g.played[sel].astype(np.uint8))
                            b_bottom.append(np.maximum(0, g.bottom[sel] - g.played[sel, 0]).astype(np.uint8))
                            seq32 = np.zeros((k, 32, 15), dtype=np.uint8)
                            n_seq = min(32, g.seq_len)
                            if n_seq > 0:
                                seq32[:, :n_seq] = g.seq[sel, g.seq_len - n_seq : g.seq_len][:, ::-1].astype(np.uint8)
                            b_seq.append(seq32)
                            b_cards_left.append(g.hands[sel].sum(axis=2).astype(np.uint8))
                            b_opp0.append(g.hands[sel, opp0_seat].astype(np.uint8))
                            b_opp1.append(g.hands[sel, opp1_seat].astype(np.uint8))

                hands = g.hands[:, seat]
                moves, offsets = _legal_moves(hands, g.last)
                counts = np.diff(offsets)
                owner = np.repeat(np.arange(n), counts)
                chosen = np.zeros((n, 15), dtype=np.int16)
                done = counts == 0
                single = counts == 1
                chosen[single] = moves[offsets[:-1][single]]
                done |= single

                goes_out = np.nonzero(moves.sum(axis=1) == hands.sum(axis=1)[owner])[0]
                if len(goes_out):
                    bombs_go = _is_bomb(moves[goes_out])
                    for i_go, is_b in zip(goes_out, bombs_go):
                        if not done[owner[i_go]] or is_b:
                            chosen[owner[i_go]] = moves[i_go]
                            done[owner[i_go]] = True

                q = np.nonzero(~done)[0]
                if len(q):
                    cand = moves[~done[owner]]
                    sizes = counts[q]
                    values = _score(g, seat, q, cand, np.repeat(np.arange(len(q)), sizes), _REG, True)
                    start = 0
                    for game_row, size in zip(q, sizes):
                        v_slice = values[start : start + size]
                        a_slice = cand[start : start + size]
                        if is_temp and size > 1:
                            logits = (v_slice - v_slice.max()) / 0.025
                            probs = np.exp(np.clip(logits, -30.0, 0.0))
                            probs /= probs.sum()
                            pick = int(rng.choice(size, p=probs))
                        else:
                            pick = int(v_slice.argmax())
                        chosen[game_row] = a_slice[pick]
                        start += size

                g.play(seat, chosen)
                won = ~g.hands[:, seat].any(axis=1)
                if won.any():
                    g.keep(~won)
                    if len(g.ids) == 0:
                        break
                seat = (seat + 1) % 3
                g.start_turn(seat)
        except ValueError:
            continue
        games_done += cur_b

    belief_path = out_dir / f"belief_shard_{shard_id:03d}.npz"
    n_belief = sum(len(x) for x in b_seat)
    if n_belief > 0:
        np.savez_compressed(
            belief_path,
            seat=np.concatenate(b_seat),
            my_hand=np.concatenate(b_my_hand),
            played=np.concatenate(b_played),
            bottom=np.concatenate(b_bottom),
            seq32=np.concatenate(b_seq),
            cards_left=np.concatenate(b_cards_left),
            opp0=np.concatenate(b_opp0),
            opp1=np.concatenate(b_opp1),
        )
    return {"shard": shard_id, "games": games_done, "belief_samples": n_belief}


def main() -> int:
    parser = argparse.ArgumentParser(description="High-skill ResNet-family belief data generator")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--games", type=int, default=72000)
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--belief-prob", type=float, default=0.35)
    parser.add_argument("--temp-ratio", type=float, default=0.15)
    parser.add_argument("--shards", type=int, help="Logical shards, independent of --procs (default: one per worker)")
    parser.add_argument("--shard-offset", type=int, default=0)
    parser.add_argument("--orig-resnet", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    plan = plan_shards(args, args.games, ('belief',))
    targets = dict(plan)
    tasks = [
        (index, size, args.batch_size, str(out_dir), args.belief_prob, args.temp_ratio)
        for index, size in plan
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.procs, len(tasks)), initializer=_init_worker, initargs=(args.orig_resnet,)) as pool:
        tot_g = tot_b = 0
        for done_i, r in enumerate(pool.imap_unordered(_run_shard, tasks), 1):
            index = r["shard"]
            record_shard(args, __file__, r, targets[index], _shard_seed(index))
            tot_g += r["games"]
            tot_b += r["belief_samples"]
            if done_i % 6 == 0 or done_i == len(tasks):
                print(f"[{done_i}/{len(tasks)}] games={tot_g:,} belief={tot_b:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
