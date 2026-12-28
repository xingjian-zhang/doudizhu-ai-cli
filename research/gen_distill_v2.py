#!/usr/bin/env python3
"""Fast ResNet-focused self-play distillation & Classic-bidding data generator (v2).

Improvements over gen_selfplay_data.py:
  - 75% pure DouZero_ResNet + 25% Temp-ResNet (zero wasted ADP games).
  - Saves `bottom` (remaining unplayed three_landlord_cards) in `distill_shard_*.npz`
    so Farmer Rollout Students see the exact same revealed landlord bottom cards as ResNet!
  - Upsamples mid/late-game decision states (where PIMC rollouts spend plies 3..end)
    for sharper late-game policy accuracy.
  - Also saves `bid_shard_*.npz` (100% ResNet-family Classic-Mode terminal games).
"""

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

from doudizhu_ai.cards import FULL_DECK
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.rollout import (
    SEATS,
    _Games,
    _is_bomb,
    _legal_moves,
    _score,
    to_counts,
)

_REG: ModelRegistry | None = None


def _shard_seed(shard_id: int) -> int:
    return 20260900 + shard_id * 104729


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _REG
    _REG = ModelRegistry()
    _REG.load_resnet()


def _random_batch_deals(batch_size: int, rng: np.random.Generator):
    deck = np.array(FULL_DECK, dtype=np.int32)
    worlds = []
    bottoms = []
    init_counts = np.zeros((batch_size, 4, 15), dtype=np.uint8)
    for b in range(batch_size):
        perm = rng.permutation(deck)
        bot = sorted(perm[:3].tolist())
        l17 = sorted(perm[3:20].tolist())
        d17 = sorted(perm[20:37].tolist())
        u17 = sorted(perm[37:54].tolist())
        worlds.append({
            "landlord": sorted(l17 + bot),
            "landlord_down": d17,
            "landlord_up": u17,
        })
        bottoms.append(bot)
        init_counts[b, 0] = to_counts(l17)
        init_counts[b, 1] = to_counts(d17)
        init_counts[b, 2] = to_counts(u17)
        init_counts[b, 3] = to_counts(bot)
    return worlds, bottoms, init_counts


@torch.inference_mode()
def _run_shard(args: tuple[int, int, int, str, float]) -> dict[str, int]:
    shard_id, num_games, batch_size, out_dir_str, distill_prob = args
    assert _REG is not None
    rng = np.random.default_rng(_shard_seed(shard_id))
    out_dir = Path(out_dir_str)

    bid_init: list[np.ndarray] = []
    bid_winner: list[np.ndarray] = []
    bid_bombs: list[np.ndarray] = []
    bid_spring: list[np.ndarray] = []
    bid_policy_id: list[np.ndarray] = []

    d_seat: list[int] = []
    d_hand: list[np.ndarray] = []
    d_played: list[np.ndarray] = []
    d_bottom: list[np.ndarray] = []
    d_last: list[np.ndarray] = []
    d_last_by: list[np.ndarray] = []
    d_seq15: list[np.ndarray] = []
    d_left: list[np.ndarray] = []
    d_bombs: list[int] = []
    d_actions: list[np.ndarray] = []
    d_scores: list[np.ndarray] = []
    d_counts: list[int] = []

    games_done = 0
    batch_idx = 0

    while games_done < num_games:
        cur_b = min(batch_size, num_games - games_done)
        # 75% pure ResNet (id 0), 25% Temp-ResNet (id 2)
        if batch_idx % 4 == 3:
            policy_mode = "temp_resnet"
            policy_id = 2
        else:
            policy_mode = "resnet"
            policy_id = 0

        worlds, bottoms, init_counts = _random_batch_deals(cur_b, rng)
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

        winners = np.zeros(cur_b, dtype=np.int8)
        bombs_out = np.zeros(cur_b, dtype=np.int8)
        spring_out = np.zeros(cur_b, dtype=np.int8)

        seat = 0
        for ply in range(200):
            n = len(g.ids)
            if n == 0:
                break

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
                values = _score(
                    g, seat, q, cand, np.repeat(np.arange(len(q)), sizes), _REG, "resnet"
                )
                # Slightly higher sampling prob in mid/late game (ply >= 8) where rollouts spend plies 3+
                eff_prob = min(1.0, distill_prob * (1.35 if ply >= 8 else 0.85))
                start = 0
                for game_row, size in zip(q, sizes):
                    v_slice = values[start : start + size]
                    a_slice = cand[start : start + size]

                    if eff_prob > 0.0 and size >= 2 and rng.random() < eff_prob:
                        d_seat.append(seat)
                        d_hand.append(g.hands[game_row, seat].astype(np.uint8))
                        d_played.append(g.played[game_row].astype(np.uint8))
                        rem_bot = np.maximum(0, g.bottom[game_row] - g.played[game_row, 0]).astype(np.uint8)
                        d_bottom.append(rem_bot)
                        d_last.append(g.last[game_row].astype(np.uint8))
                        d_last_by.append(g.last_by_seat[game_row].astype(np.uint8))
                        s15 = np.zeros((15, 15), dtype=np.uint8)
                        ns15 = min(15, g.seq_len)
                        if ns15 > 0:
                            s15[15 - ns15 :] = g.seq[game_row, g.seq_len - ns15 : g.seq_len].astype(np.uint8)
                        d_seq15.append(s15)
                        d_left.append(g.hands[game_row].sum(axis=1).astype(np.uint8))
                        d_bombs.append(min(int(g.bombs[game_row]), 14))
                        d_actions.append(a_slice.astype(np.uint8))
                        d_scores.append(v_slice.astype(np.float32))
                        d_counts.append(int(size))

                    if policy_mode == "temp_resnet" and size > 1:
                        logits = (v_slice - v_slice.max()) / 0.04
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
                for i_w in np.nonzero(won)[0]:
                    gid = int(g.ids[i_w])
                    ll_won = (seat == 0)
                    winners[gid] = 1 if ll_won else 0
                    bombs_out[gid] = min(int(g.bombs[i_w]), 15)
                    is_sp = (ll_won and int(g.peasant_moves[i_w]) == 0) or (
                        (not ll_won) and int(g.landlord_moves[i_w]) <= 1
                    )
                    spring_out[gid] = 1 if is_sp else 0
                g.keep(~won)
                if len(g.ids) == 0:
                    break

            seat = (seat + 1) % 3
            g.start_turn(seat)

        bid_init.append(init_counts)
        bid_winner.append(winners)
        bid_bombs.append(bombs_out)
        bid_spring.append(spring_out)
        bid_policy_id.append(np.full(cur_b, policy_id, dtype=np.uint8))

        games_done += cur_b
        batch_idx += 1

    bid_path = out_dir / f"bid_shard_{shard_id:03d}.npz"
    np.savez_compressed(
        bid_path,
        init_counts=np.concatenate(bid_init),
        landlord_won=np.concatenate(bid_winner),
        bombs=np.concatenate(bid_bombs),
        spring=np.concatenate(bid_spring),
        policy_id=np.concatenate(bid_policy_id),
    )

    distill_path = out_dir / f"distill_shard_{shard_id:03d}.npz"
    n_distill = len(d_seat)
    if n_distill > 0:
        offsets_d = np.zeros(n_distill + 1, dtype=np.int32)
        offsets_d[1:] = np.cumsum(d_counts, dtype=np.int32)
        np.savez_compressed(
            distill_path,
            seat=np.array(d_seat, dtype=np.uint8),
            hand=np.stack(d_hand),
            played=np.stack(d_played),
            bottom=np.stack(d_bottom),
            last=np.stack(d_last),
            last_by=np.stack(d_last_by),
            seq15=np.stack(d_seq15),
            cards_left=np.stack(d_left),
            bombs=np.array(d_bombs, dtype=np.uint8),
            actions=np.concatenate(d_actions),
            scores=np.concatenate(d_scores),
            offsets=offsets_d,
        )

    return {"shard": shard_id, "games": games_done, "distill_states": n_distill}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--games", type=int, default=72000)
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--distill-prob", type=float, default=0.50)
    parser.add_argument("--shards", type=int, help="Logical shards, independent of --procs (default: one per worker)")
    parser.add_argument("--shard-offset", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    plan = plan_shards(args, args.games, ('distill', 'bid'))
    targets = dict(plan)
    tasks = [
        (index, size, args.batch_size, str(out_dir), args.distill_prob)
        for index, size in plan
    ]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.procs, len(tasks)), initializer=_init_worker) as pool:
        tot_g = tot_d = 0
        for done_i, res in enumerate(pool.imap_unordered(_run_shard, tasks), 1):
            index = res["shard"]
            record_shard(args, __file__, res, targets[index], _shard_seed(index))
            tot_g += res["games"]
            tot_d += res["distill_states"]
            el = time.perf_counter() - t0
            if done_i % 6 == 0 or done_i == len(tasks):
                print(
                    f"[{done_i}/{len(tasks)}] shard {res['shard']}: "
                    f"games={tot_g:,}, distill={tot_d:,} ({el:.1f}s)",
                    flush=True,
                )
    print(f"DONE in {time.perf_counter()-t0:.1f}s: games={tot_g:,}, distill={tot_d:,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
