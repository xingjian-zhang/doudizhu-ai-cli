#!/usr/bin/env python3
"""Fast lockstep-batched mixed-pool self-play data generator for doudizhu-ai neural training.

Generates three datasets in parallel across CPU workers from mixed-pool self-play
(50% ResNet, 25% ADP, 25% temperature-sampled ResNet):
  1. Belief Network samples (public state + last 32 actions -> ground-truth opp0/opp1 hands)
  2. Rollout Student distillation samples (state + legal actions -> DouZero_ResNet teacher scores)
  3. Classic-Mode Bidding/Doubling samples (initial 17/20-card hands + bottom -> Classic terminal score)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import multiprocessing as mp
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
    return 20260500 + shard_id * 7919


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _REG
    _REG = ModelRegistry()
    _REG.load_resnet()
    _REG.load_adp()


def _random_batch_deals(batch_size: int, rng: np.random.Generator) -> tuple[list[dict[str, list[int]]], list[list[int]], np.ndarray]:
    deck = np.array(FULL_DECK, dtype=np.int32)
    worlds: list[dict[str, list[int]]] = []
    bottoms: list[list[int]] = []
    # Store initial 17-card hands + 3 bottom cards as (B, 4, 15) uint8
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
def _run_shard(args: tuple[int, int, int, str, float, float]) -> dict[str, int]:
    shard_id, num_games, batch_size, out_dir_str, belief_sample_prob, distill_sample_prob = args
    assert _REG is not None
    rng = np.random.default_rng(_shard_seed(shard_id))
    out_dir = Path(out_dir_str)

    # Belief accumulators
    b_seat: list[np.ndarray] = []
    b_my_hand: list[np.ndarray] = []
    b_played: list[np.ndarray] = []
    b_bottom: list[np.ndarray] = []
    b_seq: list[np.ndarray] = []
    b_cards_left: list[np.ndarray] = []
    b_opp0: list[np.ndarray] = []
    b_opp1: list[np.ndarray] = []

    # Bidding/Classic terminal accumulators
    bid_init: list[np.ndarray] = []
    bid_winner: list[np.ndarray] = []
    bid_bombs: list[np.ndarray] = []
    bid_spring: list[np.ndarray] = []
    bid_policy_id: list[np.ndarray] = []

    # Distillation accumulators (state ADP-style features + legal actions + ResNet Q scores)
    # Kept compact: store raw game state counts (hands[seat], played[3], bottom, last, last_by_seat[3],
    # seq15, bombs, seat) + flat actions (M, 15) + offsets + scores (M,)
    d_seat: list[int] = []
    d_hand: list[np.ndarray] = []
    d_played: list[np.ndarray] = []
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
        # Policy mix: 50% ResNet (id 0), 25% ADP (id 1), 25% Temp-ResNet (id 2)
        mod4 = batch_idx % 4
        if mod4 in (0, 1):
            policy_mode = "resnet"
            policy_id = 0
        elif mod4 == 2:
            policy_mode = "adp"
            policy_id = 1
        else:
            policy_mode = "temp_resnet"
            policy_id = 2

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

            # 1. Sample Belief states (skip ply==0 where no history exists yet, still allow some ply>=1)
            if ply >= 1 and belief_sample_prob > 0.0:
                sel = np.nonzero(rng.random(n) < belief_sample_prob)[0]
                if len(sel) > 0:
                    opp0_seat = (seat + 1) % 3
                    opp1_seat = (seat + 2) % 3
                    # Only keep states where both unseen opponents still have cards (non-trivial split)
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
                            # newest first at index 0..n_seq-1
                            seq32[:, :n_seq] = g.seq[sel, g.seq_len - n_seq : g.seq_len][:, ::-1].astype(np.uint8)
                        b_seq.append(seq32)
                        b_cards_left.append(g.hands[sel].sum(axis=2).astype(np.uint8))
                        b_opp0.append(g.hands[sel, opp0_seat].astype(np.uint8))
                        b_opp1.append(g.hands[sel, opp1_seat].astype(np.uint8))

            # 2. Choose moves (and capture ResNet teacher labels for Rollout Student distillation)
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
                use_resnet = policy_mode in ("resnet", "temp_resnet")
                values = _score(
                    g, seat, q, cand, np.repeat(np.arange(len(q)), sizes), _REG, use_resnet
                )
                start = 0
                for idx_in_q, (game_row, size) in enumerate(zip(q, sizes)):
                    v_slice = values[start : start + size]
                    a_slice = cand[start : start + size]

                    # Record distillation sample when ResNet scored this multi-action state
                    if use_resnet and distill_sample_prob > 0.0 and size >= 2 and rng.random() < distill_sample_prob:
                        d_seat.append(seat)
                        d_hand.append(g.hands[game_row, seat].astype(np.uint8))
                        d_played.append(g.played[game_row].astype(np.uint8))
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
                        # Softmax temperature sampling (T=0.04 on ResNet ~[-0.25, +0.25] scale)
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

    # Save Belief shard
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

    # Save Bidding shard
    bid_path = out_dir / f"bid_shard_{shard_id:03d}.npz"
    np.savez_compressed(
        bid_path,
        init_counts=np.concatenate(bid_init),
        landlord_won=np.concatenate(bid_winner),
        bombs=np.concatenate(bid_bombs),
        spring=np.concatenate(bid_spring),
        policy_id=np.concatenate(bid_policy_id),
    )

    # Save Distillation shard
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
            last=np.stack(d_last),
            last_by=np.stack(d_last_by),
            seq15=np.stack(d_seq15),
            cards_left=np.stack(d_left),
            bombs=np.array(d_bombs, dtype=np.uint8),
            actions=np.concatenate(d_actions),
            scores=np.concatenate(d_scores),
            offsets=offsets_d,
        )

    return {
        "shard": shard_id,
        "games": games_done,
        "belief_samples": n_belief,
        "distill_states": n_distill,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mixed-pool batched self-play data generator")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--games", type=int, default=72000, help="Total games across all workers")
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--belief-prob", type=float, default=0.30)
    parser.add_argument("--distill-prob", type=float, default=0.25)
    parser.add_argument("--shards", type=int, help="Logical shards, independent of --procs (default: one per worker)")
    parser.add_argument("--shard-offset", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    plan = plan_shards(args, args.games, ('distill', 'bid', 'belief'))
    targets = dict(plan)
    tasks = [
        (index, size, args.batch_size, str(out_dir), args.belief_prob, args.distill_prob)
        for index, size in plan
    ]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.procs, len(tasks)), initializer=_init_worker) as pool:
        total_g = total_b = total_d = 0
        for done_i, res in enumerate(pool.imap_unordered(_run_shard, tasks), 1):
            index = res["shard"]
            record_shard(args, __file__, res, targets[index], _shard_seed(index))
            total_g += res["games"]
            total_b += res["belief_samples"]
            total_d += res["distill_states"]
            el = time.perf_counter() - t0
            print(
                f"[{done_i}/{len(tasks)}] shard {res['shard']}: "
                f"cum games={total_g:,}, belief={total_b:,}, distill={total_d:,} ({el:.1f}s)",
                flush=True,
            )

    print(
        f"DONE in {time.perf_counter() - t0:.1f}s: "
        f"games={total_g:,}, belief_samples={total_b:,}, distill_states={total_d:,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
