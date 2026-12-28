#!/usr/bin/env python3
"""Generate Exact Multi-World C++ Endgame Teacher dataset for DouZero_ResNet SFT (Phase 3).

Plays games with DouZero_ResNet until entering exact endgame (`total_cards <= 18`),
then solves all Top-K candidate actions across `W` belief-sampled worlds using the
C++17 Exact Endgame Solver (`solve_perfect_endgame`) to obtain exact expected
Classic-Mode Q-values (including bombs & spring) + win probabilities!

Stores exact `(z_base[39, 54], x[15], actions[K, 54], exact_adp[K], exact_wp[K], resnet_q[K])`
in compact `.npz` shards ready for anchor-regularized V100 ResNet fine-tuning!
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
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

from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.endgame import solve_perfect_endgame
from doudizhu_ai.models import ModelRegistry, encode_obs_resnet
from doudizhu_ai.search import _endgame_landlord_score_to_player_score, _select_top_k_candidates
from doudizhu_ai.state import POSITIONS
from doudizhu_ai.simulation import choose_resnet_action, game_from_deal, random_deal

_REG: ModelRegistry | None = None


def _shard_seed(shard_id: int) -> int:
    return 20269000 + shard_id * 31337


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _REG
    _REG = ModelRegistry()
    _REG.load_resnet()


@torch.inference_mode()
def _run_shard(args: tuple[int, int, int, int, str, str, int]) -> dict[str, int]:
    shard_id, target_states, worlds_per_state, top_k, out_dir_str, seat_filter, max_total_left = args
    assert _REG is not None
    rng = random.Random(_shard_seed(shard_id))
    out_dir = Path(out_dir_str)

    s_seat: list[int] = []
    s_zbase: list[np.ndarray] = []
    s_act54: list[np.ndarray] = []
    s_exact_q: list[np.ndarray] = []  # normalized to ResNet scale (/ 8.0 * pos_unit)
    s_exact_wp: list[np.ndarray] = []
    s_resnet_q: list[np.ndarray] = []
    s_counts: list[int] = []

    collected = 0
    games_played = 0
    overrides = 0

    while collected < target_states and games_played < target_states * 8:
        games_played += 1
        g = game_from_deal(random_deal(rng))
        sampled_this_game = 0

        while collected < target_states:
            total_left = sum(len(g.hands[p]) for p in POSITIONS)
            state = g.to_state()
            actions = legal_actions(state.hand, state.last_move)
            if len(actions) == 1:
                if g.step(actions[0]) is not None:
                    break
                continue

            hand_len = len(state.hand)
            has_instant_win = any(len(a) == hand_len for a in actions)

            seat_ok = (seat_filter == "all") or (state.position == seat_filter)
            if (
                seat_ok
                and total_left <= max_total_left
                and total_left >= 6
                and not has_instant_win
                and sampled_this_game < 4
                and rng.random() < (0.85 if seat_filter != "all" else 0.65)
            ):
                scored_raw = _REG.score_actions_resnet(state, actions)
                scored = sorted(
                    [(sorted(a), float(s)) for a, s in scored_raw],
                    key=lambda x: x[1],
                    reverse=True,
                )
                selected = _select_top_k_candidates(
                    scored, hand_len, top_k=top_k, gap_cutoff=0.14, special_margin=0.08, min_keep=2
                )
                if len(selected) >= 2:
                    cands = [a for a, _ in selected]
                    base_qs = np.array([s for _, s in selected], dtype=np.float32)
                    key_to_idx = {tuple(a): i for i, a in enumerate(cands)}
                    k = len(cands)

                    worlds, _ = sample_determinizations(state, worlds_per_state, rng=rng)
                    sum_sc = np.zeros(k, dtype=np.float64)
                    sum_wp = np.zeros(k, dtype=np.float64)
                    solved_w = 0

                    for w in worlds:
                        res = solve_perfect_endgame(
                            hands=w,
                            current_pos=state.position,
                            last_move=state.last_move,
                            last_move_pos=state.last_move_pos,
                            bomb_count=state.bomb_count,
                            landlord_moves=state.landlord_moves_count,
                            peasant_moves=state.peasant_moves_count,
                            base_score=1,
                            max_multiplier=0,
                            candidate_actions=cands,
                            max_nodes=800_000,
                            time_limit_ms=60,
                        )
                        if not res.solved or not res.action_scores:
                            continue
                        mapped = {}
                        for asc in res.action_scores:
                            if not asc.solved:
                                continue
                            idx = key_to_idx.get(tuple(sorted(asc.action)))
                            if idx is not None:
                                mapped[idx] = _endgame_landlord_score_to_player_score(
                                    float(asc.landlord_score), state
                                )
                        if len(mapped) == k:
                            solved_w += 1
                            for idx, sc in mapped.items():
                                sum_sc[idx] += sc
                                sum_wp[idx] += 1.0 if sc > 0.0 else 0.0

                    if solved_w >= max(8, int(0.75 * worlds_per_state)):
                        # Convert Classic player score to ResNet Q scale:
                        # Landlord unit=2 -> divide by 16.0; Farmer unit=1 -> divide by 8.0
                        denom = 16.0 if state.position == "landlord" else 8.0
                        exact_q = (sum_sc / (solved_w * denom)).astype(np.float32)
                        exact_wp = (sum_wp / solved_w).astype(np.float32)

                        z_batch, _ = encode_obs_resnet(state, cands)
                        # Store compact int8 (-1, 0, 1) to save 4x disk space!
                        s_seat.append(POSITIONS.index(state.position))
                        s_zbase.append(z_batch[0, 1:].astype(np.int8))  # (39, 54)
                        s_act54.append(z_batch[:, 0].astype(np.int8))   # (K, 54)
                        s_exact_q.append(exact_q)
                        s_exact_wp.append(exact_wp)
                        s_resnet_q.append(base_qs)
                        s_counts.append(k)

                        if int(exact_q.argmax()) != 0:
                            overrides += 1
                        collected += 1
                        sampled_this_game += 1
                        # Step using exact teacher's best move for richer trajectories!
                        if g.step(cands[int(exact_q.argmax())]) is not None:
                            break
                        continue

            chosen = choose_resnet_action(state, _REG)
            if g.step(chosen) is not None:
                break

    out_path = out_dir / f"eg_sft_shard_{shard_id:03d}.npz"
    offsets = np.zeros(len(s_counts) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(s_counts, dtype=np.int32)
    if s_seat:
        np.savez_compressed(
            out_path,
            seat=np.array(s_seat, dtype=np.uint8),
            z_base=np.stack(s_zbase),
            act54=np.concatenate(s_act54, axis=0),
            exact_q=np.concatenate(s_exact_q, axis=0),
            exact_wp=np.concatenate(s_exact_wp, axis=0),
            resnet_q=np.concatenate(s_resnet_q, axis=0),
            offsets=offsets,
        )
    return {"shard": shard_id, "states": collected, "games": games_played, "overrides": overrides}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--states", type=int, default=36000)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--shards", type=int, help="Logical shards, independent of --procs (default: one per worker)")
    parser.add_argument("--shard-offset", type=int, default=0)
    parser.add_argument("--seat-filter", default="all", choices=["all", "landlord", "landlord_down", "landlord_up"])
    parser.add_argument("--max-total-left", type=int, default=18)
    args = parser.parse_args()
    if args.worlds < 8:
        parser.error("--worlds must be >= 8 to meet the minimum number of solved worlds")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    plan = plan_shards(args, args.states, ('eg_sft',))
    targets = dict(plan)
    tasks = [
        (index, size, args.worlds, args.top_k, str(out_dir), args.seat_filter, args.max_total_left)
        for index, size in plan
    ]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.procs, len(tasks)), initializer=_init_worker) as pool:
        tot_s = tot_g = tot_ov = 0
        for done_i, r in enumerate(pool.imap_unordered(_run_shard, tasks), 1):
            index = r["shard"]
            record_shard(args, __file__, r, targets[index], _shard_seed(index))
            tot_s += r["states"]
            tot_g += r["games"]
            tot_ov += r["overrides"]
            el = time.perf_counter() - t0
            if done_i % 6 == 0 or done_i == len(tasks):
                print(
                    f"[{done_i}/{len(tasks)}] shard {r['shard']}: states={tot_s:,}, "
                    f"games={tot_g:,}, overrides={tot_ov:,} ({100*tot_ov/max(1,tot_s):.1f}%) ({el:.1f}s)",
                    flush=True,
                )
    print(f"DONE in {time.perf_counter()-t0:.1f}s: states={tot_s:,}, overrides={tot_ov:,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
