"""Compact Neural Belief Network and Exact Constrained DP Sampler for Dou Dizhu.

Predicts exact per-rank count potentials delta(r, k) for splitting free unseen cards
u_r between next-in-turn opponent opp0 = (seat + 1) % 3 and prev-in-turn opp1 = (seat + 2) % 3,
subject to exact card conservation sum_r k_r = need0.

Key properties:
- Exact joint constrained distribution:
      P(k_0..k_14 | state, sum_r k_r = need0) proportional to prod_r C(u_r, k_r) * exp(delta(r, k_r))
- Trained directly with exact constrained joint negative log-likelihood via differentiable
  15-step log-sum-exp dynamic programming.
- Exact O(15 * need0 * 5) backward-DP sampling at inference time: 100% effective sample size
  within the model posterior, zero rejection/deadlock, exact hard constraints, and < 0.5 ms
  total single-state latency on 1 CPU thread via pure-NumPy BLAS inference (`FastBeliefNetV1`).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from doudizhu_ai.cards import FULL_DECK, VALID_CARD_CODES
from doudizhu_ai.state import GameState

POSITIONS: tuple[str, str, str] = ("landlord", "landlord_down", "landlord_up")
_POS_TO_SEAT: dict[str, int] = {p: i for i, p in enumerate(POSITIONS)}

_CODES = np.array(VALID_CARD_CODES, dtype=np.int32)
_CODE_TO_RANK = np.full(31, -1, dtype=np.int32)
_CODE_TO_RANK[_CODES] = np.arange(15, dtype=np.int32)
_DECK_COUNTS = np.array([4] * 13 + [1, 1], dtype=np.int32)

# Precomputed log binomial coefficients log C(u, k) for u in 0..4, k in 0..4.
# Illegal entries (k > u) are -1e9 (masked out cleanly in log-sum-exp).
_NEG_INF = -1e9
_LOG_COMB_NP = np.full((5, 5), _NEG_INF, dtype=np.float32)
for _u in range(5):
    for _k in range(_u + 1):
        _LOG_COMB_NP[_u, _k] = math.log(math.comb(_u, _k))

_THERM4_NP = np.array([[1.0 if c > j else 0.0 for j in range(4)] for c in range(5)], dtype=np.float32)

# Actor one-hot for each of the 32 newest-first sequence slots:
# slot t=0 is played by opp1 (rel 2), t=1 by opp0 (rel 1), t=2 by my (rel 0), repeating every 3.
_SLOT_ACTOR_REL = np.array([(2 - (t % 3)) for t in range(32)], dtype=np.int32)
_SLOT_ACTOR_OH_NP = np.zeros((32, 3), dtype=np.float32)
for _t in range(32):
    _SLOT_ACTOR_OH_NP[_t, _SLOT_ACTOR_REL[_t]] = 1.0

# Precomputed rank-above masks: STRICT_ABOVE[r0, r] = 1 iff r > r0
_STRICT_ABOVE_NP = np.zeros((15, 15), dtype=np.float32)
for _r0 in range(15):
    for _r in range(_r0 + 1, 15):
        _STRICT_ABOVE_NP[_r0, _r] = 1.0

# Pair/triple above masks exclude jokers (ranks 13, 14 cannot form pairs/triples).
_STRICT_ABOVE_NONJOKER_NP = _STRICT_ABOVE_NP.copy()
_STRICT_ABOVE_NONJOKER_NP[:, 13:] = 0.0

SEQ_IN_CHANNELS = 37
RANK_FEATURES_DIM = 15 * 30  # 450
GLOBAL_FEATURES_DIM = 22
STATIC_IN_DIM = RANK_FEATURES_DIM + GLOBAL_FEATURES_DIM  # 472


def _counts_from_cards(cards: list[int]) -> np.ndarray:
    if not cards:
        return np.zeros(15, dtype=np.int32)
    arr = np.asarray(cards, dtype=np.int32)
    return np.bincount(_CODE_TO_RANK[arr], minlength=15).astype(np.int32)


def extract_canonical_state_np(state: GameState) -> dict[str, Any]:
    """Convert a `GameState` to the canonical `(seat, my_hand, played, bottom, seq32, cards_left)` arrays
    matching `pool_v1/belief_shard_*.npz` bit-for-bit.
    """
    seat = _POS_TO_SEAT[state.position]
    my_hand = _counts_from_cards(state.hand)
    played = np.stack([_counts_from_cards(state.played_cards.get(p, [])) for p in POSITIONS], axis=0)
    bottom_init = _counts_from_cards(state.three_landlord_cards)
    bottom_rem = np.maximum(0, bottom_init - played[0]).astype(np.int32)
    cards_left = np.array([int(state.cards_left.get(p, 0)) for p in POSITIONS], dtype=np.int32)

    # Build newest-first seq32 aligned to turn order: slot t belongs to (seat - 1 - t) % 3.
    seq32 = np.zeros((32, 15), dtype=np.int32)
    aseq = state.action_seq
    if aseq:
        # Walk backwards from the end of action_seq and place each action in its turn-aligned slot.
        # In standard alternating play, action_seq[-1] is opp1 (slot 0), [-2] is opp0 (slot 1), etc.
        # If a synthetic test omits earlier turns or ends on a different seat, align by expected seat.
        slot = 0
        for pos, cards in reversed(aseq):
            act_seat = _POS_TO_SEAT[pos]
            expected_seat = (seat - 1 - slot) % 3
            if act_seat != expected_seat:
                # Advance slot by 1 or 2 to realign cleanly without breaking actor semantics.
                diff = (expected_seat - act_seat) % 3
                slot += diff
            if slot >= 32:
                break
            if cards:
                seq32[slot] = _counts_from_cards(cards)
            slot += 1

    return {
        "seat": seat,
        "my_hand": my_hand,
        "played": played,
        "bottom": bottom_rem,
        "seq32": seq32,
        "cards_left": cards_left,
    }


def build_features_single_np(
    seat: int,
    my_hand: np.ndarray,
    played: np.ndarray,
    bottom: np.ndarray,
    seq32: np.ndarray,
    cards_left: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Build `(seq_x [37, 32], static_x [472], free_pool [15], need0, need1)` for one state.

    Guaranteed to match `build_features_batch_torch` to within float32 rounding (<1e-6).
    """
    opp0 = (seat + 1) % 3
    opp1 = (seat + 2) % 3

    # Teams: 1 = Landlord, 0 = Farmer, indexed by relative actor (0=my, 1=opp0, 2=opp1)
    teams = (1 if seat == 0 else 0, 1 if opp0 == 0 else 0, 1 if opp1 == 0 else 0)

    unseen = _DECK_COUNTS - my_hand - played.sum(axis=0)
    locked0 = bottom if opp0 == 0 else np.zeros(15, dtype=np.int32)
    locked1 = bottom if opp1 == 0 else np.zeros(15, dtype=np.int32)
    # Clamp locked to unseen for safety on synthetic/partial inputs
    locked0 = np.minimum(locked0, unseen)
    locked1 = np.minimum(locked1, unseen - locked0)
    free_pool = np.maximum(0, unseen - locked0 - locked1)

    need0 = max(0, int(cards_left[opp0]) - int(locked0.sum()))
    need1 = max(0, int(cards_left[opp1]) - int(locked1.sum()))

    # Parse seq32 chronologically from t_max down to 0
    step_sums = seq32.sum(axis=1)
    nz = np.nonzero(step_sums > 0)[0]
    t_max = int(nz[-1]) if len(nz) > 0 else -1

    seq_x = np.zeros((SEQ_IN_CHANNELS, 32), dtype=np.float32)
    seq_x[34:37, :] = _SLOT_ACTOR_OH_NP.T

    last_move_opp0 = np.zeros(15, dtype=np.float32)
    last_move_opp1 = np.zeros(15, dtype=np.float32)
    pass_single_above = np.zeros((2, 15), dtype=np.float32)
    pass_pair_above = np.zeros((2, 15), dtype=np.float32)
    pass_triple_above = np.zeros((2, 15), dtype=np.float32)
    enemy_pass_cnt = np.zeros(2, dtype=np.float32)
    tm_pass_cnt = np.zeros(2, dtype=np.float32)

    cur_move = np.zeros(15, dtype=np.int32)
    cur_actor = -1
    passes = 0

    for t in range(t_max, -1, -1):
        a = int(_SLOT_ACTOR_REL[t])
        m = seq32[t]
        mc = int(step_sums[t])
        seq_x[30, t] = 1.0  # is_valid

        if mc > 0:
            mf = m.astype(np.float32) * 0.25
            seq_x[0:15, t] = mf
            if cur_actor == -1:
                seq_x[32, t] = 1.0  # is_free_lead
            if a == 1:
                last_move_opp0 = mf
            elif a == 2:
                last_move_opp1 = mf
            cur_move = m
            cur_actor = a
            passes = 0
        else:
            seq_x[31, t] = 1.0  # is_pass
            if cur_actor != -1:
                is_enemy = teams[a] != teams[cur_actor]
                if is_enemy:
                    seq_x[15:30, t] = cur_move.astype(np.float32) * 0.25
                    if a in (1, 2):
                        oi = a - 1
                        enemy_pass_cnt[oi] += 1.0
                        # Recency weight: 1.0 at t=0 decaying gently to ~0.35 at t=31
                        rec = 1.0 / (1.0 + 0.06 * float(t))
                        cm_sum = int(cur_move.sum())
                        cm_max = int(cur_move.max())
                        if cm_sum == 1:
                            r0 = int(np.argmax(cur_move))
                            pass_single_above[oi] = np.maximum(
                                pass_single_above[oi], _STRICT_ABOVE_NP[r0] * rec
                            )
                        elif cm_sum == 2 and cm_max == 2:
                            r0 = int(np.argmax(cur_move))
                            pass_pair_above[oi] = np.maximum(
                                pass_pair_above[oi], _STRICT_ABOVE_NONJOKER_NP[r0] * rec
                            )
                        elif cm_max == 3 and int((cur_move == 3).sum()) == 1:
                            r0 = int(np.argmax(cur_move))
                            pass_triple_above[oi] = np.maximum(
                                pass_triple_above[oi], _STRICT_ABOVE_NONJOKER_NP[r0] * rec
                            )
                else:
                    seq_x[33, t] = 1.0  # passed_teammate
                    if a in (1, 2):
                        tm_pass_cnt[a - 1] += 1.0
            passes += 1
            if passes >= 2:
                cur_move = np.zeros(15, dtype=np.int32)
                cur_actor = -1
                passes = 0

    # Per-rank features (15, 30)
    rank_f = np.empty((15, 30), dtype=np.float32)
    rank_f[:, 0:4] = _THERM4_NP[np.clip(my_hand, 0, 4)]
    rank_f[:, 4:8] = _THERM4_NP[np.clip(played[seat], 0, 4)]
    rank_f[:, 8:12] = _THERM4_NP[np.clip(played[opp0], 0, 4)]
    rank_f[:, 12:16] = _THERM4_NP[np.clip(played[opp1], 0, 4)]
    rank_f[:, 16:20] = _THERM4_NP[np.clip(free_pool, 0, 4)]
    rank_f[:, 20] = locked0.astype(np.float32) * (1.0 / 3.0)
    rank_f[:, 21] = locked1.astype(np.float32) * (1.0 / 3.0)
    rank_f[:, 22] = last_move_opp0
    rank_f[:, 23] = last_move_opp1
    rank_f[:, 24] = pass_single_above[0]
    rank_f[:, 25] = pass_single_above[1]
    rank_f[:, 26] = pass_pair_above[0]
    rank_f[:, 27] = pass_pair_above[1]
    rank_f[:, 28] = pass_triple_above[0]
    rank_f[:, 29] = pass_triple_above[1]

    # Global scalars (22,)
    glob = np.zeros(GLOBAL_FEATURES_DIM, dtype=np.float32)
    glob[seat] = 1.0
    glob[3] = float(cards_left[seat]) / 20.0
    glob[4] = float(cards_left[opp0]) / 20.0
    glob[5] = float(cards_left[opp1]) / 20.0
    glob[6] = float(need0) / 20.0
    glob[7] = float(need1) / 20.0
    glob[8] = float(need0) / float(max(1, need0 + need1))
    glob[9] = float(locked0.sum()) / 3.0
    glob[10] = float(locked1.sum()) / 3.0
    glob[11] = float(played.sum()) / 54.0
    glob[12] = float(t_max + 1) / 32.0
    glob[13] = enemy_pass_cnt[0] / 8.0
    glob[14] = enemy_pass_cnt[1] / 8.0
    glob[15] = tm_pass_cnt[0] / 8.0
    glob[16] = tm_pass_cnt[1] / 8.0
    glob[17] = 1.0 if cur_actor != -1 else 0.0
    glob[18] = 1.0 if cur_actor == 1 else 0.0
    glob[19] = 1.0 if cur_actor == 2 else 0.0
    glob[20] = float(cur_move.sum()) / 12.0 if cur_actor != -1 else 0.0
    glob[21] = float(cur_move.max()) / 4.0 if cur_actor != -1 else 0.0

    static_x = np.concatenate([rank_f.reshape(-1), glob], axis=0)
    return seq_x, static_x, free_pool, need0, need1


def build_features_batch_torch(
    seat: torch.Tensor,        # (B,) long
    my_hand: torch.Tensor,     # (B, 15) long
    played: torch.Tensor,      # (B, 3, 15) long
    bottom: torch.Tensor,      # (B, 15) long
    seq32: torch.Tensor,       # (B, 32, 15) long
    cards_left: torch.Tensor,  # (B, 3) long
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU/CPU batch feature builder matching `build_features_single_np` bit-for-bit.

    Returns `(seq_x [B, 37, 32], static_x [B, 472], free_pool [B, 15], need0 [B], need1 [B])`.
    """
    dev = seat.device
    B = seat.shape[0]
    b_idx = torch.arange(B, device=dev)

    opp0 = (seat + 1) % 3
    opp1 = (seat + 2) % 3

    deck = torch.tensor(_DECK_COUNTS, device=dev, dtype=torch.long)
    therm = torch.tensor(_THERM4_NP, device=dev, dtype=torch.float32)
    strict_above = torch.tensor(_STRICT_ABOVE_NP, device=dev, dtype=torch.float32)
    strict_above_nj = torch.tensor(_STRICT_ABOVE_NONJOKER_NP, device=dev, dtype=torch.float32)
    slot_actor_oh = torch.tensor(_SLOT_ACTOR_OH_NP, device=dev, dtype=torch.float32)

    played_my = played[b_idx, seat]
    played_o0 = played[b_idx, opp0]
    played_o1 = played[b_idx, opp1]

    unseen = deck.unsqueeze(0) - my_hand - played.sum(dim=1)
    locked0 = torch.where((opp0 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
    locked1 = torch.where((opp1 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
    locked0 = torch.minimum(locked0, unseen)
    locked1 = torch.minimum(locked1, unseen - locked0)
    free_pool = torch.clamp(unseen - locked0 - locked1, min=0)

    cl_my = cards_left[b_idx, seat]
    cl_o0 = cards_left[b_idx, opp0]
    cl_o1 = cards_left[b_idx, opp1]
    need0 = torch.clamp(cl_o0 - locked0.sum(dim=1), min=0)
    need1 = torch.clamp(cl_o1 - locked1.sum(dim=1), min=0)

    # Team of relative actors: (B, 3) -> 1 if landlord else 0
    teams = torch.stack([(seat == 0), (opp0 == 0), (opp1 == 0)], dim=1)  # (B, 3) bool

    # Find t_max per sample: largest t in 0..31 where seq32[:, t].sum() > 0, else -1
    step_sums = seq32.sum(dim=2)  # (B, 32)
    t_grid = torch.arange(32, device=dev, dtype=torch.long).unsqueeze(0)  # (1, 32)
    valid_indices = torch.where(step_sums > 0, t_grid, torch.full_like(step_sums, -1))
    t_max = valid_indices.max(dim=1).values  # (B,)

    seq_x = torch.zeros((B, SEQ_IN_CHANNELS, 32), device=dev, dtype=torch.float32)
    seq_x[:, 34:37, :] = slot_actor_oh.T.unsqueeze(0)

    last_move_o0 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    last_move_o1 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    pass_single_o0 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    pass_single_o1 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    pass_pair_o0 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    pass_pair_o1 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    pass_triple_o0 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    pass_triple_o1 = torch.zeros((B, 15), device=dev, dtype=torch.float32)
    enemy_pass_o0 = torch.zeros(B, device=dev, dtype=torch.float32)
    enemy_pass_o1 = torch.zeros(B, device=dev, dtype=torch.float32)
    tm_pass_o0 = torch.zeros(B, device=dev, dtype=torch.float32)
    tm_pass_o1 = torch.zeros(B, device=dev, dtype=torch.float32)

    cur_move = torch.zeros((B, 15), device=dev, dtype=torch.long)
    cur_actor = torch.full((B,), -1, device=dev, dtype=torch.long)
    passes = torch.zeros(B, device=dev, dtype=torch.long)
    zeros_15 = torch.zeros((B, 15), device=dev, dtype=torch.long)

    for t in range(31, -1, -1):
        a = int(_SLOT_ACTOR_REL[t])
        is_val = t <= t_max  # (B,)
        m = seq32[:, t, :]  # (B, 15)
        mc = step_sums[:, t]  # (B,)
        non_empty = is_val & (mc > 0)
        is_pass = is_val & (mc == 0)

        seq_x[:, 30, t] = is_val.float()

        # Non-empty plays
        mf = m.float() * 0.25
        ne_col = non_empty.unsqueeze(1)
        seq_x[:, 0:15, t] = torch.where(ne_col, mf, seq_x[:, 0:15, t])
        is_free_lead = non_empty & (cur_actor == -1)
        seq_x[:, 32, t] = is_free_lead.float()

        if a == 1:
            last_move_o0 = torch.where(ne_col, mf, last_move_o0)
        elif a == 2:
            last_move_o1 = torch.where(ne_col, mf, last_move_o1)

        # Passes
        seq_x[:, 31, t] = is_pass.float()
        has_cur = is_pass & (cur_actor != -1)
        safe_cur_actor = torch.clamp(cur_actor, min=0)
        cur_team = teams[b_idx, safe_cur_actor]
        a_team = teams[:, a]
        is_enemy_pass = has_cur & (a_team != cur_team)
        is_tm_pass = has_cur & (a_team == cur_team)

        ep_col = is_enemy_pass.unsqueeze(1)
        seq_x[:, 15:30, t] = torch.where(ep_col, cur_move.float() * 0.25, seq_x[:, 15:30, t])
        seq_x[:, 33, t] = is_tm_pass.float()

        if a in (1, 2):
            rec = 1.0 / (1.0 + 0.06 * float(t))
            cm_sum = cur_move.sum(dim=1)
            cm_max, cm_arg = cur_move.max(dim=1)
            is_single = is_enemy_pass & (cm_sum == 1)
            is_pair = is_enemy_pass & (cm_sum == 2) & (cm_max == 2)
            is_triple = is_enemy_pass & (cm_max == 3) & ((cur_move == 3).sum(dim=1) == 1)

            s_mask = strict_above[cm_arg] * (is_single.float().unsqueeze(1) * rec)
            p_mask = strict_above_nj[cm_arg] * (is_pair.float().unsqueeze(1) * rec)
            tr_mask = strict_above_nj[cm_arg] * (is_triple.float().unsqueeze(1) * rec)

            if a == 1:
                enemy_pass_o0 = enemy_pass_o0 + is_enemy_pass.float()
                tm_pass_o0 = tm_pass_o0 + is_tm_pass.float()
                pass_single_o0 = torch.maximum(pass_single_o0, s_mask)
                pass_pair_o0 = torch.maximum(pass_pair_o0, p_mask)
                pass_triple_o0 = torch.maximum(pass_triple_o0, tr_mask)
            else:
                enemy_pass_o1 = enemy_pass_o1 + is_enemy_pass.float()
                tm_pass_o1 = tm_pass_o1 + is_tm_pass.float()
                pass_single_o1 = torch.maximum(pass_single_o1, s_mask)
                pass_pair_o1 = torch.maximum(pass_pair_o1, p_mask)
                pass_triple_o1 = torch.maximum(pass_triple_o1, tr_mask)

        # State transition for next chronological step
        new_passes = torch.where(is_pass, passes + 1, passes)
        reset_trick = is_pass & (new_passes >= 2)

        cur_move = torch.where(ne_col, m, torch.where(reset_trick.unsqueeze(1), zeros_15, cur_move))
        cur_actor = torch.where(
            non_empty,
            torch.full_like(cur_actor, a),
            torch.where(reset_trick, torch.full_like(cur_actor, -1), cur_actor),
        )
        passes = torch.where(non_empty | reset_trick, torch.zeros_like(passes), new_passes)

    # Assemble per-rank features (B, 15, 30)
    rank_f = torch.cat(
        [
            therm[torch.clamp(my_hand, 0, 4)],
            therm[torch.clamp(played_my, 0, 4)],
            therm[torch.clamp(played_o0, 0, 4)],
            therm[torch.clamp(played_o1, 0, 4)],
            therm[torch.clamp(free_pool, 0, 4)],
            (locked0.float() * (1.0 / 3.0)).unsqueeze(2),
            (locked1.float() * (1.0 / 3.0)).unsqueeze(2),
            last_move_o0.unsqueeze(2),
            last_move_o1.unsqueeze(2),
            pass_single_o0.unsqueeze(2),
            pass_single_o1.unsqueeze(2),
            pass_pair_o0.unsqueeze(2),
            pass_pair_o1.unsqueeze(2),
            pass_triple_o0.unsqueeze(2),
            pass_triple_o1.unsqueeze(2),
        ],
        dim=2,
    )  # (B, 15, 30)

    # Assemble global scalars (B, 22)
    seat_oh = F.one_hot(seat, num_classes=3).float()
    has_active = (cur_actor != -1).float()
    cm_sum_f = cur_move.sum(dim=1).float() * (1.0 / 12.0) * has_active
    cm_max_f = cur_move.max(dim=1).values.float() * (1.0 / 4.0) * has_active

    glob = torch.cat(
        [
            seat_oh,
            (cl_my.float() / 20.0).unsqueeze(1),
            (cl_o0.float() / 20.0).unsqueeze(1),
            (cl_o1.float() / 20.0).unsqueeze(1),
            (need0.float() / 20.0).unsqueeze(1),
            (need1.float() / 20.0).unsqueeze(1),
            (need0.float() / torch.clamp(need0 + need1, min=1).float()).unsqueeze(1),
            (locked0.sum(dim=1).float() / 3.0).unsqueeze(1),
            (locked1.sum(dim=1).float() / 3.0).unsqueeze(1),
            (played.sum(dim=(1, 2)).float() / 54.0).unsqueeze(1),
            ((t_max + 1).float() / 32.0).unsqueeze(1),
            (enemy_pass_o0 / 8.0).unsqueeze(1),
            (enemy_pass_o1 / 8.0).unsqueeze(1),
            (tm_pass_o0 / 8.0).unsqueeze(1),
            (tm_pass_o1 / 8.0).unsqueeze(1),
            has_active.unsqueeze(1),
            (cur_actor == 1).float().unsqueeze(1),
            (cur_actor == 2).float().unsqueeze(1),
            cm_sum_f.unsqueeze(1),
            cm_max_f.unsqueeze(1),
        ],
        dim=1,
    )  # (B, 22)

    static_x = torch.cat([rank_f.reshape(B, -1), glob], dim=1)
    return seq_x, static_x, free_pool, need0, need1


# ---------------------------------------------------------------------------
# Exact Constrained Dynamic Programming (PyTorch differentiable + NumPy fast)
# ---------------------------------------------------------------------------


def exact_dp_joint_nll_torch(
    delta_logits: torch.Tensor,  # (B, 15, 5)
    free_pool: torch.Tensor,     # (B, 15) long in 0..4
    target_k0: torch.Tensor,     # (B, 15) long in 0..u_r
    need0: torch.Tensor,         # (B,) long in 0..20
) -> torch.Tensor:
    """Compute exact constrained joint negative log-likelihood per sample:
        -log P(k = target_k0 | sum_r k_r = need0)
    where log w(r, k) = log C(u_r, k) + delta_logits(r, k) for k <= u_r else -inf.
    """
    dev = delta_logits.device
    B = delta_logits.shape[0]
    log_comb = torch.tensor(_LOG_COMB_NP, device=dev, dtype=torch.float32)  # (5, 5)

    # Legal mask and log weights (B, 15, 5)
    u_clamped = torch.clamp(free_pool, 0, 4)
    lc = log_comb[u_clamped]  # (B, 15, 5), -1e9 where k > u_r
    k_grid = torch.arange(5, device=dev).view(1, 1, 5)
    legal = k_grid <= u_clamped.unsqueeze(2)
    log_w = torch.where(legal, lc + delta_logits, torch.full_like(delta_logits, _NEG_INF))

    # Forward DP: dp[s] = log sum_{k_0 + ... + k_{r-1} = s} prod w_j(k_j), s in 0..20
    S = 21
    dp = torch.full((B, S), _NEG_INF, device=dev, dtype=torch.float32)
    dp[:, 0] = 0.0

    for r in range(15):
        lw_r = log_w[:, r, :]  # (B, 5)
        # Collect shifted slices: term k contributes dp[:, s-k] + lw_r[:, k] for s >= k
        terms = []
        for k in range(5):
            if k == 0:
                shifted = dp
            else:
                pad = torch.full((B, k), _NEG_INF, device=dev, dtype=torch.float32)
                shifted = torch.cat([pad, dp[:, : S - k]], dim=1)
            terms.append(shifted + lw_r[:, k : k + 1])
        dp = torch.logsumexp(torch.stack(terms, dim=0), dim=0)  # (B, S)

    b_idx = torch.arange(B, device=dev)
    log_z = dp[b_idx, torch.clamp(need0, 0, S - 1)]  # (B,)

    # Ground-truth numerator: sum_r log_w[b, r, target_k0[b, r]]
    gt_lw = log_w.gather(dim=2, index=torch.clamp(target_k0, 0, 4).unsqueeze(2)).squeeze(2)
    log_num = gt_lw.sum(dim=1)  # (B,)
    return log_z - log_num


@torch.no_grad()
def exact_dp_marginals_torch(
    delta_logits: torch.Tensor,  # (B, 15, 5)
    free_pool: torch.Tensor,     # (B, 15) long
    need0: torch.Tensor,         # (B,) long
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact constrained marginals P(k_r = k | sum k_r = need0) and log_Z via Forward-Backward DP.

    Returns `(marginals [B, 15, 5], log_z [B])`.
    """
    dev = delta_logits.device
    B = delta_logits.shape[0]
    S = 21
    log_comb = torch.tensor(_LOG_COMB_NP, device=dev, dtype=torch.float32)

    u_clamped = torch.clamp(free_pool, 0, 4)
    lc = log_comb[u_clamped]
    k_grid = torch.arange(5, device=dev).view(1, 1, 5)
    legal = k_grid <= u_clamped.unsqueeze(2)
    log_w = torch.where(legal, lc + delta_logits, torch.full_like(delta_logits, _NEG_INF))

    # Forward tables F[r]: (B, S) for r=0..15
    F_tab = [torch.full((B, S), _NEG_INF, device=dev, dtype=torch.float32) for _ in range(16)]
    F_tab[0][:, 0] = 0.0
    for r in range(15):
        lw_r = log_w[:, r, :]
        terms = []
        for k in range(5):
            if k == 0:
                shifted = F_tab[r]
            else:
                pad = torch.full((B, k), _NEG_INF, device=dev, dtype=torch.float32)
                shifted = torch.cat([pad, F_tab[r][:, : S - k]], dim=1)
            terms.append(shifted + lw_r[:, k : k + 1])
        F_tab[r + 1] = torch.logsumexp(torch.stack(terms, dim=0), dim=0)

    # Backward tables B[r]: (B, S) = sum over ranks r..14 summing to s
    B_tab = [torch.full((B, S), _NEG_INF, device=dev, dtype=torch.float32) for _ in range(16)]
    B_tab[15][:, 0] = 0.0
    for r in range(14, -1, -1):
        lw_r = log_w[:, r, :]
        terms = []
        for k in range(5):
            if k == 0:
                shifted = B_tab[r + 1]
            else:
                pad = torch.full((B, k), _NEG_INF, device=dev, dtype=torch.float32)
                shifted = torch.cat([pad, B_tab[r + 1][:, : S - k]], dim=1)
            terms.append(shifted + lw_r[:, k : k + 1])
        B_tab[r] = torch.logsumexp(torch.stack(terms, dim=0), dim=0)

    b_idx = torch.arange(B, device=dev)
    n0 = torch.clamp(need0, 0, S - 1)
    log_z = F_tab[15][b_idx, n0]  # (B,)

    # For each rank r and count k:
    # log P(k_r = k) = log_w[r, k] + logsumexp_{s_l=0..S-1} (F[r, s_l] + B[r+1, need0 - k - s_l]) - log_z
    s_l = torch.arange(S, device=dev).view(1, S)  # (1, S)
    marginals = torch.zeros((B, 15, 5), device=dev, dtype=torch.float32)
    for r in range(15):
        Fr = F_tab[r]       # (B, S)
        Br1 = B_tab[r + 1]  # (B, S)
        for k in range(5):
            rem = n0.unsqueeze(1) - k - s_l  # (B, S)
            valid_rem = (rem >= 0) & (rem < S)
            rem_safe = torch.clamp(rem, 0, S - 1)
            b_vals = Br1.gather(dim=1, index=rem_safe)
            pair = torch.where(valid_rem, Fr + b_vals, torch.full_like(Fr, _NEG_INF))
            log_p = log_w[:, r, k] + torch.logsumexp(pair, dim=1) - log_z
            marginals[:, r, k] = torch.where(
                legal[:, r, k] & (log_p > -50.0), torch.exp(torch.clamp(log_p, max=0.0)), torch.zeros_like(log_p)
            )
    # Normalize softly for floating-point hygiene
    marginals = marginals / torch.clamp(marginals.sum(dim=2, keepdim=True), min=1e-12)
    return marginals, log_z


def exact_dp_sample_np(
    delta_logits: np.ndarray,  # (15, 5) float32
    free_pool: np.ndarray,     # (15,) int32
    need0: int,
    n_samples: int,
    rng: Any,
    temperature: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Sample `n_samples` exact i.i.d. rank-count vectors `k0` of shape `(n_samples, 15)`
    satisfying `0 <= k0[i, r] <= free_pool[r]` and `k0[i].sum() == need0` from:
        P(k) proportional to prod_r C(u_r, k_r) * exp(temperature * delta_logits[r, k_r]).

    Also returns `ess_ratio` in `(0, 1]`, defined as the importance-sampling ESS ratio
    of the posterior relative to the uniform distribution (estimated analytically from the
    sampled log-ratio weights), matching the interpretability of `effective_sample_acceptance`.
    """
    S = need0 + 1
    if n_samples <= 0:
        return np.zeros((0, 15), dtype=np.int32), 1.0
    if need0 == 0:
        return np.zeros((n_samples, 15), dtype=np.int32), 1.0
    total_free = int(free_pool.sum())
    if need0 >= total_free:
        return np.repeat(free_pool[None, :], n_samples, axis=0).astype(np.int32), 1.0

    # Build log_w[r, k]
    log_w = np.full((15, 5), -np.inf, dtype=np.float64)
    scaled_delta = delta_logits.astype(np.float64) * float(temperature)
    for r in range(15):
        u = int(free_pool[r])
        for k in range(u + 1):
            log_w[r, k] = float(_LOG_COMB_NP[u, k]) + float(scaled_delta[r, k])

    # Backward DP in log-space: B[r, s] = log sum_{k_r + ... + k_14 = s} prod w_j(k_j)
    B = np.full((16, S), -np.inf, dtype=np.float64)
    B[15, 0] = 0.0
    for r in range(14, -1, -1):
        u = int(free_pool[r])
        next_row = B[r + 1]
        if u == 0:
            B[r] = next_row + log_w[r, 0]
            continue
        # Vectorized log-sum-exp over k = 0..u
        max_k = min(u, need0)
        # Collect candidate values of shape (max_k + 1, S)
        cand = np.full((max_k + 1, S), -np.inf, dtype=np.float64)
        for k in range(max_k + 1):
            lw = log_w[r, k]
            if k == 0:
                cand[k] = next_row + lw
            else:
                cand[k, k:] = next_row[: S - k] + lw
        m = np.max(cand, axis=0)
        valid = np.isfinite(m)
        out = np.full(S, -np.inf, dtype=np.float64)
        if np.any(valid):
            out[valid] = m[valid] + np.log(np.sum(np.exp(cand[:, valid] - m[valid]), axis=0))
        B[r] = out

    log_z = B[0, need0]
    if not np.isfinite(log_z):
        # Fallback to uniform (should never happen for valid need0 <= total_free)
        raise RuntimeError(f"Exact DP log_Z not finite (need0={need0}, total_free={total_free})")

    # Precompute tiny conditional CDF table once over s in 0..need0 (at most 21 states!)
    # and draw all uniforms in one fast vectorized NumPy call.
    if isinstance(rng, np.random.Generator):
        u_draws = rng.random((n_samples, 15))
    elif hasattr(rng, "getrandbits"):
        u_draws = np.random.default_rng(rng.getrandbits(64)).random((n_samples, 15))
    else:
        u_draws = np.random.default_rng().random((n_samples, 15))

    samples = np.zeros((n_samples, 15), dtype=np.int32)
    rem = np.full(n_samples, need0, dtype=np.int32)
    sample_delta_sum = np.zeros(n_samples, dtype=np.float64)
    s_grid = np.arange(S, dtype=np.int32)

    for r in range(15):
        u = int(free_pool[r])
        if u == 0:
            sample_delta_sum += scaled_delta[r, 0]
            continue
        max_k = min(u, need0)
        # Build conditional CDF[s, k] for s = 0..need0, k = 0..max_k
        log_p = np.full((S, max_k + 1), -np.inf, dtype=np.float64)
        for k in range(max_k + 1):
            log_p[k:, k] = log_w[r, k] + B[r + 1, : S - k]
        row_m = np.max(log_p, axis=1, keepdims=True)
        valid_s = np.isfinite(row_m[:, 0])
        cdf_tab = np.ones((S, max_k + 1), dtype=np.float64)
        if np.any(valid_s):
            probs = np.exp(log_p[valid_s] - row_m[valid_s])
            probs /= np.sum(probs, axis=1, keepdims=True)
            c_sub = np.cumsum(probs, axis=1)
            # Enforce exact cdf=1.0 at the highest finite-weight legal k for each state s
            last_legal = np.max(
                np.where(np.isfinite(log_p[valid_s]), np.arange(max_k + 1)[None, :], 0),
                axis=1,
                keepdims=True,
            )
            c_sub = np.where(np.arange(max_k + 1)[None, :] >= last_legal, 1.0, c_sub)
            cdf_tab[valid_s] = c_sub
        # Vectorized lookup & inverse-CDF draw across all n_samples
        ur = u_draws[:, r : r + 1]
        chosen_k = (ur > cdf_tab[rem, :-1]).sum(axis=1).astype(np.int32)
        chosen_k = np.minimum(chosen_k, np.minimum(u, rem))
        samples[:, r] = chosen_k
        rem -= chosen_k
        sample_delta_sum += scaled_delta[r, chosen_k]

    # Compute concentration / ESS ratio of posterior vs uniform:
    # exp(-KL(P||P_unif)) is strictly in (0, 1] and equals 1 iff P == Uniform.
    log_c_total = math.lgamma(total_free + 1) - math.lgamma(need0 + 1) - math.lgamma(total_free - need0 + 1)
    kl_est = float(np.mean(sample_delta_sum)) - float(log_z - log_c_total)
    ess_ratio = float(max(1e-4, min(1.0, math.exp(-max(0.0, kl_est)))))
    return samples, ess_ratio


# ---------------------------------------------------------------------------
# Neural Network Architecture: BeliefNetV1 (PyTorch) + FastBeliefNetV1 (NumPy)
# ---------------------------------------------------------------------------


class BeliefNetV1(nn.Module):
    """Dual-Stream Dilated Temporal Conv1d + Residual MLP Belief Network.

    Architecture:
      - Temporal stream on (B, 37, 32):
          Conv1d(37 -> t_ch, k=3, pad=1) + ReLU
          ResBlock1 (k=3, pad=1): Conv1d -> ReLU -> Conv1d + skip -> ReLU
          ResBlock2 (dilation=3 on first conv to link same-player turns t, t+3, t+6!):
              Conv1d(k=3, dil=3, pad=3) -> ReLU -> Conv1d(k=3, pad=1) + skip -> ReLU
          Multi-scale pool: [h[:,:,0], h[:,:,1], h[:,:,2], mean, amax] -> 5 * t_ch
      - Static + Temporal Fusion Residual MLP:
          Linear(472 + 5 * t_ch -> hidden) + LayerNorm + ReLU
          `n_blocks` x Pre/Post-LN Residual MLP blocks (hidden -> hidden -> hidden)
          Linear(hidden -> 75) -> reshape (B, 15, 5) delta_logits
    """

    def __init__(
        self,
        t_ch: int = 64,
        hidden: int = 320,
        n_blocks: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.t_ch = t_ch
        self.hidden = hidden
        self.n_blocks = n_blocks

        self.t_in = nn.Conv1d(SEQ_IN_CHANNELS, t_ch, kernel_size=3, padding=1)
        self.t_b1_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b1_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b2_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=3, dilation=3)
        self.t_b2_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)

        in_dim = STATIC_IN_DIM + 5 * t_ch
        self.fc_in = nn.Linear(in_dim, hidden)
        self.ln_in = nn.LayerNorm(hidden)

        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "fc1": nn.Linear(hidden, hidden),
                        "ln1": nn.LayerNorm(hidden),
                        "fc2": nn.Linear(hidden, hidden),
                        "ln2": nn.LayerNorm(hidden),
                    }
                )
            )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 75)
        # Initialize output head near zero so initial model matches exact uniform hypergeometric!
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)

    def forward(self, seq_x: torch.Tensor, static_x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.t_in(seq_x))
        r = F.relu(self.t_b1_c1(h))
        h = F.relu(h + self.t_b1_c2(r))
        r = F.relu(self.t_b2_c1(h))
        h = F.relu(h + self.t_b2_c2(r))

        t_pool = torch.cat(
            [h[:, :, 0], h[:, :, 1], h[:, :, 2], h.mean(dim=-1), h.amax(dim=-1)], dim=-1
        )
        x = torch.cat([static_x, t_pool], dim=-1)
        x = F.relu(self.ln_in(self.fc_in(x)))
        for blk in self.blocks:
            r = F.relu(blk["ln1"](blk["fc1"](x)))
            r = self.drop(r)
            x = F.relu(x + blk["ln2"](blk["fc2"](r)))
        return self.head(x).view(-1, 15, 5)

    def export_numpy_weights(self, path: str | Path, fp16: bool = True, temperature: float = 1.0) -> None:
        """Export compact NumPy checkpoint (`.npz`) for ultra-fast CPU inference."""
        dtype = np.float16 if fp16 else np.float32
        sd = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        arrays: dict[str, np.ndarray] = {
            "meta_t_ch": np.array([self.t_ch], dtype=np.int32),
            "meta_hidden": np.array([self.hidden], dtype=np.int32),
            "meta_n_blocks": np.array([self.n_blocks], dtype=np.int32),
            "meta_temperature": np.array([temperature], dtype=np.float32),
        }
        for k, v in sd.items():
            # Keep 1D biases and LayerNorm params in float32 for precision; cast 2D/3D weights
            if v.ndim >= 2:
                arrays[k] = v.astype(dtype)
            else:
                arrays[k] = v.astype(np.float32)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)


def _conv1d_k3_np(x: np.ndarray, w_2d: np.ndarray, b: np.ndarray, dilation: int = 1) -> np.ndarray:
    """Fast single-sample 1D conv over length T=32: x is (32, C_in), w_2d is (3*C_in, C_out)."""
    T, C = x.shape
    pad = dilation
    xp = np.zeros((T + 2 * pad, C), dtype=np.float32)
    xp[pad : pad + T] = x
    # Kernel order matches PyTorch Conv1d (k=0 left, k=1 center, k=2 right)
    cols = np.concatenate([xp[0:T], xp[pad : pad + T], xp[2 * pad : 2 * pad + T]], axis=1)
    return cols @ w_2d + b


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = float(x.mean())
    xc = x - mean
    var = float(np.dot(xc, xc)) / float(x.shape[0])
    return xc * (w / math.sqrt(var + eps)) + b


class FastBeliefNetV1:
    """Pure-NumPy single-state evaluator for `BeliefNetV1` (<0.35 ms on 1 CPU thread)."""

    def __init__(self, weights_path: str | Path) -> None:
        d = np.load(weights_path)
        self.t_ch = int(d["meta_t_ch"][0])
        self.hidden = int(d["meta_hidden"][0])
        self.n_blocks = int(d["meta_n_blocks"][0])
        self.temperature = float(d["meta_temperature"][0]) if "meta_temperature" in d else 1.0

        def prep_conv(name: str) -> tuple[np.ndarray, np.ndarray]:
            # PyTorch Conv1d weight: (C_out, C_in, 3) -> reorder to (3, C_in, C_out) -> (3*C_in, C_out)
            w = d[f"{name}.weight"].astype(np.float32)
            w_2d = np.ascontiguousarray(w.transpose(2, 1, 0).reshape(-1, w.shape[0]))
            b = np.ascontiguousarray(d[f"{name}.bias"].astype(np.float32))
            return w_2d, b

        def prep_lin(name: str) -> tuple[np.ndarray, np.ndarray]:
            w = np.ascontiguousarray(d[f"{name}.weight"].astype(np.float32).T)
            b = np.ascontiguousarray(d[f"{name}.bias"].astype(np.float32))
            return w, b

        def prep_ln(name: str) -> tuple[np.ndarray, np.ndarray]:
            return (
                np.ascontiguousarray(d[f"{name}.weight"].astype(np.float32)),
                np.ascontiguousarray(d[f"{name}.bias"].astype(np.float32)),
            )

        self.t_in = prep_conv("t_in")
        self.t_b1_c1 = prep_conv("t_b1_c1")
        self.t_b1_c2 = prep_conv("t_b1_c2")
        self.t_b2_c1 = prep_conv("t_b2_c1")
        self.t_b2_c2 = prep_conv("t_b2_c2")

        self.fc_in = prep_lin("fc_in")
        self.ln_in = prep_ln("ln_in")

        self.blocks: list[tuple[Any, ...]] = []
        for i in range(self.n_blocks):
            self.blocks.append(
                (
                    prep_lin(f"blocks.{i}.fc1"),
                    prep_ln(f"blocks.{i}.ln1"),
                    prep_lin(f"blocks.{i}.fc2"),
                    prep_ln(f"blocks.{i}.ln2"),
                )
            )
        self.head = prep_lin("head")

    def predict_delta_logits(self, seq_x: np.ndarray, static_x: np.ndarray) -> np.ndarray:
        """Run single-state forward pass. `seq_x` is `(37, 32)`, `static_x` is `(472,)`.
        Returns `(15, 5)` float32 `delta_logits`.
        """
        # Transpose seq_x to (32, 37) for row-major im2col
        s = np.ascontiguousarray(seq_x.T, dtype=np.float32)
        h = np.maximum(0.0, _conv1d_k3_np(s, *self.t_in, dilation=1))
        r = np.maximum(0.0, _conv1d_k3_np(h, *self.t_b1_c1, dilation=1))
        h = np.maximum(0.0, h + _conv1d_k3_np(r, *self.t_b1_c2, dilation=1))
        r = np.maximum(0.0, _conv1d_k3_np(h, *self.t_b2_c1, dilation=3))
        h = np.maximum(0.0, h + _conv1d_k3_np(r, *self.t_b2_c2, dilation=1))

        t_pool = np.concatenate([h[0], h[1], h[2], h.mean(axis=0), h.max(axis=0)], axis=0)
        x = np.concatenate([static_x, t_pool], axis=0)
        x = np.maximum(0.0, _layernorm_np(x @ self.fc_in[0] + self.fc_in[1], *self.ln_in))
        for (fc1, ln1, fc2, ln2) in self.blocks:
            r = np.maximum(0.0, _layernorm_np(x @ fc1[0] + fc1[1], *ln1))
            x = np.maximum(0.0, x + _layernorm_np(r @ fc2[0] + fc2[1], *ln2))
        out = x @ self.head[0] + self.head[1]
        return out.reshape(15, 5)


# Global cached default BeliefNet loader (lazy, supports both V1 Exact-DP and AR V1.1 checkpoints)
_DEFAULT_BELIEF_NET: Any = None
_DEFAULT_BELIEF_NET_PATH: str | None = None
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def load_fast_belief_net(weights_path: str | Path) -> Any:
    """Auto-detect architecture from `.npz` metadata and load V1..Transformer."""
    d = np.load(weights_path)
    arch = int(d["meta_arch"][0]) if "meta_arch" in d else 1
    if arch == 8:
        from doudizhu_ai.belief_transformer_v2 import FastBeliefNetTransformerV2

        return FastBeliefNetTransformerV2(weights_path)
    if arch == 7:
        from doudizhu_ai.belief_transformer import FastBeliefNetTransformer

        return FastBeliefNetTransformer(weights_path)
    if arch == 6:
        from doudizhu_ai.belief_ar_v4 import FastBeliefNetARV4

        return FastBeliefNetARV4(weights_path)
    if arch == 5:
        from doudizhu_ai.belief_ar_v3 import FastBeliefNetARV3

        return FastBeliefNetARV3(weights_path)
    if arch == 4:
        from doudizhu_ai.belief_v2_dp import FastBeliefNetV2DP

        return FastBeliefNetV2DP(weights_path)
    if arch == 3:
        from doudizhu_ai.belief_ar_v2 import FastBeliefNetARV2

        return FastBeliefNetARV2(weights_path)
    if arch == 2:
        from doudizhu_ai.belief_ar import FastBeliefNetAR

        return FastBeliefNetAR(weights_path)
    return FastBeliefNetV1(weights_path)


def get_default_belief_net() -> Any:
    """Load and cache the default Neural Belief Net if weights are present.

    Respects `DOUDIZHU_BELIEF_PATH` (set to `off` / `none` / `0` to force rule-based fallback).
    """
    global _DEFAULT_BELIEF_NET, _DEFAULT_BELIEF_NET_PATH
    env_val = os.environ.get("DOUDIZHU_BELIEF_PATH")
    if env_val is not None:
        if env_val.strip().lower() in ("", "0", "off", "none", "false"):
            return None
        target = Path(env_val)
    else:
        target = _PACKAGE_ROOT / "weights" / "belief" / "belief_v1.npz"

    if not target.exists():
        return None
    target_str = str(target.resolve())
    if _DEFAULT_BELIEF_NET is not None and _DEFAULT_BELIEF_NET_PATH == target_str:
        return _DEFAULT_BELIEF_NET
    _DEFAULT_BELIEF_NET = load_fast_belief_net(target)
    _DEFAULT_BELIEF_NET_PATH = target_str
    return _DEFAULT_BELIEF_NET
