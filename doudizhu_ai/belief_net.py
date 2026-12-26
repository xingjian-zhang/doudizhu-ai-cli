"""Shared feature extraction and loader for the Neural Belief Network.

The shipped model is `doudizhu_ai.belief_transformer_v2.BeliefNetTransformerV2` (a dual-axis
Transformer with an autoregressive high-to-low rank sampler). It predicts how the free unseen
cards of each rank split between the two opponents, always subject to exact hard constraints
(deck conservation, exact hand sizes, locked landlord bottom cards).

This module holds the canonical-state extraction, the NumPy / Torch feature builders shared by
training and inference, and `get_default_belief_net()` (honours `DOUDIZHU_BELIEF_PATH`;
`off` falls back to the rule-based sampler in `belief.py`).
"""


from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from doudizhu_ai.cards import VALID_CARD_CODES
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




@torch.no_grad()




# ---------------------------------------------------------------------------
# Neural Network Architecture: BeliefNetV1 (PyTorch) + FastBeliefNetV1 (NumPy)
# ---------------------------------------------------------------------------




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




# Global cached default BeliefNet loader (lazy, supports both V1 Exact-DP and AR V1.1 checkpoints)
_DEFAULT_BELIEF_NET: Any = None
_DEFAULT_BELIEF_NET_PATH: str | None = None
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent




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


def load_fast_belief_net(weights_path: str | Path) -> Any:
    """Load the shipped belief network (`BeliefNetTransformerV2`, `meta_arch == 8`)."""
    d = np.load(weights_path)
    arch = int(d["meta_arch"][0]) if "meta_arch" in d else 1
    if arch != 8:
        raise ValueError(
            f"{weights_path}: unsupported belief checkpoint meta_arch={arch}; "
            "only BeliefNetTransformerV2 (meta_arch=8) is supported"
        )
    from doudizhu_ai.belief_transformer_v2 import FastBeliefNetTransformerV2

    return FastBeliefNetTransformerV2(weights_path)
