"""BeliefNetTransformerV2 (v1.8, meta_arch=8): Deep Dual-Axis GELU Transformer + Rich AR GRU.

Upgrades over BeliefNetTransformer (v1.6, meta_arch=7):
  1. 2 stacked layers of 32x32 Masked Temporal Self-Attention (Pre-LN + GELU FFN) for 2-hop
     trick-sequence reasoning across the 32 recent plies.
  2. 3 stacked layers of [15x32 Rank-to-History Cross-Attention -> 15x15 Rank Self-Attention + GELU FFN].
  3. Lean Global Fusion (hidden=192, 1 ResMLP block) freeing parameter budget for attention & AR.
  4. Enhanced d_ar=80 High-to-Low Autoregressive GRU with 13 dynamic features per rank step:
     prev_k_oh (5), rem_n0/20, rt_i/40, rem_n0/rt_i, u_i/4, k_min/4, k_max/4, opp0_has_rj, opp0_has_bj.
  5. Training-only auxiliary Rocket & Bomb heads (dropped at .npz export, 0 inference overhead).
  6. 1-slot encoder cache in FastBeliefNetTransformerV2 (PIMC refill = 0.00ms encode) +
     optional zero-bias 2-level stratified AR sampling (`DOUDIZHU_BELIEF_STRATIFIED=1`).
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

from doudizhu_ai.belief_net import (
    GLOBAL_FEATURES_DIM,
    SEQ_IN_CHANNELS,
    _SLOT_ACTOR_REL,
    _STRICT_ABOVE_NONJOKER_NP,
    _STRICT_ABOVE_NP,
    _conv1d_k3_np,
    _layernorm_np,
    build_features_batch_torch,
    build_features_single_np,
)

# ---------------------------------------------------------------------------
# Helpers inlined from the earlier belief architectures (now removed).
# ---------------------------------------------------------------------------

# --- inlined from belief_ar ---
_LGAMMA_NP = np.array([math.lgamma(n + 1) for n in range(56)], dtype=np.float64)


# --- inlined from belief_ar ---
AR_ORDER: tuple[int, ...] = tuple(range(14, -1, -1))


# --- inlined from belief_ar ---
_AR_ORDER_NP = np.array(AR_ORDER, dtype=np.int32)


# --- inlined from belief_ar ---
_NEG_INF = -1e9


# --- inlined from belief_ar ---
def _log_comb_torch(n: torch.Tensor, k: torch.Tensor, lgamma_tab: torch.Tensor) -> torch.Tensor:
    n_s = torch.clamp(n, 0, 55)
    k_s = torch.clamp(k, 0, 55)
    nk_s = torch.clamp(n - k, 0, 55)
    return lgamma_tab[n_s] - lgamma_tab[k_s] - lgamma_tab[nk_s]


# --- inlined from belief_ar_v2 ---
_LGAMMA_F32 = _LGAMMA_NP.astype(np.float32)


# --- inlined from belief_ar_v2 ---
SEQ_IN_CHANNELS_V2 = SEQ_IN_CHANNELS + 3  # 40


# --- inlined from belief_ar_v2 ---
def add_urgency_channels_single_np(
    seat: int,
    seq32: np.ndarray,       # (32, 15) int32
    cards_left: np.ndarray,  # (3,) int32
    seq_x: np.ndarray,       # (37, 32) float32
) -> np.ndarray:
    """Append 3 exact per-step reconstructed card-count urgency channels -> `(40, 32)`."""
    opp0 = (seat + 1) % 3
    opp1 = (seat + 2) % 3
    cl = np.array([int(cards_left[seat]), int(cards_left[opp0]), int(cards_left[opp1])], dtype=np.int32)
    step_sums = seq32.sum(axis=1)
    nz = np.nonzero(step_sums > 0)[0]
    t_max = int(nz[-1]) if len(nz) > 0 else -1

    # Reconstruct cards_left BEFORE each step t by walking newest -> oldest (t = 0..t_max)
    cl_before = np.zeros((32, 3), dtype=np.float32)
    cur_cl = cl.copy()
    for t in range(t_max + 1):
        a = int(_SLOT_ACTOR_REL[t])
        cur_cl[a] += int(step_sums[t])
        cl_before[t] = cur_cl.astype(np.float32) * (1.0 / 20.0)

    # Track cur_actor chronologically (t_max -> 0) to get rival_cards_left_at_t
    urg = np.zeros((3, 32), dtype=np.float32)
    cur_actor = -1
    passes = 0
    for t in range(t_max, -1, -1):
        a = int(_SLOT_ACTOR_REL[t])
        mc = int(step_sums[t])
        o1 = (a + 1) % 3
        o2 = (a + 2) % 3
        urg[0, t] = cl_before[t, a]
        urg[1, t] = cl_before[t, cur_actor] if cur_actor != -1 else 0.0
        urg[2, t] = min(cl_before[t, o1], cl_before[t, o2])
        if mc > 0:
            cur_actor = a
            passes = 0
        else:
            passes += 1
            if passes >= 2:
                cur_actor = -1
                passes = 0

    return np.concatenate([seq_x, urg], axis=0)


# --- inlined from belief_ar_v2 ---
def build_features_v2_single_np(
    seat: int,
    my_hand: np.ndarray,
    played: np.ndarray,
    bottom: np.ndarray,
    seq32: np.ndarray,
    cards_left: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Return `(seq_x40 [40,32], rank_x [30,15], glob_x [22], free_pool [15], need0, need1)`."""
    seq_x37, static_x, free_pool, need0, need1 = build_features_single_np(
        seat, my_hand, played, bottom, seq32, cards_left
    )
    seq_x40 = add_urgency_channels_single_np(seat, seq32, cards_left, seq_x37)
    rank_x = np.ascontiguousarray(static_x[:450].reshape(15, 30).T, dtype=np.float32)
    glob_x = np.ascontiguousarray(static_x[450:], dtype=np.float32)
    return seq_x40, rank_x, glob_x, free_pool, need0, need1


# --- inlined from belief_ar_v3 ---
def _tactical_rank_extra_single_np(
    seat: int,
    seq32: np.ndarray,       # (32, 15) int32
    cards_left: np.ndarray,  # (3,) int32
) -> np.ndarray:
    """Compute 12 tactical per-rank channels `(12, 15)` from seq32 + reconstructed urgency."""
    opp0 = (seat + 1) % 3
    opp1 = (seat + 2) % 3
    teams = (1 if seat == 0 else 0, 1 if opp0 == 0 else 0, 1 if opp1 == 0 else 0)
    cl = np.array([int(cards_left[seat]), int(cards_left[opp0]), int(cards_left[opp1])], dtype=np.int32)

    step_sums = seq32.sum(axis=1)
    nz = np.nonzero(step_sums > 0)[0]
    t_max = int(nz[-1]) if len(nz) > 0 else -1

    # Reconstruct exact cards_left BEFORE each step t
    cl_before = np.zeros((32, 3), dtype=np.float32)
    cur_cl = cl.copy()
    for t in range(t_max + 1):
        a = int(_SLOT_ACTOR_REL[t])
        cur_cl[a] += int(step_sums[t])
        cl_before[t] = cur_cl.astype(np.float32)

    # Channels:
    # 0,1: played_single[opp0, opp1]
    # 2,3: played_pair[opp0, opp1]
    # 4,5: played_triple_bomb[opp0, opp1]
    # 6,7: played_chain[opp0, opp1]
    # 8,9: urg_pass_single_above[opp0, opp1]
    # 10,11: urg_pass_pair_above[opp0, opp1]
    extra = np.zeros((12, 15), dtype=np.float32)
    cur_move = np.zeros(15, dtype=np.int32)
    cur_actor = -1
    passes = 0

    for t in range(t_max, -1, -1):
        a = int(_SLOT_ACTOR_REL[t])
        m = seq32[t]
        mc = int(step_sums[t])
        if mc > 0:
            if a in (1, 2):
                oi = a - 1
                m_max = int(m.max())
                n_ranks = int((m > 0).sum())
                if mc == 1:
                    r0 = int(np.argmax(m))
                    extra[0 + oi, r0] += 1.0 / 3.0
                elif mc == 2 and m_max == 2:
                    r0 = int(np.argmax(m))
                    extra[2 + oi, r0] += 1.0 / 3.0
                if m_max >= 3:
                    extra[4 + oi] += (m >= 3).astype(np.float32) * (1.0 / 2.0)
                if n_ranks >= 3:
                    extra[6 + oi] += (m > 0).astype(np.float32) * (1.0 / 3.0)
            cur_move = m
            cur_actor = a
            passes = 0
        else:
            if cur_actor != -1 and teams[a] != teams[cur_actor] and a in (1, 2):
                oi = a - 1
                rival_cl = max(1.0, float(cl_before[t, cur_actor]))
                urg_w = min(1.0, 2.0 / rival_cl)  # 1.0 at <=2 cards, 0.5 at 4, 0.2 at 10, 0.1 at 20
                cm_sum = int(cur_move.sum())
                cm_max = int(cur_move.max())
                if cm_sum == 1:
                    r0 = int(np.argmax(cur_move))
                    extra[8 + oi] = np.maximum(extra[8 + oi], _STRICT_ABOVE_NP[r0] * urg_w)
                elif cm_sum == 2 and cm_max == 2:
                    r0 = int(np.argmax(cur_move))
                    extra[10 + oi] = np.maximum(extra[10 + oi], _STRICT_ABOVE_NONJOKER_NP[r0] * urg_w)
            passes += 1
            if passes >= 2:
                cur_move = np.zeros(15, dtype=np.int32)
                cur_actor = -1
                passes = 0

    np.clip(extra[:8], 0.0, 1.0, out=extra[:8])
    return extra


# --- inlined from belief_ar_v3 ---
def build_features_v3_single_np(
    seat: int,
    my_hand: np.ndarray,
    played: np.ndarray,
    bottom: np.ndarray,
    seq32: np.ndarray,
    cards_left: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Return `(seq_x40 [40,32], rank_x42 [42,15], glob_x [22], free_pool [15], need0, need1)`."""
    seq_x40, rank_x30, glob_x, free_pool, need0, need1 = build_features_v2_single_np(
        seat, my_hand, played, bottom, seq32, cards_left
    )
    extra = _tactical_rank_extra_single_np(seat, seq32, cards_left)
    rank_x42 = np.ascontiguousarray(np.concatenate([rank_x30, extra], axis=0), dtype=np.float32)
    return seq_x40, rank_x42, glob_x, free_pool, need0, need1


# --- inlined from belief_ar_v3 ---
def _layernorm_2d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(axis=-1, keepdims=True)
    return xc * (w / np.sqrt(var + eps)) + b


# --- inlined from belief_ar_v3 ---
RANK_IN_CHANNELS_V3 = 42  # 30 base + 8 move-type + 4 urgency-pass


# --- inlined from belief_ar_v4 ---
class RankHistoryCrossAttentionBlock(nn.Module):
    """4-Head Pre-LN Cross-Attention: 15 rank queries attend directly to 32 valid history tokens."""

    def __init__(self, d_model: int = 64, d_kv_in: int = 72, n_heads: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_kv_in)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_kv_in, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        rank_seq: torch.Tensor,   # (B, 15, d_model)
        hist_seq: torch.Tensor,   # (B, 32, d_kv_in)
        valid_mask: torch.Tensor, # (B, 32) bool, True for non-padding steps
    ) -> torch.Tensor:
        B, R, D = rank_seq.shape
        T = hist_seq.shape[1]
        q = self.q_proj(self.ln_q(rank_seq)).view(B, R, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.kv_proj(self.ln_kv(hist_seq)).view(B, T, 2, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (B, H, T, Dh)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.d_head)))  # (B, H, 15, 32)
        # Ensure at least slot 0 is unmasked if history is completely empty
        safe_mask = valid_mask.clone()
        safe_mask[:, 0] = True
        scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        # Zero out contribution if entire history was empty
        any_valid = valid_mask.any(dim=1).float().view(B, 1, 1, 1)
        ctx = ((attn * any_valid) @ v).transpose(1, 2).contiguous().view(B, R, D)
        return rank_seq + self.drop(self.out_proj(ctx))


# --- inlined from belief_transformer ---
def _run_cross_attn_np(
    rank_seq: np.ndarray,
    hist_seq: np.ndarray,
    valid_mask: np.ndarray,
    n_heads: int,
    ln_q: tuple[np.ndarray, np.ndarray],
    ln_kv: tuple[np.ndarray, np.ndarray],
    q_p: tuple[np.ndarray, np.ndarray],
    kv_p: tuple[np.ndarray, np.ndarray],
    out_p: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    R, D = rank_seq.shape
    T = hist_seq.shape[0]
    Dh = D // n_heads
    if np.any(valid_mask):
        qn = _layernorm_2d_np(rank_seq, *ln_q)
        kvn = _layernorm_2d_np(hist_seq, *ln_kv)
        q = (qn @ q_p[0] + q_p[1]).reshape(R, n_heads, Dh).transpose(1, 0, 2)
        kv = (kvn @ kv_p[0] + kv_p[1]).reshape(T, 2, n_heads, Dh)
        k = kv[:, 0].transpose(1, 0, 2)
        v = kv[:, 1].transpose(1, 0, 2)
        sc = np.matmul(q, k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(float(Dh)))
        sc = np.where(valid_mask[None, None, :], sc, np.float32(-1e4))
        sc -= sc.max(axis=-1, keepdims=True)
        att = np.exp(sc)
        att /= att.sum(axis=-1, keepdims=True)
        ctx = np.matmul(att, v).transpose(1, 0, 2).reshape(R, D)
        return rank_seq + (ctx @ out_p[0] + out_p[1])
    return rank_seq + out_p[1]


# --- inlined from belief_ar_v2 ---
def build_features_v2_batch_torch(
    seat: torch.Tensor,
    my_hand: torch.Tensor,
    played: torch.Tensor,
    bottom: torch.Tensor,
    seq32: torch.Tensor,
    cards_left: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU/CPU batch feature builder matching `build_features_v2_single_np` bit-for-bit."""
    seq_x37, static_x, free_pool, need0, need1 = build_features_batch_torch(
        seat, my_hand, played, bottom, seq32, cards_left
    )
    dev = seat.device
    B = seat.shape[0]
    b_idx = torch.arange(B, device=dev)
    opp0 = (seat + 1) % 3
    opp1 = (seat + 2) % 3

    step_sums = seq32.sum(dim=2)  # (B, 32)
    t_grid = torch.arange(32, device=dev, dtype=torch.long).unsqueeze(0)
    t_max = torch.where(step_sums > 0, t_grid, torch.full_like(step_sums, -1)).max(dim=1).values

    # Walk newest -> oldest to reconstruct cards_left before step t
    cur_cl = torch.stack(
        [cards_left[b_idx, seat], cards_left[b_idx, opp0], cards_left[b_idx, opp1]], dim=1
    ).float()  # (B, 3)
    cl_before = torch.zeros((B, 32, 3), device=dev, dtype=torch.float32)
    for t in range(32):
        a = int(_SLOT_ACTOR_REL[t])
        is_val = (t <= t_max).float()
        cur_cl[:, a] = cur_cl[:, a] + step_sums[:, t].float() * is_val
        cl_before[:, t, :] = cur_cl * (1.0 / 20.0) * is_val.unsqueeze(1)

    # Chronological pass to record actor/rival/other_min urgency channels
    urg = torch.zeros((B, 3, 32), device=dev, dtype=torch.float32)
    cur_actor = torch.full((B,), -1, device=dev, dtype=torch.long)
    passes = torch.zeros(B, device=dev, dtype=torch.long)
    for t in range(31, -1, -1):
        a = int(_SLOT_ACTOR_REL[t])
        o1 = (a + 1) % 3
        o2 = (a + 2) % 3
        is_val = t <= t_max
        mc = step_sums[:, t]
        non_empty = is_val & (mc > 0)
        is_pass = is_val & (mc == 0)

        has_cur = is_val & (cur_actor != -1)
        safe_ca = torch.clamp(cur_actor, min=0)
        rival_cl = cl_before[b_idx, t, safe_ca]

        urg[:, 0, t] = torch.where(is_val, cl_before[:, t, a], torch.zeros_like(rival_cl))
        urg[:, 1, t] = torch.where(has_cur, rival_cl, torch.zeros_like(rival_cl))
        urg[:, 2, t] = torch.where(
            is_val, torch.minimum(cl_before[:, t, o1], cl_before[:, t, o2]), torch.zeros_like(rival_cl)
        )

        new_passes = torch.where(is_pass, passes + 1, passes)
        reset = is_pass & (new_passes >= 2)
        cur_actor = torch.where(
            non_empty,
            torch.full_like(cur_actor, a),
            torch.where(reset, torch.full_like(cur_actor, -1), cur_actor),
        )
        passes = torch.where(non_empty | reset, torch.zeros_like(passes), new_passes)

    seq_x40 = torch.cat([seq_x37, urg], dim=1)  # (B, 40, 32)
    rank_x = static_x[:, :450].view(B, 15, 30).transpose(1, 2).contiguous()  # (B, 30, 15)
    glob_x = static_x[:, 450:].contiguous()  # (B, 22)
    return seq_x40, rank_x, glob_x, free_pool, need0, need1


# --- inlined from belief_ar_v3 ---
def build_features_v3_batch_torch(
    seat: torch.Tensor,
    my_hand: torch.Tensor,
    played: torch.Tensor,
    bottom: torch.Tensor,
    seq32: torch.Tensor,
    cards_left: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU/CPU batch feature builder matching `build_features_v3_single_np` bit-for-bit."""
    seq_x40, rank_x30, glob_x, free_pool, need0, need1 = build_features_v2_batch_torch(
        seat, my_hand, played, bottom, seq32, cards_left
    )
    dev = seat.device
    B = seat.shape[0]
    b_idx = torch.arange(B, device=dev)
    opp0 = (seat + 1) % 3
    opp1 = (seat + 2) % 3
    teams = torch.stack([(seat == 0), (opp0 == 0), (opp1 == 0)], dim=1)  # (B, 3)

    strict_above = torch.tensor(_STRICT_ABOVE_NP, device=dev, dtype=torch.float32)
    strict_above_nj = torch.tensor(_STRICT_ABOVE_NONJOKER_NP, device=dev, dtype=torch.float32)

    step_sums = seq32.sum(dim=2)  # (B, 32)
    t_grid = torch.arange(32, device=dev, dtype=torch.long).unsqueeze(0)
    t_max = torch.where(step_sums > 0, t_grid, torch.full_like(step_sums, -1)).max(dim=1).values

    cur_cl = torch.stack(
        [cards_left[b_idx, seat], cards_left[b_idx, opp0], cards_left[b_idx, opp1]], dim=1
    ).float()
    cl_before = torch.zeros((B, 32, 3), device=dev, dtype=torch.float32)
    for t in range(32):
        a = int(_SLOT_ACTOR_REL[t])
        is_val = (t <= t_max).float()
        cur_cl[:, a] = cur_cl[:, a] + step_sums[:, t].float() * is_val
        cl_before[:, t, :] = cur_cl * is_val.unsqueeze(1)

    extra = torch.zeros((B, 12, 15), device=dev, dtype=torch.float32)
    cur_move = torch.zeros((B, 15), device=dev, dtype=torch.long)
    cur_actor = torch.full((B,), -1, device=dev, dtype=torch.long)
    passes = torch.zeros(B, device=dev, dtype=torch.long)
    zeros_15 = torch.zeros((B, 15), device=dev, dtype=torch.long)

    for t in range(31, -1, -1):
        a = int(_SLOT_ACTOR_REL[t])
        is_val = t <= t_max
        m = seq32[:, t, :]
        mc = step_sums[:, t]
        non_empty = is_val & (mc > 0)
        is_pass = is_val & (mc == 0)

        if a in (1, 2):
            oi = a - 1
            m_max, m_arg = m.max(dim=1)
            n_ranks = (m > 0).sum(dim=1)
            is_s = non_empty & (mc == 1)
            is_p = non_empty & (mc == 2) & (m_max == 2)
            is_tb = non_empty & (m_max >= 3)
            is_ch = non_empty & (n_ranks >= 3)

            m_oh = F.one_hot(m_arg, num_classes=15).float()
            extra[:, 0 + oi, :] = extra[:, 0 + oi, :] + m_oh * (is_s.float().unsqueeze(1) * (1.0 / 3.0))
            extra[:, 2 + oi, :] = extra[:, 2 + oi, :] + m_oh * (is_p.float().unsqueeze(1) * (1.0 / 3.0))
            extra[:, 4 + oi, :] = extra[:, 4 + oi, :] + (m >= 3).float() * (is_tb.float().unsqueeze(1) * 0.5)
            extra[:, 6 + oi, :] = extra[:, 6 + oi, :] + (m > 0).float() * (is_ch.float().unsqueeze(1) * (1.0 / 3.0))

            # Urgency-weighted enemy pass cutoffs
            has_cur = is_pass & (cur_actor != -1)
            safe_ca = torch.clamp(cur_actor, min=0)
            is_enemy_pass = has_cur & (teams[:, a] != teams[b_idx, safe_ca])
            rival_cl = torch.clamp(cl_before[b_idx, t, safe_ca], min=1.0)
            urg_w = torch.clamp(2.0 / rival_cl, max=1.0)
            cm_sum = cur_move.sum(dim=1)
            cm_max, cm_arg = cur_move.max(dim=1)
            ep_s = is_enemy_pass & (cm_sum == 1)
            ep_p = is_enemy_pass & (cm_sum == 2) & (cm_max == 2)
            extra[:, 8 + oi, :] = torch.maximum(
                extra[:, 8 + oi, :], strict_above[cm_arg] * (ep_s.float() * urg_w).unsqueeze(1)
            )
            extra[:, 10 + oi, :] = torch.maximum(
                extra[:, 10 + oi, :], strict_above_nj[cm_arg] * (ep_p.float() * urg_w).unsqueeze(1)
            )

        ne_col = non_empty.unsqueeze(1)
        new_passes = torch.where(is_pass, passes + 1, passes)
        reset = is_pass & (new_passes >= 2)
        cur_move = torch.where(ne_col, m, torch.where(reset.unsqueeze(1), zeros_15, cur_move))
        cur_actor = torch.where(
            non_empty,
            torch.full_like(cur_actor, a),
            torch.where(reset, torch.full_like(cur_actor, -1), cur_actor),
        )
        passes = torch.where(non_empty | reset, torch.zeros_like(passes), new_passes)

    extra_clamped = torch.cat([torch.clamp(extra[:, :8, :], 0.0, 1.0), extra[:, 8:, :]], dim=1)
    rank_x42 = torch.cat([rank_x30, extra_clamped], dim=1)
    return seq_x40, rank_x42, glob_x, free_pool, need0, need1


_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _gelu_np(x: np.ndarray) -> np.ndarray:
    """Fast tanh-approximated GELU matching PyTorch `F.gelu(..., approximate='tanh')`."""
    return np.float32(0.5) * x * (
        np.float32(1.0) + np.tanh(np.float32(_SQRT_2_OVER_PI) * (x + np.float32(0.044715) * x * x * x))
    )


class SelfAttentionGeluBlock(nn.Module):
    """4-Head Pre-LN (Optionally Masked) Self-Attention + GELU FFN."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 2)
        self.ff2 = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.d_head)))
        if valid_mask is not None:
            safe_mask = valid_mask.clone()
            safe_mask[:, 0] = True
            scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e4)
            attn = torch.softmax(scores, dim=-1)
            any_valid = valid_mask.any(dim=1).float().view(B, 1, 1, 1)
            ctx = ((attn * any_valid) @ v).transpose(1, 2).contiguous().view(B, L, D)
        else:
            attn = torch.softmax(scores, dim=-1)
            ctx = (attn @ v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.drop(self.ff2(F.gelu(self.ff1(self.ln2(x)), approximate="tanh")))
        return x


class BeliefNetTransformerV2(nn.Module):
    """Deep Dual-Axis GELU Belief Transformer (v1.8, meta_arch=8)."""

    def __init__(
        self,
        t_ch: int = 72,
        r_ch: int = 80,
        n_t_layers: int = 2,
        n_r_layers: int = 3,
        hidden: int = 192,
        n_blocks: int = 1,
        d_ar: int = 80,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.t_ch = t_ch
        self.r_ch = r_ch
        self.n_t_layers = n_t_layers
        self.n_r_layers = n_r_layers
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.d_ar = d_ar

        # 1. Temporal stream: Dilated Conv1d + N stacked 32x32 Masked Temporal Self-Attention blocks
        self.t_in = nn.Conv1d(SEQ_IN_CHANNELS_V2, t_ch, kernel_size=3, padding=1)
        self.t_b1_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b1_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b2_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=3, dilation=3)
        self.t_b2_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_pos = nn.Parameter(torch.randn(1, 32, t_ch) * 0.02)
        self.t_layers = nn.ModuleList(
            [SelfAttentionGeluBlock(d_model=t_ch, n_heads=4, dropout=dropout) for _ in range(n_t_layers)]
        )

        # 2. Rank stream: Conv1d + M stacked [15x32 Cross-Attn -> 15x15 Self-Attn + GELU FFN]
        self.r_in = nn.Conv1d(RANK_IN_CHANNELS_V3, r_ch, kernel_size=3, padding=1)
        self.r_b1_c1 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_b1_c2 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_pos = nn.Parameter(torch.randn(1, 15, r_ch) * 0.02)

        self.cross_layers = nn.ModuleList(
            [
                RankHistoryCrossAttentionBlock(d_model=r_ch, d_kv_in=t_ch, n_heads=4, dropout=dropout)
                for _ in range(n_r_layers)
            ]
        )
        self.self_layers = nn.ModuleList(
            [SelfAttentionGeluBlock(d_model=r_ch, n_heads=4, dropout=dropout) for _ in range(n_r_layers)]
        )

        self.r_to_flat = nn.Linear(r_ch, 24)
        self.r_to_ar = nn.Linear(r_ch, d_ar)

        # 3. Lean Global Fusion
        in_dim = 15 * 24 + GLOBAL_FEATURES_DIM + 5 * t_ch
        self.fc_in = nn.Linear(in_dim, hidden)
        self.ln_in = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "fc1": nn.Linear(hidden, hidden),
                        "ln1": nn.LayerNorm(hidden),
                        "fc2": nn.Linear(hidden, hidden),
                        "ln2": nn.LayerNorm(hidden),
                    }
                )
                for _ in range(n_blocks)
            ]
        )
        self.drop = nn.Dropout(dropout)

        # 4. Richer d_ar=80 High-to-Low Autoregressive GRU Decoder (13 dynamic features)
        self.ctx_proj = nn.Linear(hidden, 15 * d_ar)
        self.h0_proj = nn.Linear(hidden, d_ar)
        self.gru = nn.GRUCell(d_ar + 13, d_ar)
        self.ar_head = nn.Linear(d_ar, 5)
        nn.init.zeros_(self.ar_head.bias)
        nn.init.normal_(self.ar_head.weight, mean=0.0, std=0.01)

        # 5. Training-only auxiliary heads (omitted from .npz export!)
        self.aux_rocket_head = nn.Linear(hidden, 1)
        self.aux_bomb_head = nn.Linear(hidden, 1)

    def encode_state(
        self, seq_x: torch.Tensor, rank_x: torch.Tensor, glob_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mask = seq_x[:, 30, :] > 0.5  # (B, 32) bool

        ht = F.relu(self.t_in(seq_x))
        rt = F.relu(self.t_b1_c1(ht))
        ht = F.relu(ht + self.t_b1_c2(rt))
        rt = F.relu(self.t_b2_c1(ht))
        ht = F.relu(ht + self.t_b2_c2(rt))
        hist_seq = ht.transpose(1, 2) + self.t_pos
        for t_blk in self.t_layers:
            hist_seq = t_blk(hist_seq, valid_mask)
        t_pool = torch.cat(
            [
                hist_seq[:, 0, :],
                hist_seq[:, 1, :],
                hist_seq[:, 2, :],
                hist_seq.mean(dim=1),
                hist_seq.amax(dim=1),
            ],
            dim=-1,
        )

        hr = F.relu(self.r_in(rank_x))
        rr = F.relu(self.r_b1_c1(hr))
        hr = F.relu(hr + self.r_b1_c2(rr))
        hr_seq = hr.transpose(1, 2) + self.r_pos
        for cross_blk, self_blk in zip(self.cross_layers, self.self_layers):
            hr_seq = self_blk(cross_blk(hr_seq, hist_seq, valid_mask))

        r_flat = F.gelu(self.r_to_flat(hr_seq), approximate="tanh").reshape(seq_x.shape[0], -1)
        r_ar_ord = torch.flip(self.r_to_ar(hr_seq), dims=[1])

        x = torch.cat([r_flat, glob_x, t_pool], dim=-1)
        x = F.gelu(self.ln_in(self.fc_in(x)), approximate="tanh")
        for blk in self.blocks:
            r = F.gelu(blk["ln1"](blk["fc1"](x)), approximate="tanh")
            r = self.drop(r)
            x = F.gelu(x + blk["ln2"](blk["fc2"](r)), approximate="tanh")

        step_ctx = self.ctx_proj(x).view(-1, 15, self.d_ar) + r_ar_ord
        h0 = torch.tanh(self.h0_proj(x))
        return step_ctx, h0, x

    def forward_teacher_forced(
        self,
        seq_x: torch.Tensor,
        rank_x: torch.Tensor,
        glob_x: torch.Tensor,
        free_pool: torch.Tensor,
        target_k0: torch.Tensor,
        need0: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = seq_x.device
        B = seq_x.shape[0]
        lgamma_tab = torch.tensor(_LGAMMA_NP, device=dev, dtype=torch.float32)
        k_grid = torch.arange(5, device=dev, dtype=torch.long).view(1, 5)

        step_ctx, h, g_emb = self.encode_state(seq_x, rank_x, glob_x)
        aux_rocket_logit = self.aux_rocket_head(g_emb).squeeze(-1)
        aux_bomb_logit = self.aux_bomb_head(g_emb).squeeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            step_ctx = step_ctx.float()
            h = h.float()
            aux_rocket_logit = aux_rocket_logit.float()
            aux_bomb_logit = aux_bomb_logit.float()

            order = torch.tensor(AR_ORDER, device=dev, dtype=torch.long)
            u_ord = free_pool[:, order]
            k_ord = target_k0[:, order]
            rev_cs = torch.cumsum(torch.flip(u_ord, dims=[1]), dim=1)
            rem_tot_all = torch.flip(rev_cs, dims=[1])
            rem_after_all = rem_tot_all - u_ord

            rem_n0 = need0.clone()
            prev_k_oh = torch.zeros((B, 5), device=dev, dtype=torch.float32)
            opp0_has_rj = torch.zeros(B, device=dev, dtype=torch.float32)
            opp0_has_bj = torch.zeros(B, device=dev, dtype=torch.float32)
            total_nll = torch.zeros(B, device=dev, dtype=torch.float32)
            deltas_list: list[torch.Tensor] = []
            step0_probs = torch.zeros((B, 5), device=dev, dtype=torch.float32)

            for i in range(15):
                u_i = u_ord[:, i]
                ra_i = rem_after_all[:, i]
                rt_i = rem_tot_all[:, i]
                k_min_1d = torch.clamp(rem_n0 - ra_i, min=0)
                k_max_1d = torch.minimum(u_i, rem_n0)
                dyn = torch.stack(
                    [
                        rem_n0.float() / 20.0,
                        rt_i.float() / 40.0,
                        rem_n0.float() / torch.clamp(rt_i, min=1).float(),
                        u_i.float() / 4.0,
                        k_min_1d.float() / 4.0,
                        k_max_1d.float() / 4.0,
                        opp0_has_rj,
                        opp0_has_bj,
                    ],
                    dim=1,
                )
                z_i = torch.cat([step_ctx[:, i, :], prev_k_oh, dyn], dim=1)
                h = self.gru(z_i, h)
                delta_i = self.ar_head(h).float()
                deltas_list.append(delta_i)

                legal = (k_grid >= k_min_1d.unsqueeze(1)) & (k_grid <= k_max_1d.unsqueeze(1))
                log_hg = (
                    _log_comb_torch(u_i.unsqueeze(1), k_grid, lgamma_tab)
                    + _log_comb_torch(ra_i.unsqueeze(1), rem_n0.unsqueeze(1) - k_grid, lgamma_tab)
                    - _log_comb_torch(rt_i.unsqueeze(1), rem_n0.unsqueeze(1), lgamma_tab)
                )
                logits_i = torch.where(
                    legal, log_hg + delta_i * float(temperature), torch.full_like(delta_i, _NEG_INF)
                )
                log_probs_i = F.log_softmax(logits_i, dim=1)
                if i == 0:
                    step0_probs = torch.exp(log_probs_i)

                gt_i = torch.clamp(k_ord[:, i], 0, 4)
                total_nll = total_nll - log_probs_i.gather(dim=1, index=gt_i.unsqueeze(1)).squeeze(1)
                if i == 0:
                    opp0_has_rj = (gt_i > 0).float()
                elif i == 1:
                    opp0_has_bj = (gt_i > 0).float()
                rem_n0 = torch.clamp(rem_n0 - gt_i, min=0)
                prev_k_oh = F.one_hot(gt_i, num_classes=5).float()

            delta_all = torch.stack(deltas_list, dim=1)
        return total_nll, delta_all, step0_probs, aux_rocket_logit, aux_bomb_logit

    @torch.no_grad()
    def sample_batch_torch(
        self,
        seq_x: torch.Tensor,
        rank_x: torch.Tensor,
        glob_x: torch.Tensor,
        free_pool: torch.Tensor,
        need0: torch.Tensor,
        n_samples: int = 16,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        dev = seq_x.device
        B = seq_x.shape[0]
        K = n_samples
        BK = B * K
        lgamma_tab = torch.tensor(_LGAMMA_NP, device=dev, dtype=torch.float32)
        k_grid = torch.arange(5, device=dev, dtype=torch.long).view(1, 5)

        step_ctx, h0, _ = self.encode_state(seq_x, rank_x, glob_x)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            step_ctx = step_ctx.float().repeat_interleave(K, dim=0)
            h = h0.float().repeat_interleave(K, dim=0)
            order = torch.tensor(AR_ORDER, device=dev, dtype=torch.long)
            u_ord = free_pool[:, order].repeat_interleave(K, dim=0)
            rev_cs = torch.cumsum(torch.flip(u_ord, dims=[1]), dim=1)
            rem_tot_all = torch.flip(rev_cs, dims=[1])
            rem_after_all = rem_tot_all - u_ord

            rem_n0 = need0.repeat_interleave(K, dim=0)
            prev_k_oh = torch.zeros((BK, 5), device=dev, dtype=torch.float32)
            opp0_has_rj = torch.zeros(BK, device=dev, dtype=torch.float32)
            opp0_has_bj = torch.zeros(BK, device=dev, dtype=torch.float32)
            out_ord = torch.zeros((BK, 15), device=dev, dtype=torch.long)

            for i in range(15):
                u_i = u_ord[:, i]
                ra_i = rem_after_all[:, i]
                rt_i = rem_tot_all[:, i]
                k_min_1d = torch.clamp(rem_n0 - ra_i, min=0)
                k_max_1d = torch.minimum(u_i, rem_n0)
                dyn = torch.stack(
                    [
                        rem_n0.float() / 20.0,
                        rt_i.float() / 40.0,
                        rem_n0.float() / torch.clamp(rt_i, min=1).float(),
                        u_i.float() / 4.0,
                        k_min_1d.float() / 4.0,
                        k_max_1d.float() / 4.0,
                        opp0_has_rj,
                        opp0_has_bj,
                    ],
                    dim=1,
                )
                z_i = torch.cat([step_ctx[:, i, :], prev_k_oh, dyn], dim=1)
                h = self.gru(z_i, h)
                delta_i = self.ar_head(h).float()

                legal = (k_grid >= k_min_1d.unsqueeze(1)) & (k_grid <= k_max_1d.unsqueeze(1))
                log_hg = (
                    _log_comb_torch(u_i.unsqueeze(1), k_grid, lgamma_tab)
                    + _log_comb_torch(ra_i.unsqueeze(1), rem_n0.unsqueeze(1) - k_grid, lgamma_tab)
                    - _log_comb_torch(rt_i.unsqueeze(1), rem_n0.unsqueeze(1), lgamma_tab)
                )
                logits_i = torch.where(
                    legal, log_hg + delta_i * float(temperature), torch.full_like(delta_i, _NEG_INF)
                )
                probs_i = F.softmax(logits_i, dim=1)
                chosen = torch.multinomial(probs_i, num_samples=1).squeeze(1)
                out_ord[:, i] = chosen
                if i == 0:
                    opp0_has_rj = (chosen > 0).float()
                elif i == 1:
                    opp0_has_bj = (chosen > 0).float()
                rem_n0 = torch.clamp(rem_n0 - chosen, min=0)
                prev_k_oh = F.one_hot(chosen, num_classes=5).float()

        return torch.flip(out_ord, dims=[1]).view(B, K, 15)

    def export_numpy_weights(self, path: str | Path, fp16: bool = True, temperature: float = 1.0) -> None:
        dtype = np.float16 if fp16 else np.float32
        sd = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        arrays: dict[str, np.ndarray] = {
            "meta_arch": np.array([8], dtype=np.int32),  # 8 = BeliefNetTransformerV2
            "meta_t_ch": np.array([self.t_ch], dtype=np.int32),
            "meta_r_ch": np.array([self.r_ch], dtype=np.int32),
            "meta_n_t_layers": np.array([self.n_t_layers], dtype=np.int32),
            "meta_n_r_layers": np.array([self.n_r_layers], dtype=np.int32),
            "meta_hidden": np.array([self.hidden], dtype=np.int32),
            "meta_n_blocks": np.array([self.n_blocks], dtype=np.int32),
            "meta_d_ar": np.array([self.d_ar], dtype=np.int32),
            "meta_temperature": np.array([temperature], dtype=np.float32),
        }
        for k, v in sd.items():
            if k.startswith("aux_"):
                continue  # Training-only heads dropped at export
            arrays[k] = v.astype(dtype) if v.ndim >= 2 else v.astype(np.float32)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)


def _run_self_attn_gelu_np(
    x: np.ndarray,
    n_heads: int,
    ln1: tuple[np.ndarray, np.ndarray],
    qkv: tuple[np.ndarray, np.ndarray],
    out_p: tuple[np.ndarray, np.ndarray],
    ln2: tuple[np.ndarray, np.ndarray],
    ff1: tuple[np.ndarray, np.ndarray],
    ff2: tuple[np.ndarray, np.ndarray],
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    L, D = x.shape
    Dh = D // n_heads
    if valid_mask is None or np.any(valid_mask):
        h_ln = _layernorm_2d_np(x, *ln1)
        qkv_v = (h_ln @ qkv[0] + qkv[1]).reshape(L, 3, n_heads, Dh)
        q = qkv_v[:, 0].transpose(1, 0, 2)
        k = qkv_v[:, 1].transpose(1, 0, 2)
        v = qkv_v[:, 2].transpose(1, 0, 2)
        sc = np.matmul(q, k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(float(Dh)))
        if valid_mask is not None:
            sc = np.where(valid_mask[None, None, :], sc, np.float32(-1e4))
        sc -= sc.max(axis=-1, keepdims=True)
        att = np.exp(sc)
        att /= att.sum(axis=-1, keepdims=True)
        ctx = np.matmul(att, v).transpose(1, 0, 2).reshape(L, D)
        x = x + (ctx @ out_p[0] + out_p[1])
    else:
        x = x + out_p[1]
    ff = _gelu_np(_layernorm_2d_np(x, *ln2) @ ff1[0] + ff1[1])
    return x + (ff @ ff2[0] + ff2[1])


class FastBeliefNetTransformerV2:
    """Pure-NumPy fast CPU runtime for BeliefNetTransformerV2 (v1.8, meta_arch=8)."""

    def __init__(self, weights_path: str | Path) -> None:
        d = np.load(weights_path)
        self.t_ch = int(d["meta_t_ch"][0])
        self.r_ch = int(d["meta_r_ch"][0])
        self.n_t_layers = int(d["meta_n_t_layers"][0])
        self.n_r_layers = int(d["meta_n_r_layers"][0])
        self.hidden = int(d["meta_hidden"][0])
        self.n_blocks = int(d["meta_n_blocks"][0])
        self.d_ar = int(d["meta_d_ar"][0])
        self.temperature = float(d["meta_temperature"][0]) if "meta_temperature" in d else 1.0

        def prep_conv(name: str) -> tuple[np.ndarray, np.ndarray]:
            w = d[f"{name}.weight"].astype(np.float32)
            return np.ascontiguousarray(w.transpose(2, 1, 0).reshape(-1, w.shape[0])), np.ascontiguousarray(
                d[f"{name}.bias"].astype(np.float32)
            )

        def prep_lin(name: str) -> tuple[np.ndarray, np.ndarray]:
            return np.ascontiguousarray(d[f"{name}.weight"].astype(np.float32).T), np.ascontiguousarray(
                d[f"{name}.bias"].astype(np.float32)
            )

        def prep_ln(name: str) -> tuple[np.ndarray, np.ndarray]:
            return np.ascontiguousarray(d[f"{name}.weight"].astype(np.float32)), np.ascontiguousarray(
                d[f"{name}.bias"].astype(np.float32)
            )

        def prep_self(prefix: str) -> tuple[Any, ...]:
            return (
                prep_ln(f"{prefix}.ln1"),
                prep_lin(f"{prefix}.qkv"),
                prep_lin(f"{prefix}.out_proj"),
                prep_ln(f"{prefix}.ln2"),
                prep_lin(f"{prefix}.ff1"),
                prep_lin(f"{prefix}.ff2"),
            )

        def prep_cross(prefix: str) -> tuple[Any, ...]:
            return (
                prep_ln(f"{prefix}.ln_q"),
                prep_ln(f"{prefix}.ln_kv"),
                prep_lin(f"{prefix}.q_proj"),
                prep_lin(f"{prefix}.kv_proj"),
                prep_lin(f"{prefix}.out_proj"),
            )

        self.t_in = prep_conv("t_in")
        self.t_b1_c1 = prep_conv("t_b1_c1")
        self.t_b1_c2 = prep_conv("t_b1_c2")
        self.t_b2_c1 = prep_conv("t_b2_c1")
        self.t_b2_c2 = prep_conv("t_b2_c2")
        self.t_pos = np.ascontiguousarray(d["t_pos"].astype(np.float32)[0])
        self.t_layers = [prep_self(f"t_layers.{i}") for i in range(self.n_t_layers)]

        self.r_in = prep_conv("r_in")
        self.r_b1_c1 = prep_conv("r_b1_c1")
        self.r_b1_c2 = prep_conv("r_b1_c2")
        self.r_pos = np.ascontiguousarray(d["r_pos"].astype(np.float32)[0])
        self.cross_layers = [prep_cross(f"cross_layers.{i}") for i in range(self.n_r_layers)]
        self.self_layers = [prep_self(f"self_layers.{i}") for i in range(self.n_r_layers)]

        self.r_to_flat = prep_lin("r_to_flat")
        self.r_to_ar = prep_lin("r_to_ar")
        self.fc_in = prep_lin("fc_in")
        self.ln_in = prep_ln("ln_in")
        self.blocks = [
            (
                prep_lin(f"blocks.{i}.fc1"),
                prep_ln(f"blocks.{i}.ln1"),
                prep_lin(f"blocks.{i}.fc2"),
                prep_ln(f"blocks.{i}.ln2"),
            )
            for i in range(self.n_blocks)
        ]
        self.ctx_proj = prep_lin("ctx_proj")
        self.h0_proj = prep_lin("h0_proj")

        w_ih = d["gru.weight_ih"].astype(np.float32).T
        self.w_ih_ctx = np.ascontiguousarray(w_ih[: self.d_ar, :])
        self.w_ih_dyn = np.ascontiguousarray(w_ih[self.d_ar :, :])
        self.w_ih_prevk = np.ascontiguousarray(self.w_ih_dyn[:5, :])
        self.w_ih_num = np.ascontiguousarray(self.w_ih_dyn[5:, :])
        self.b_ih = np.ascontiguousarray(d["gru.bias_ih"].astype(np.float32))
        self.w_hh = np.ascontiguousarray(d["gru.weight_hh"].astype(np.float32).T)
        self.b_hh = np.ascontiguousarray(d["gru.bias_hh"].astype(np.float32))
        self.ar_head = prep_lin("ar_head")
        self._k_slices = [np.arange(u + 1, dtype=np.int32)[None, :] for u in range(5)]
        self._cache_key: tuple[Any, ...] | None = None
        self._cache_val: tuple[np.ndarray, int, np.ndarray, np.ndarray] | None = None

    def encode_state_np(
        self, seq_x40: np.ndarray, rank_x42: np.ndarray, glob_x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        valid_mask = seq_x40[30] > 0.5
        s = np.ascontiguousarray(seq_x40.T, dtype=np.float32)
        ht = np.maximum(0.0, _conv1d_k3_np(s, *self.t_in, dilation=1))
        rt = np.maximum(0.0, _conv1d_k3_np(ht, *self.t_b1_c1, dilation=1))
        ht = np.maximum(0.0, ht + _conv1d_k3_np(rt, *self.t_b1_c2, dilation=1))
        rt = np.maximum(0.0, _conv1d_k3_np(ht, *self.t_b2_c1, dilation=3))
        ht = np.maximum(0.0, ht + _conv1d_k3_np(rt, *self.t_b2_c2, dilation=1))
        hist_seq = ht + self.t_pos
        for t_blk in self.t_layers:
            hist_seq = _run_self_attn_gelu_np(hist_seq, 4, *t_blk, valid_mask=valid_mask)
        t_pool = np.concatenate(
            [hist_seq[0], hist_seq[1], hist_seq[2], hist_seq.mean(axis=0), hist_seq.max(axis=0)], axis=0
        )

        rk = np.ascontiguousarray(rank_x42.T, dtype=np.float32)
        hr = np.maximum(0.0, _conv1d_k3_np(rk, *self.r_in, dilation=1))
        rr = np.maximum(0.0, _conv1d_k3_np(hr, *self.r_b1_c1, dilation=1))
        hr = np.maximum(0.0, hr + _conv1d_k3_np(rr, *self.r_b1_c2, dilation=1))
        hr = hr + self.r_pos

        for cross_blk, self_blk in zip(self.cross_layers, self.self_layers):
            hr = _run_cross_attn_np(hr, hist_seq, valid_mask, 4, *cross_blk)
            hr = _run_self_attn_gelu_np(hr, 4, *self_blk)

        r_flat = _gelu_np(hr @ self.r_to_flat[0] + self.r_to_flat[1]).reshape(-1)
        r_ar_ord = (hr @ self.r_to_ar[0] + self.r_to_ar[1])[::-1]

        x = np.concatenate([r_flat, glob_x, t_pool], axis=0)
        x = _gelu_np(_layernorm_np(x @ self.fc_in[0] + self.fc_in[1], *self.ln_in))
        for (fc1, ln1, fc2, ln2) in self.blocks:
            r = _gelu_np(_layernorm_np(x @ fc1[0] + fc1[1], *ln1))
            x = _gelu_np(x + _layernorm_np(r @ fc2[0] + fc2[1], *ln2))

        step_ctx = (x @ self.ctx_proj[0] + self.ctx_proj[1]).reshape(15, self.d_ar) + r_ar_ord
        h0 = np.tanh(x @ self.h0_proj[0] + self.h0_proj[1])
        return step_ctx, h0

    def sample_worlds_v2_np(
        self,
        canon: dict[str, Any],
        n_samples: int,
        rng: Any,
        temperature: float | None = None,
        extra_rank_bias: np.ndarray | None = None,
        stratified: bool | None = None,
    ) -> tuple[np.ndarray, float]:
        if n_samples <= 0:
            return np.zeros((0, 15), dtype=np.int32), 1.0

        ckey = (
            int(canon["seat"]),
            canon["my_hand"].tobytes(),
            canon["played"].tobytes(),
            canon["bottom"].tobytes(),
            canon["seq32"].tobytes(),
            canon["cards_left"].tobytes(),
        )
        if ckey == self._cache_key and self._cache_val is not None:
            free_pool, need0, ctx_gates, h0 = self._cache_val
        else:
            seq_x40, rank_x42, glob_x, free_pool, need0, _ = build_features_v3_single_np(
                canon["seat"],
                canon["my_hand"],
                canon["played"],
                canon["bottom"],
                canon["seq32"],
                canon["cards_left"],
            )
            step_ctx, h0 = self.encode_state_np(seq_x40, rank_x42, glob_x)
            ctx_gates = step_ctx @ self.w_ih_ctx + self.b_ih
            self._cache_key = ckey
            self._cache_val = (free_pool, need0, ctx_gates, h0)

        total_free = int(free_pool.sum())
        if need0 <= 0:
            return np.zeros((n_samples, 15), dtype=np.int32), 1.0
        if need0 >= total_free:
            return np.repeat(free_pool[None, :], n_samples, axis=0).astype(np.int32), 1.0

        temp = np.float32(self.temperature if temperature is None else temperature)
        use_strat = (
            os.environ.get("DOUDIZHU_BELIEF_STRATIFIED", "0") == "1"
            if stratified is None
            else bool(stratified)
        )

        if isinstance(rng, np.random.Generator):
            np_rng = rng
        elif hasattr(rng, "getrandbits"):
            np_rng = np.random.default_rng(rng.getrandbits(64))
        else:
            np_rng = np.random.default_rng()
        u_draws = np_rng.random((n_samples, 15), dtype=np.float32)

        D = self.d_ar
        h1 = h0.astype(np.float32)  # (D,) shared while all worlds are identical
        h: np.ndarray | None = None
        branched = False
        prev_k_scalar = -1  # -1 means initial all-zero one-hot
        prev_k_vec: np.ndarray | None = None
        dyn_num = np.zeros((n_samples, 8), dtype=np.float32)
        rem_n0 = np.full(n_samples, need0, dtype=np.int32)
        out_std = np.zeros((n_samples, 15), dtype=np.int32)
        log_ratio_sum = np.zeros(n_samples, dtype=np.float64)

        u_ord = free_pool[_AR_ORDER_NP]
        rem_tot_ord = np.cumsum(u_ord[::-1])[::-1]
        rem_after_ord = rem_tot_ord - u_ord
        n_idx = np.arange(n_samples, dtype=np.int32)
        bias_f32 = extra_rank_bias.astype(np.float32) if extra_rank_bias is not None else None
        w_head, b_head = self.ar_head
        strat_level = 0
        strat_group = np.zeros(n_samples, dtype=np.int32)
        w_prevk = self.w_ih_prevk
        w_num = self.w_ih_num

        for i in range(15):
            r = int(AR_ORDER[i])
            u_i = int(u_ord[i])
            ra_i = int(rem_after_ord[i])
            rt_i = int(rem_tot_ord[i])
            if rt_i == 0:
                break

            if not branched:
                # Single-row GRU step shared across all n_samples worlds!
                k_min_s = max(0, need0 - ra_i)
                k_max_s = min(u_i, need0)
                d1 = np.array(
                    [
                        need0 * 0.05,
                        rt_i * 0.025,
                        need0 / float(max(1, rt_i)),
                        u_i * 0.25,
                        k_min_s * 0.25,
                        k_max_s * 0.25,
                        0.0,
                        0.0,
                    ],
                    dtype=np.float32,
                )
                gi1 = ctx_gates[i] + d1 @ w_num
                if prev_k_scalar >= 0:
                    gi1 = gi1 + w_prevk[prev_k_scalar]
                gh1 = h1 @ self.w_hh + self.b_hh
                rz1 = np.clip(gi1[: 2 * D] + gh1[: 2 * D], -18.0, 18.0)
                rz1 = np.float32(1.0) / (np.float32(1.0) + np.exp(-rz1))
                n_g1 = np.tanh(gi1[2 * D :] + rz1[:D] * gh1[2 * D :])
                h1 = (np.float32(1.0) - rz1[D:]) * n_g1 + rz1[D:] * h1

                if u_i == 0:
                    prev_k_scalar = 0
                    continue

                if use_strat and strat_level == 0 and n_samples >= 4:
                    perm = np_rng.permutation(n_samples).astype(np.float32)
                    u_draws[:, i] = (perm + np_rng.random(n_samples, dtype=np.float32)) / np.float32(n_samples)

                if u_i == 1:
                    d01 = (h1 @ w_head[:, :2] + b_head[:2]) * temp
                    if bias_f32 is not None:
                        d01 = d01 + bias_f32[r, :2]
                    diff_d = float(d01[1] - d01[0])
                    if need0 <= 0:
                        p1_s = 0.0
                    elif need0 >= rt_i:
                        p1_s = 1.0
                    else:
                        log_hg_odds = math.log(float(need0) / float(rt_i - need0))
                        p1_s = 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, log_hg_odds + diff_d))))
                    chosen = np.clip((u_draws[:, i] < np.float32(p1_s)).astype(np.int32), k_min_s, k_max_s)
                    if 0 < need0 < rt_i:
                        p1_c = max(1e-7, min(1.0 - 1e-7, p1_s))
                        q1_c = float(need0) / float(rt_i)
                        log_ratio_sum += np.where(chosen == 1, math.log(p1_c / q1_c), math.log((1.0 - p1_c) / (1.0 - q1_c)))
                else:
                    ku = u_i + 1
                    k_arr1 = self._k_slices[u_i][0]
                    delta1 = (h1 @ w_head[:, :ku] + b_head[:ku]) * temp
                    if bias_f32 is not None:
                        delta1 = delta1 + bias_f32[r, :ku]
                    legal1 = (k_arr1 >= k_min_s) & (k_arr1 <= k_max_s)
                    k_safe1 = np.where(legal1, k_arr1, 0)
                    rk_safe1 = np.where(legal1, need0 - k_arr1, 0)
                    log_hg1 = (
                        (_LGAMMA_F32[u_i] - _LGAMMA_F32[k_safe1] - _LGAMMA_F32[u_i - k_safe1])
                        + (_LGAMMA_F32[ra_i] - _LGAMMA_F32[rk_safe1] - _LGAMMA_F32[ra_i - rk_safe1])
                        - (_LGAMMA_F32[rt_i] - _LGAMMA_F32[need0] - _LGAMMA_F32[rt_i - need0])
                    )
                    logits1 = np.where(legal1, log_hg1 + delta1, np.float32(-1e9))
                    m1 = float(np.max(logits1))
                    ex1 = np.where(legal1, np.exp(logits1 - np.float32(m1)), np.float32(0.0))
                    z1 = float(np.sum(ex1))
                    probs1 = ex1 / np.float32(z1)
                    cdf1 = np.cumsum(probs1)
                    cdf1 = np.where(k_arr1 >= k_max_s, np.float32(1.0), cdf1)
                    chosen = np.clip(
                        (u_draws[:, i : i + 1] > cdf1[None, :-1]).sum(axis=1).astype(np.int32),
                        k_min_s,
                        k_max_s,
                    )
                    log_p_c = logits1[chosen] - np.float32(m1) - np.float32(math.log(z1))
                    log_ratio_sum += (log_p_c - log_hg1[chosen]).astype(np.float64)

                out_std[:, r] = chosen
                if i == 0:
                    dyn_num[:, 6] = (chosen > 0).astype(np.float32)
                elif i == 1:
                    dyn_num[:, 7] = (chosen > 0).astype(np.float32)
                if use_strat and strat_level < 2:
                    if strat_level == 0:
                        strat_group = chosen
                    strat_level += 1
                rem_n0 -= chosen
                prev_k_vec = chosen
                h = np.repeat(h1[None, :], n_samples, axis=0)
                branched = True
                continue

            assert h is not None and prev_k_vec is not None
            if use_strat and u_i > 0 and strat_level < 2 and n_samples >= 4:
                for g_val in range(5):
                    idx_g = np.nonzero(strat_group == g_val)[0]
                    m_g = len(idx_g)
                    if m_g >= 2:
                        perm_g = np_rng.permutation(m_g).astype(np.float32)
                        u_draws[idx_g, i] = (
                            perm_g + np_rng.random(m_g, dtype=np.float32)
                        ) / np.float32(m_g)

            k_min_1d = np.maximum(0, rem_n0 - ra_i)
            k_max_1d = np.minimum(u_i, rem_n0)
            dyn_num[:, 0] = rem_n0 * np.float32(0.05)
            dyn_num[:, 1] = np.float32(rt_i * 0.025)
            dyn_num[:, 2] = rem_n0 * np.float32(1.0 / float(max(1, rt_i)))
            dyn_num[:, 3] = np.float32(u_i * 0.25)
            dyn_num[:, 4] = k_min_1d * np.float32(0.25)
            dyn_num[:, 5] = k_max_1d * np.float32(0.25)
            # dyn_num[:, 6] = opp0_has_rj, dyn_num[:, 7] = opp0_has_bj (persistent across steps)

            gi = ctx_gates[i] + w_prevk[prev_k_vec] + dyn_num @ w_num
            gh = h @ self.w_hh + self.b_hh
            rz = gi[:, : 2 * D] + gh[:, : 2 * D]
            np.clip(rz, -18.0, 18.0, out=rz)
            np.negative(rz, out=rz)
            np.exp(rz, out=rz)
            rz += np.float32(1.0)
            np.reciprocal(rz, out=rz)
            n_g = np.tanh(gi[:, 2 * D :] + rz[:, :D] * gh[:, 2 * D :])
            h = (np.float32(1.0) - rz[:, D:]) * n_g + rz[:, D:] * h

            if u_i == 0:
                chosen = np.zeros(n_samples, dtype=np.int32)
            elif u_i == 1:
                d01 = (h @ w_head[:, :2] + b_head[:2]) * temp
                if bias_f32 is not None:
                    d01 = d01 + bias_f32[r, :2]
                diff_d = d01[:, 1] - d01[:, 0]
                rem_f = rem_n0.astype(np.float32)
                opp_f = np.float32(rt_i) - rem_f
                interior = (rem_n0 > 0) & (rem_n0 < rt_i)
                log_hg_odds = np.where(
                    interior, np.log(np.maximum(rem_f, 1.0) / np.maximum(opp_f, 1.0)), np.float32(0.0)
                )
                p1 = 1.0 / (1.0 + np.exp(-np.clip(log_hg_odds + diff_d, -18.0, 18.0)))
                p1 = np.where(rem_n0 <= 0, np.float32(0.0), np.where(rem_n0 >= rt_i, np.float32(1.0), p1))
                chosen = np.clip((u_draws[:, i] < p1).astype(np.int32), k_min_1d, k_max_1d)
                if np.any(interior):
                    p1_i = np.clip(p1[interior], 1e-7, 1.0 - 1e-7)
                    q1_i = rem_f[interior] / np.float32(rt_i)
                    c_i = chosen[interior]
                    log_ratio_sum[interior] += np.where(
                        c_i == 1, np.log(p1_i / q1_i), np.log((1.0 - p1_i) / (1.0 - q1_i))
                    )
            else:
                ku = u_i + 1
                k_arr = self._k_slices[u_i]
                delta = (h @ w_head[:, :ku] + b_head[:ku]) * temp
                if bias_f32 is not None:
                    delta = delta + bias_f32[r, :ku]
                k_min = k_min_1d[:, None]
                k_max = k_max_1d[:, None]
                legal = (k_arr >= k_min) & (k_arr <= k_max)
                rn_col = rem_n0[:, None]
                k_safe = np.where(legal, k_arr, 0)
                rk_safe = np.where(legal, rn_col - k_arr, 0)
                log_hg = (
                    (_LGAMMA_F32[u_i] - _LGAMMA_F32[k_safe] - _LGAMMA_F32[u_i - k_safe])
                    + (_LGAMMA_F32[ra_i] - _LGAMMA_F32[rk_safe] - _LGAMMA_F32[ra_i - rk_safe])
                    - (_LGAMMA_F32[rt_i] - _LGAMMA_F32[rn_col] - _LGAMMA_F32[rt_i - rn_col])
                )
                logits = np.where(legal, log_hg + delta, np.float32(-1e9))
                m = np.max(logits, axis=1, keepdims=True)
                ex = np.where(legal, np.exp(logits - m), np.float32(0.0))
                z_sum = np.sum(ex, axis=1, keepdims=True)
                probs = ex / z_sum
                cdf = np.cumsum(probs, axis=1)
                cdf = np.where(k_arr >= k_max, np.float32(1.0), cdf)
                chosen = np.clip(
                    (u_draws[:, i : i + 1] > cdf[:, :-1]).sum(axis=1).astype(np.int32),
                    k_min_1d,
                    k_max_1d,
                )
                log_p_chosen = logits[n_idx, chosen] - m[:, 0] - np.log(z_sum[:, 0])
                log_ratio_sum += (log_p_chosen - log_hg[n_idx, chosen]).astype(np.float64)

            out_std[:, r] = chosen
            if i == 0:
                dyn_num[:, 6] = (chosen > 0).astype(np.float32)
            elif i == 1:
                dyn_num[:, 7] = (chosen > 0).astype(np.float32)
            if use_strat and u_i > 0 and strat_level < 2:
                if strat_level == 0:
                    strat_group = chosen
                strat_level += 1
            rem_n0 -= chosen
            prev_k_vec = chosen

        kl_est = float(np.mean(log_ratio_sum))
        ess_ratio = float(max(1e-4, min(1.0, math.exp(-max(0.0, kl_est)))))
        return out_std, ess_ratio
