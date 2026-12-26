"""BeliefNetARV4 (v1.5): 15x32 Rank-to-History Cross-Attention + 15x15 Rank Self-Attention + AR GRU.

Eliminates the temporal global-pooling bottleneck: each of the 15 ordered card ranks
(`3..A, 2, BJ, RJ`) directly attends to all valid recent plies in `seq32` (masked to
non-padding steps `is_valid > 0`) via 4-head cross-attention before 4-head rank
self-attention and high-to-low autoregressive GRU decoding.

Weight footprint: ~1.48M params (~2.65 MB compressed fp16, <3 MB).
Extra CPU latency for 15x32 cross-attention: <0.08 ms on 1 CPU thread.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from doudizhu_ai.belief_ar import AR_ORDER, _AR_ORDER_NP, _LGAMMA_NP, _NEG_INF, _log_comb_torch
from doudizhu_ai.belief_ar_v2 import SEQ_IN_CHANNELS_V2, _LGAMMA_F32
from doudizhu_ai.belief_ar_v3 import (
    RANK_IN_CHANNELS_V3,
    RankSelfAttentionBlock,
    _layernorm_2d_np,
    build_features_v3_single_np,
)
from doudizhu_ai.belief_net import GLOBAL_FEATURES_DIM, _conv1d_k3_np, _layernorm_np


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


class BeliefNetARV4(nn.Module):
    """Temporal Dilated Conv + 15x32 Rank-to-History Cross-Attn + 15x15 Rank Self-Attn + AR GRU."""

    def __init__(
        self,
        t_ch: int = 72,
        r_ch: int = 64,
        hidden: int = 352,
        n_blocks: int = 3,
        d_ar: int = 48,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.t_ch = t_ch
        self.r_ch = r_ch
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.d_ar = d_ar

        # 1. Temporal stream over (B, 40, 32)
        self.t_in = nn.Conv1d(SEQ_IN_CHANNELS_V2, t_ch, kernel_size=3, padding=1)
        self.t_b1_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b1_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b2_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=3, dilation=3)
        self.t_b2_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_pos = nn.Parameter(torch.randn(1, 32, t_ch) * 0.02)

        # 2. Rank stream + 15x32 Cross-Attention to History + 15x15 Self-Attention
        self.r_in = nn.Conv1d(RANK_IN_CHANNELS_V3, r_ch, kernel_size=3, padding=1)
        self.r_b1_c1 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_b1_c2 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_pos = nn.Parameter(torch.randn(1, 15, r_ch) * 0.02)
        self.r_cross = RankHistoryCrossAttentionBlock(d_model=r_ch, d_kv_in=t_ch, n_heads=4, dropout=dropout)
        self.r_attn = RankSelfAttentionBlock(d_model=r_ch, n_heads=4, dropout=dropout)

        self.r_to_flat = nn.Linear(r_ch, 24)
        self.r_to_ar = nn.Linear(r_ch, d_ar)

        # 3. Global fusion ResMLP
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

        # 4. AR step context + GRU decoder
        self.ctx_proj = nn.Linear(hidden, 15 * d_ar)
        self.h0_proj = nn.Linear(hidden, d_ar)
        self.gru = nn.GRUCell(d_ar + 9, d_ar)
        self.ar_head = nn.Linear(d_ar, 5)
        nn.init.zeros_(self.ar_head.bias)
        nn.init.normal_(self.ar_head.weight, mean=0.0, std=0.01)

    def encode_state(
        self, seq_x: torch.Tensor, rank_x: torch.Tensor, glob_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ht = F.relu(self.t_in(seq_x))
        rt = F.relu(self.t_b1_c1(ht))
        ht = F.relu(ht + self.t_b1_c2(rt))
        rt = F.relu(self.t_b2_c1(ht))
        ht = F.relu(ht + self.t_b2_c2(rt))
        t_pool = torch.cat(
            [ht[:, :, 0], ht[:, :, 1], ht[:, :, 2], ht.mean(dim=-1), ht.amax(dim=-1)], dim=-1
        )
        hist_seq = ht.transpose(1, 2) + self.t_pos  # (B, 32, t_ch)
        valid_mask = seq_x[:, 30, :] > 0.5          # (B, 32) bool

        hr = F.relu(self.r_in(rank_x))
        rr = F.relu(self.r_b1_c1(hr))
        hr = F.relu(hr + self.r_b1_c2(rr))
        hr_seq = hr.transpose(1, 2) + self.r_pos    # (B, 15, r_ch)
        hr_seq = self.r_cross(hr_seq, hist_seq, valid_mask)
        hr_seq = self.r_attn(hr_seq)

        r_flat = F.relu(self.r_to_flat(hr_seq)).reshape(seq_x.shape[0], -1)
        r_ar_ord = torch.flip(self.r_to_ar(hr_seq), dims=[1])

        x = torch.cat([r_flat, glob_x, t_pool], dim=-1)
        x = F.relu(self.ln_in(self.fc_in(x)))
        for blk in self.blocks:
            r = F.relu(blk["ln1"](blk["fc1"](x)))
            r = self.drop(r)
            x = F.relu(x + blk["ln2"](blk["fc2"](r)))

        step_ctx = self.ctx_proj(x).view(-1, 15, self.d_ar) + r_ar_ord
        h0 = torch.tanh(self.h0_proj(x))
        return step_ctx, h0

    def forward_teacher_forced(
        self,
        seq_x: torch.Tensor,
        rank_x: torch.Tensor,
        glob_x: torch.Tensor,
        free_pool: torch.Tensor,
        target_k0: torch.Tensor,
        need0: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = seq_x.device
        B = seq_x.shape[0]
        lgamma_tab = torch.tensor(_LGAMMA_NP, device=dev, dtype=torch.float32)
        k_grid = torch.arange(5, device=dev, dtype=torch.long).view(1, 5)

        step_ctx, h = self.encode_state(seq_x, rank_x, glob_x)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            step_ctx = step_ctx.float()
            h = h.float()

            order = torch.tensor(AR_ORDER, device=dev, dtype=torch.long)
            u_ord = free_pool[:, order]
            k_ord = target_k0[:, order]
            rev_cs = torch.cumsum(torch.flip(u_ord, dims=[1]), dim=1)
            rem_tot_all = torch.flip(rev_cs, dims=[1])
            rem_after_all = rem_tot_all - u_ord

            rem_n0 = need0.clone()
            prev_k_oh = torch.zeros((B, 5), device=dev, dtype=torch.float32)
            total_nll = torch.zeros(B, device=dev, dtype=torch.float32)
            deltas_list: list[torch.Tensor] = []
            step0_probs = torch.zeros((B, 5), device=dev, dtype=torch.float32)

            for i in range(15):
                u_i = u_ord[:, i]
                ra_i = rem_after_all[:, i]
                rt_i = rem_tot_all[:, i]
                dyn = torch.stack(
                    [
                        rem_n0.float() / 20.0,
                        rt_i.float() / 40.0,
                        rem_n0.float() / torch.clamp(rt_i, min=1).float(),
                        u_i.float() / 4.0,
                    ],
                    dim=1,
                )
                z_i = torch.cat([step_ctx[:, i, :], prev_k_oh, dyn], dim=1)
                h = self.gru(z_i, h)
                delta_i = self.ar_head(h).float()
                deltas_list.append(delta_i)

                k_min = torch.clamp(rem_n0 - ra_i, min=0).unsqueeze(1)
                k_max = torch.minimum(u_i, rem_n0).unsqueeze(1)
                legal = (k_grid >= k_min) & (k_grid <= k_max)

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

                rem_n0 = torch.clamp(rem_n0 - gt_i, min=0)
                prev_k_oh = F.one_hot(gt_i, num_classes=5).float()

            delta_all = torch.stack(deltas_list, dim=1)
        return total_nll, delta_all, step0_probs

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

        step_ctx, h0 = self.encode_state(seq_x, rank_x, glob_x)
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
            out_ord = torch.zeros((BK, 15), device=dev, dtype=torch.long)

            for i in range(15):
                u_i = u_ord[:, i]
                ra_i = rem_after_all[:, i]
                rt_i = rem_tot_all[:, i]
                dyn = torch.stack(
                    [
                        rem_n0.float() / 20.0,
                        rt_i.float() / 40.0,
                        rem_n0.float() / torch.clamp(rt_i, min=1).float(),
                        u_i.float() / 4.0,
                    ],
                    dim=1,
                )
                z_i = torch.cat([step_ctx[:, i, :], prev_k_oh, dyn], dim=1)
                h = self.gru(z_i, h)
                delta_i = self.ar_head(h).float()

                k_min = torch.clamp(rem_n0 - ra_i, min=0).unsqueeze(1)
                k_max = torch.minimum(u_i, rem_n0).unsqueeze(1)
                legal = (k_grid >= k_min) & (k_grid <= k_max)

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
                rem_n0 = torch.clamp(rem_n0 - chosen, min=0)
                prev_k_oh = F.one_hot(chosen, num_classes=5).float()

        return torch.flip(out_ord, dims=[1]).view(B, K, 15)

    def export_numpy_weights(self, path: str | Path, fp16: bool = True, temperature: float = 1.0) -> None:
        dtype = np.float16 if fp16 else np.float32
        sd = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        arrays: dict[str, np.ndarray] = {
            "meta_arch": np.array([6], dtype=np.int32),  # 6 = BeliefNetARV4
            "meta_t_ch": np.array([self.t_ch], dtype=np.int32),
            "meta_r_ch": np.array([self.r_ch], dtype=np.int32),
            "meta_hidden": np.array([self.hidden], dtype=np.int32),
            "meta_n_blocks": np.array([self.n_blocks], dtype=np.int32),
            "meta_d_ar": np.array([self.d_ar], dtype=np.int32),
            "meta_temperature": np.array([temperature], dtype=np.float32),
        }
        for k, v in sd.items():
            arrays[k] = v.astype(dtype) if v.ndim >= 2 else v.astype(np.float32)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)


class FastBeliefNetARV4:
    """Pure-NumPy fast CPU runtime for BeliefNetARV4 (meta_arch=6)."""

    def __init__(self, weights_path: str | Path) -> None:
        d = np.load(weights_path)
        self.t_ch = int(d["meta_t_ch"][0])
        self.r_ch = int(d["meta_r_ch"][0])
        self.hidden = int(d["meta_hidden"][0])
        self.n_blocks = int(d["meta_n_blocks"][0])
        self.d_ar = int(d["meta_d_ar"][0])
        self.temperature = float(d["meta_temperature"][0]) if "meta_temperature" in d else 1.0
        self.n_heads = 4
        self.d_head = self.r_ch // self.n_heads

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

        self.t_in = prep_conv("t_in")
        self.t_b1_c1 = prep_conv("t_b1_c1")
        self.t_b1_c2 = prep_conv("t_b1_c2")
        self.t_b2_c1 = prep_conv("t_b2_c1")
        self.t_b2_c2 = prep_conv("t_b2_c2")
        self.t_pos = np.ascontiguousarray(d["t_pos"].astype(np.float32)[0])  # (32, t_ch)

        self.r_in = prep_conv("r_in")
        self.r_b1_c1 = prep_conv("r_b1_c1")
        self.r_b1_c2 = prep_conv("r_b1_c2")
        self.r_pos = np.ascontiguousarray(d["r_pos"].astype(np.float32)[0])  # (15, r_ch)

        self.c_ln_q = prep_ln("r_cross.ln_q")
        self.c_ln_kv = prep_ln("r_cross.ln_kv")
        self.c_q = prep_lin("r_cross.q_proj")
        self.c_kv = prep_lin("r_cross.kv_proj")
        self.c_out = prep_lin("r_cross.out_proj")

        self.a_ln1 = prep_ln("r_attn.ln1")
        self.a_qkv = prep_lin("r_attn.qkv")
        self.a_out = prep_lin("r_attn.out_proj")
        self.a_ln2 = prep_ln("r_attn.ln2")
        self.a_ff1 = prep_lin("r_attn.ff1")
        self.a_ff2 = prep_lin("r_attn.ff2")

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
        self.b_ih = np.ascontiguousarray(d["gru.bias_ih"].astype(np.float32))
        self.w_hh = np.ascontiguousarray(d["gru.weight_hh"].astype(np.float32).T)
        self.b_hh = np.ascontiguousarray(d["gru.bias_hh"].astype(np.float32))
        self.ar_head = prep_lin("ar_head")
        self._k_slices = [np.arange(u + 1, dtype=np.int32)[None, :] for u in range(5)]

    def encode_state_np(
        self, seq_x40: np.ndarray, rank_x42: np.ndarray, glob_x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        s = np.ascontiguousarray(seq_x40.T, dtype=np.float32)  # (32, 40)
        ht = np.maximum(0.0, _conv1d_k3_np(s, *self.t_in, dilation=1))
        rt = np.maximum(0.0, _conv1d_k3_np(ht, *self.t_b1_c1, dilation=1))
        ht = np.maximum(0.0, ht + _conv1d_k3_np(rt, *self.t_b1_c2, dilation=1))
        rt = np.maximum(0.0, _conv1d_k3_np(ht, *self.t_b2_c1, dilation=3))
        ht = np.maximum(0.0, ht + _conv1d_k3_np(rt, *self.t_b2_c2, dilation=1))
        t_pool = np.concatenate([ht[0], ht[1], ht[2], ht.mean(axis=0), ht.max(axis=0)], axis=0)

        rk = np.ascontiguousarray(rank_x42.T, dtype=np.float32)  # (15, 42)
        hr = np.maximum(0.0, _conv1d_k3_np(rk, *self.r_in, dilation=1))
        rr = np.maximum(0.0, _conv1d_k3_np(hr, *self.r_b1_c1, dilation=1))
        hr = np.maximum(0.0, hr + _conv1d_k3_np(rr, *self.r_b1_c2, dilation=1))
        hr = hr + self.r_pos

        # 15x32 4-Head Cross-Attention: ranks attend directly to valid history steps
        valid_mask = seq_x40[30] > 0.5  # (32,) bool
        if np.any(valid_mask):
            hist_seq = ht + self.t_pos  # (32, t_ch)
            q_in = _layernorm_2d_np(hr, *self.c_ln_q)
            kv_in = _layernorm_2d_np(hist_seq, *self.c_ln_kv)
            qc = (q_in @ self.c_q[0] + self.c_q[1]).reshape(15, self.n_heads, self.d_head).transpose(1, 0, 2)
            kvc = (kv_in @ self.c_kv[0] + self.c_kv[1]).reshape(32, 2, self.n_heads, self.d_head)
            kc = kvc[:, 0].transpose(1, 0, 2)  # (H, 32, Dh)
            vc = kvc[:, 1].transpose(1, 0, 2)
            sc = np.matmul(qc, kc.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(float(self.d_head)))
            sc = np.where(valid_mask[None, None, :], sc, np.float32(-1e4))
            sc -= sc.max(axis=-1, keepdims=True)
            ac = np.exp(sc)
            ac /= ac.sum(axis=-1, keepdims=True)
            ctxc = np.matmul(ac, vc).transpose(1, 0, 2).reshape(15, self.r_ch)
            hr = hr + (ctxc @ self.c_out[0] + self.c_out[1])
        else:
            hr = hr + self.c_out[1]

        # 15x15 4-Head Rank Self-Attention
        h_ln = _layernorm_2d_np(hr, *self.a_ln1)
        qkv = (h_ln @ self.a_qkv[0] + self.a_qkv[1]).reshape(15, 3, self.n_heads, self.d_head)
        q = qkv[:, 0].transpose(1, 0, 2)
        k = qkv[:, 1].transpose(1, 0, 2)
        v = qkv[:, 2].transpose(1, 0, 2)
        scores = np.matmul(q, k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(float(self.d_head)))
        scores -= scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn /= attn.sum(axis=-1, keepdims=True)
        ctx = np.matmul(attn, v).transpose(1, 0, 2).reshape(15, self.r_ch)
        hr = hr + (ctx @ self.a_out[0] + self.a_out[1])
        ff_h = np.maximum(0.0, _layernorm_2d_np(hr, *self.a_ln2) @ self.a_ff1[0] + self.a_ff1[1])
        hr = hr + (ff_h @ self.a_ff2[0] + self.a_ff2[1])

        r_flat = np.maximum(0.0, hr @ self.r_to_flat[0] + self.r_to_flat[1]).reshape(-1)
        r_ar_ord = (hr @ self.r_to_ar[0] + self.r_to_ar[1])[::-1]

        x = np.concatenate([r_flat, glob_x, t_pool], axis=0)
        x = np.maximum(0.0, _layernorm_np(x @ self.fc_in[0] + self.fc_in[1], *self.ln_in))
        for (fc1, ln1, fc2, ln2) in self.blocks:
            r = np.maximum(0.0, _layernorm_np(x @ fc1[0] + fc1[1], *ln1))
            x = np.maximum(0.0, x + _layernorm_np(r @ fc2[0] + fc2[1], *ln2))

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
    ) -> tuple[np.ndarray, float]:
        seq_x40, rank_x42, glob_x, free_pool, need0, _ = build_features_v3_single_np(
            canon["seat"],
            canon["my_hand"],
            canon["played"],
            canon["bottom"],
            canon["seq32"],
            canon["cards_left"],
        )
        if n_samples <= 0:
            return np.zeros((0, 15), dtype=np.int32), 1.0
        total_free = int(free_pool.sum())
        if need0 <= 0:
            return np.zeros((n_samples, 15), dtype=np.int32), 1.0
        if need0 >= total_free:
            return np.repeat(free_pool[None, :], n_samples, axis=0).astype(np.int32), 1.0

        temp = np.float32(self.temperature if temperature is None else temperature)
        step_ctx, h0 = self.encode_state_np(seq_x40, rank_x42, glob_x)
        ctx_gates = step_ctx @ self.w_ih_ctx + self.b_ih

        if isinstance(rng, np.random.Generator):
            u_draws = rng.random((n_samples, 15), dtype=np.float32)
        elif hasattr(rng, "getrandbits"):
            u_draws = np.random.default_rng(rng.getrandbits(64)).random((n_samples, 15), dtype=np.float32)
        else:
            u_draws = np.random.default_rng().random((n_samples, 15), dtype=np.float32)

        D = self.d_ar
        h = np.repeat(h0[None, :], n_samples, axis=0).astype(np.float32)
        dyn = np.zeros((n_samples, 9), dtype=np.float32)
        rem_n0 = np.full(n_samples, need0, dtype=np.int32)
        out_std = np.zeros((n_samples, 15), dtype=np.int32)
        log_ratio_sum = np.zeros(n_samples, dtype=np.float64)

        u_ord = free_pool[_AR_ORDER_NP]
        rem_tot_ord = np.cumsum(u_ord[::-1])[::-1]
        rem_after_ord = rem_tot_ord - u_ord
        n_idx = np.arange(n_samples, dtype=np.int32)
        bias_f32 = extra_rank_bias.astype(np.float32) if extra_rank_bias is not None else None
        w_head, b_head = self.ar_head

        for i in range(15):
            r = int(AR_ORDER[i])
            u_i = int(u_ord[i])
            ra_i = int(rem_after_ord[i])
            rt_i = int(rem_tot_ord[i])

            dyn[:, 5] = rem_n0 * np.float32(0.05)
            dyn[:, 6] = np.float32(rt_i * 0.025)
            dyn[:, 7] = rem_n0 * np.float32(1.0 / float(max(1, rt_i)))
            dyn[:, 8] = np.float32(u_i * 0.25)

            gi = ctx_gates[i] + dyn @ self.w_ih_dyn
            gh = h @ self.w_hh + self.b_hh
            rz = gi[:, : 2 * D] + gh[:, : 2 * D]
            np.clip(rz, -18.0, 18.0, out=rz)
            rz = 1.0 / (1.0 + np.exp(-rz))
            n_g = np.tanh(gi[:, 2 * D :] + rz[:, :D] * gh[:, 2 * D :])
            h = (1.0 - rz[:, D:]) * n_g + rz[:, D:] * h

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
                chosen = np.clip(
                    (u_draws[:, i] < p1).astype(np.int32), np.maximum(0, rem_n0 - ra_i), np.minimum(1, rem_n0)
                )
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
                k_min = np.maximum(0, rem_n0 - ra_i)[:, None]
                k_max = np.minimum(u_i, rem_n0)[:, None]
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
                    k_min[:, 0],
                    k_max[:, 0],
                )
                log_p_chosen = logits[n_idx, chosen] - m[:, 0] - np.log(z_sum[:, 0])
                log_ratio_sum += (log_p_chosen - log_hg[n_idx, chosen]).astype(np.float64)

            out_std[:, r] = chosen
            rem_n0 -= chosen
            dyn[:, :5] = 0.0
            dyn[n_idx, chosen] = 1.0

        kl_est = float(np.mean(log_ratio_sum))
        ess_ratio = float(max(1e-4, min(1.0, math.exp(-max(0.0, kl_est)))))
        return out_std, ess_ratio
