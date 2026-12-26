"""BeliefNetV2DP (v1.2-dp): Urgency + Rank-Axis 1D ResNet + Exact Constrained DP Sampler.

Combines the proven end-to-end winner architecture (Exact Constrained DP with zero
autoregressive exposure bias and highest PIMC world throughput) with the v1.2 feature &
backbone upgrades:
  1. Per-step reconstructed card-count urgency channels in seq_x (40 channels, dilation=3).
  2. Dedicated Rank-Axis 1D ResNet over the 15 ordered ranks (3..A, 2, BJ, RJ).
  3. Direct rank-embedding residual skip into the (15, 5) per-rank delta_logits head!
  4. Trained with exact differentiable constrained DP joint NLL on 4.1M+ mixed-pool samples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from doudizhu_ai.belief_ar_v2 import (
    RANK_IN_CHANNELS,
    SEQ_IN_CHANNELS_V2,
    build_features_v2_single_np,
)
from doudizhu_ai.belief_net import (
    GLOBAL_FEATURES_DIM,
    _conv1d_k3_np,
    _layernorm_np,
)


class BeliefNetV2DP(nn.Module):
    """Urgency-Aware Temporal Conv1d + Rank-Axis 1D ResNet + Global ResMLP -> Exact-DP (15, 5)."""

    def __init__(
        self,
        t_ch: int = 80,
        r_ch: int = 48,
        hidden: int = 384,
        n_blocks: int = 3,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.t_ch = t_ch
        self.r_ch = r_ch
        self.hidden = hidden
        self.n_blocks = n_blocks

        # 1. Temporal stream over (B, 40, 32)
        self.t_in = nn.Conv1d(SEQ_IN_CHANNELS_V2, t_ch, kernel_size=3, padding=1)
        self.t_b1_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b1_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)
        self.t_b2_c1 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=3, dilation=3)
        self.t_b2_c2 = nn.Conv1d(t_ch, t_ch, kernel_size=3, padding=1)

        # 2. Rank-axis 1D ResNet over (B, 30, 15)
        self.r_in = nn.Conv1d(RANK_IN_CHANNELS, r_ch, kernel_size=3, padding=1)
        self.r_b1_c1 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_b1_c2 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_b2_c1 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_b2_c2 = nn.Conv1d(r_ch, r_ch, kernel_size=3, padding=1)
        self.r_to_flat = nn.Conv1d(r_ch, 24, kernel_size=1)
        self.r_head = nn.Conv1d(r_ch, 5, kernel_size=1)

        # 3. Global fusion ResMLP
        in_dim = 15 * 24 + GLOBAL_FEATURES_DIM + 5 * t_ch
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

        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.r_head.bias)
        nn.init.normal_(self.r_head.weight, mean=0.0, std=0.01)

    def forward(
        self, seq_x: torch.Tensor, rank_x: torch.Tensor, glob_x: torch.Tensor
    ) -> torch.Tensor:
        ht = F.relu(self.t_in(seq_x))
        rt = F.relu(self.t_b1_c1(ht))
        ht = F.relu(ht + self.t_b1_c2(rt))
        rt = F.relu(self.t_b2_c1(ht))
        ht = F.relu(ht + self.t_b2_c2(rt))
        t_pool = torch.cat(
            [ht[:, :, 0], ht[:, :, 1], ht[:, :, 2], ht.mean(dim=-1), ht.amax(dim=-1)], dim=-1
        )

        hr = F.relu(self.r_in(rank_x))
        rr = F.relu(self.r_b1_c1(hr))
        hr = F.relu(hr + self.r_b1_c2(rr))
        rr = F.relu(self.r_b2_c1(hr))
        hr = F.relu(hr + self.r_b2_c2(rr))

        r_flat = F.relu(self.r_to_flat(hr)).reshape(seq_x.shape[0], -1)
        r_skip_logits = self.r_head(hr).transpose(1, 2)  # (B, 15, 5)

        x = torch.cat([r_flat, glob_x, t_pool], dim=-1)
        x = F.relu(self.ln_in(self.fc_in(x)))
        for blk in self.blocks:
            r = F.relu(blk["ln1"](blk["fc1"](x)))
            r = self.drop(r)
            x = F.relu(x + blk["ln2"](blk["fc2"](r)))
        return self.head(x).view(-1, 15, 5) + r_skip_logits

    def export_numpy_weights(self, path: str | Path, fp16: bool = True, temperature: float = 1.0) -> None:
        dtype = np.float16 if fp16 else np.float32
        sd = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        arrays: dict[str, np.ndarray] = {
            "meta_arch": np.array([4], dtype=np.int32),  # 4 = BeliefNetV2DP
            "meta_t_ch": np.array([self.t_ch], dtype=np.int32),
            "meta_r_ch": np.array([self.r_ch], dtype=np.int32),
            "meta_hidden": np.array([self.hidden], dtype=np.int32),
            "meta_n_blocks": np.array([self.n_blocks], dtype=np.int32),
            "meta_temperature": np.array([temperature], dtype=np.float32),
        }
        for k, v in sd.items():
            arrays[k] = v.astype(dtype) if v.ndim >= 2 else v.astype(np.float32)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)


class FastBeliefNetV2DP:
    """Pure-NumPy single-state evaluator for `BeliefNetV2DP` (~0.5 ms on 1 CPU thread)."""

    def __init__(self, weights_path: str | Path) -> None:
        d = np.load(weights_path)
        self.t_ch = int(d["meta_t_ch"][0])
        self.r_ch = int(d["meta_r_ch"][0])
        self.hidden = int(d["meta_hidden"][0])
        self.n_blocks = int(d["meta_n_blocks"][0])
        self.temperature = float(d["meta_temperature"][0]) if "meta_temperature" in d else 1.0

        def prep_conv(name: str) -> tuple[np.ndarray, np.ndarray]:
            w = d[f"{name}.weight"].astype(np.float32)
            w_2d = np.ascontiguousarray(w.transpose(2, 1, 0).reshape(-1, w.shape[0]))
            b = np.ascontiguousarray(d[f"{name}.bias"].astype(np.float32))
            return w_2d, b

        def prep_conv1x1(name: str) -> tuple[np.ndarray, np.ndarray]:
            w = d[f"{name}.weight"].astype(np.float32)[:, :, 0]
            return np.ascontiguousarray(w.T), np.ascontiguousarray(d[f"{name}.bias"].astype(np.float32))

        def prep_lin(name: str) -> tuple[np.ndarray, np.ndarray]:
            return (
                np.ascontiguousarray(d[f"{name}.weight"].astype(np.float32).T),
                np.ascontiguousarray(d[f"{name}.bias"].astype(np.float32)),
            )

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

        self.r_in = prep_conv("r_in")
        self.r_b1_c1 = prep_conv("r_b1_c1")
        self.r_b1_c2 = prep_conv("r_b1_c2")
        self.r_b2_c1 = prep_conv("r_b2_c1")
        self.r_b2_c2 = prep_conv("r_b2_c2")
        self.r_to_flat = prep_conv1x1("r_to_flat")
        self.r_head = prep_conv1x1("r_head")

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
        self.head = prep_lin("head")

    def predict_delta_logits_v2(self, canon: dict[str, Any]) -> np.ndarray:
        seq_x40, rank_x, glob_x, _, _, _ = build_features_v2_single_np(
            canon["seat"],
            canon["my_hand"],
            canon["played"],
            canon["bottom"],
            canon["seq32"],
            canon["cards_left"],
        )
        s = np.ascontiguousarray(seq_x40.T, dtype=np.float32)
        ht = np.maximum(0.0, _conv1d_k3_np(s, *self.t_in, dilation=1))
        rt = np.maximum(0.0, _conv1d_k3_np(ht, *self.t_b1_c1, dilation=1))
        ht = np.maximum(0.0, ht + _conv1d_k3_np(rt, *self.t_b1_c2, dilation=1))
        rt = np.maximum(0.0, _conv1d_k3_np(ht, *self.t_b2_c1, dilation=3))
        ht = np.maximum(0.0, ht + _conv1d_k3_np(rt, *self.t_b2_c2, dilation=1))
        t_pool = np.concatenate([ht[0], ht[1], ht[2], ht.mean(axis=0), ht.max(axis=0)], axis=0)

        rk = np.ascontiguousarray(rank_x.T, dtype=np.float32)
        hr = np.maximum(0.0, _conv1d_k3_np(rk, *self.r_in, dilation=1))
        rr = np.maximum(0.0, _conv1d_k3_np(hr, *self.r_b1_c1, dilation=1))
        hr = np.maximum(0.0, hr + _conv1d_k3_np(rr, *self.r_b1_c2, dilation=1))
        rr = np.maximum(0.0, _conv1d_k3_np(hr, *self.r_b2_c1, dilation=1))
        hr = np.maximum(0.0, hr + _conv1d_k3_np(rr, *self.r_b2_c2, dilation=1))

        r_flat = np.maximum(0.0, hr @ self.r_to_flat[0] + self.r_to_flat[1]).T.reshape(-1)
        r_skip_logits = hr @ self.r_head[0] + self.r_head[1]  # (15, 5)

        x = np.concatenate([r_flat, glob_x, t_pool], axis=0)
        x = np.maximum(0.0, _layernorm_np(x @ self.fc_in[0] + self.fc_in[1], *self.ln_in))
        for (fc1, ln1, fc2, ln2) in self.blocks:
            r = np.maximum(0.0, _layernorm_np(x @ fc1[0] + fc1[1], *ln1))
            x = np.maximum(0.0, x + _layernorm_np(r @ fc2[0] + fc2[1], *ln2))
        return (x @ self.head[0] + self.head[1]).reshape(15, 5) + r_skip_logits
