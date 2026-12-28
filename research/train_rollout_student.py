#!/usr/bin/env python3
"""Train seat-specific Rollout Student networks distilled from DouZero_ResNet on V100 GPU.

Reads `distill_shard_*.npz` from `--data-dir`, holds out the last `--val-shards` shards
as strict validation, encodes compact uint8 game states directly on GPU for high throughput,
and optimizes combined sharp+broad listwise soft-target KL divergence + value MSE.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.shards import record_split

from doudizhu_ai.rollout_student import (
    STUDENT_ACTION_DIM,
    STUDENT_GLOBAL_DIM,
    STUDENT_GLOBAL_DIM_BOTTOM,
    STUDENT_RANK_CHANNELS,
    STUDENT_RANK_CHANNELS_BOTTOM,
    RolloutStudentNet,
)

SEATS = ("landlord", "landlord_down", "landlord_up")
_DECK_COUNTS_LIST = [4] * 13 + [1, 1]


class SeatDistillDataset:
    """In-RAM compact uint8 storage for one seat's distillation states + variable-length actions."""

    def __init__(self, shard_paths: list[str], seat_id: int, use_bottom: bool = False) -> None:
        hands, playeds, lasts, last_bys, seq15s, lefts, bombss = [], [], [], [], [], [], []
        bottoms = []
        act_chunks, score_chunks, count_chunks = [], [], []
        self.use_bottom = use_bottom

        for path in shard_paths:
            d = np.load(path)
            mask = d["seat"] == seat_id
            idx = np.nonzero(mask)[0]
            if len(idx) == 0:
                continue
            hands.append(d["hand"][idx])
            playeds.append(d["played"][idx])
            if use_bottom:
                if "bottom" not in d:
                    raise RuntimeError(f"Shard {path} missing 'bottom' required for --use-bottom")
                bottoms.append(d["bottom"][idx])
            lasts.append(d["last"][idx])
            last_bys.append(d["last_by"][idx])
            seq15s.append(d["seq15"][idx])
            lefts.append(d["cards_left"][idx])
            bombss.append(d["bombs"][idx])

            offsets = d["offsets"]
            actions = d["actions"]
            scores = d["scores"]
            starts = offsets[idx]
            ends = offsets[idx + 1]
            counts = (ends - starts).astype(np.int32)
            count_chunks.append(counts)
            total_m = int(counts.sum())
            a_buf = np.empty((total_m, 15), dtype=np.uint8)
            s_buf = np.empty((total_m,), dtype=np.float32)
            pos = 0
            for st, en in zip(starts, ends):
                ln = int(en - st)
                a_buf[pos : pos + ln] = actions[st:en]
                s_buf[pos : pos + ln] = scores[st:en]
                pos += ln
            act_chunks.append(a_buf)
            score_chunks.append(s_buf)

        self.hand = np.concatenate(hands, axis=0)
        self.played = np.concatenate(playeds, axis=0)
        self.bottom = np.concatenate(bottoms, axis=0) if use_bottom else None
        self.last = np.concatenate(lasts, axis=0)
        self.last_by = np.concatenate(last_bys, axis=0)
        self.seq15 = np.concatenate(seq15s, axis=0)
        self.cards_left = np.concatenate(lefts, axis=0)
        self.bombs = np.concatenate(bombss, axis=0)
        self.counts = np.concatenate(count_chunks, axis=0)
        self.offsets = np.zeros(len(self.counts) + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum(self.counts, dtype=np.int64)
        self.actions = np.concatenate(act_chunks, axis=0)
        self.scores = np.concatenate(score_chunks, axis=0)
        self.n_states = len(self.counts)
        self.n_actions = len(self.scores)


class GpuEncoder:
    """Bit-exact PyTorch GPU encoder matching `encode_student_state_counts` and `encode_student_actions_counts`."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.deck = torch.tensor(_DECK_COUNTS_LIST, dtype=torch.int16, device=device)
        self.therm = torch.tensor(
            [[c > j for j in range(4)] for c in range(5)], dtype=torch.float32, device=device
        )

    def _encode_cards54(self, counts: torch.Tensor) -> torch.Tensor:
        # counts: (..., 15) long/int16
        c_long = counts.long()
        shape = c_long.shape[:-1]
        out = torch.empty(shape + (54,), dtype=torch.float32, device=self.device)
        out[..., :52] = self.therm[c_long[..., :13]].reshape(shape + (52,))
        out[..., 52:] = counts[..., 13:].float()
        return out

    def _one_hot(self, n: torch.Tensor, size: int) -> torch.Tensor:
        b = n.shape[0]
        out = torch.zeros((b, size), dtype=torch.float32, device=self.device)
        valid = (n >= 1) & (n <= size)
        rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if rows.numel() > 0:
            out[rows, n[rows].long() - 1] = 1.0
        return out

    def encode_batch(
        self,
        hand: torch.Tensor,
        played: torch.Tensor,
        last: torch.Tensor,
        last_by: torch.Tensor,
        seq15: torch.Tensor,
        cards_left: torch.Tensor,
        bombs: torch.Tensor,
        moves: torch.Tensor,
        owner: torch.Tensor,
        bottom: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = hand.shape[0]
        hand_i = hand.to(torch.int16)
        played_i = played.to(torch.int16)
        last_i = last.to(torch.int16)
        last_by_i = last_by.to(torch.int16)
        seq15_i = seq15.to(torch.int16)
        left_i = cards_left.to(torch.int16)
        bombs_i = bombs.to(torch.int16)
        moves_i = moves.to(torch.int16)

        other_i = torch.clamp(self.deck - hand_i - played_i.sum(dim=1), 0, 4)

        core = torch.cat(
            [
                hand_i.unsqueeze(1),
                other_i.unsqueeze(1),
                played_i,
                last_i.unsqueeze(1),
                last_by_i,
            ],
            dim=1,
        )  # (B, 9, 15)
        core_th = self.therm[core.long()]  # (B, 9, 15, 4)
        core_nlc = core_th.permute(0, 2, 1, 3).reshape(b, 15, 36)

        seq_t = seq15_i.transpose(1, 2)  # (B, 15_ranks, 15_steps)
        seq_scaled = seq_t.float() * 0.25
        seq_pos = (seq_t > 0).float()

        if bottom is not None:
            bot_i = torch.clamp(bottom.to(torch.int16), 0, 4)
            bot_th = self.therm[bot_i.long()]  # (B, 15, 4)
            rank_nlc = torch.cat([core_nlc, seq_scaled, seq_pos, bot_th], dim=-1)  # (B, 15, 70)
            g_tot = STUDENT_GLOBAL_DIM_BOTTOM
        else:
            rank_nlc = torch.cat([core_nlc, seq_scaled, seq_pos], dim=-1)  # (B, 15, 66)
            g_tot = STUDENT_GLOBAL_DIM

        global_feat = torch.empty((b, g_tot), dtype=torch.float32, device=self.device)
        global_feat[:, 0:20] = self._one_hot(left_i[:, 0], 20)
        global_feat[:, 20:37] = self._one_hot(left_i[:, 1], 17)
        global_feat[:, 37:54] = self._one_hot(left_i[:, 2], 17)
        global_feat[:, 54:57] = left_i.float() * 0.05
        global_feat[:, 57:72] = self._one_hot(torch.clamp(bombs_i, max=14) + 1, 15)
        global_feat[:, 72] = (last_i.sum(dim=1) == 0).float()
        global_feat[:, 73:88] = (seq15_i.sum(dim=2) == 0).float()
        global_feat[:, 88] = hand_i.sum(dim=1).float() * 0.05
        global_feat[:, 89] = played_i.sum(dim=(1, 2)).float() / 54.0
        if bottom is not None:
            global_feat[:, 90] = bot_i.sum(dim=1).float() / 3.0

        # Action + after_hand encoding
        after_i = hand_i.index_select(0, owner) - moves_i
        m = moves_i.shape[0]
        act_feat = torch.empty((m, STUDENT_ACTION_DIM), dtype=torch.float32, device=self.device)
        act_feat[:, :54] = self._encode_cards54(moves_i)
        act_feat[:, 54:108] = self._encode_cards54(after_i)

        act_sum = moves_i.sum(dim=1)
        after_sum = after_i.sum(dim=1)
        is_four = (act_sum == 4) & (moves_i.max(dim=1).values == 4)
        is_rocket = (act_sum == 2) & (moves_i[:, 13] > 0) & (moves_i[:, 14] > 0)

        act_feat[:, 108] = act_sum.float() * 0.05
        act_feat[:, 109] = (act_sum == 0).float()
        act_feat[:, 110] = (is_four | is_rocket).float()
        act_feat[:, 111] = after_sum.float() * 0.05
        act_feat[:, 112] = (after_i == 1).sum(dim=1).float() / 15.0
        act_feat[:, 113] = (after_i == 2).sum(dim=1).float() / 10.0
        act_feat[:, 114] = (after_i == 3).sum(dim=1).float() / 6.0
        act_feat[:, 115] = (after_i == 4).sum(dim=1).float() / 4.0
        act_feat[:, 116] = ((after_i[:, 13] > 0) & (after_i[:, 14] > 0)).float()

        return rank_nlc, global_feat, act_feat


def _gather_batch(
    ds: SeatDistillDataset,
    batch_idx: np.ndarray,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    np.ndarray,
]:
    counts = ds.counts[batch_idx]
    starts = ds.offsets[batch_idx]
    ends = starts + counts
    total_m = int(counts.sum())
    moves_np = np.empty((total_m, 15), dtype=np.uint8)
    scores_np = np.empty((total_m,), dtype=np.float32)
    pos = 0
    for st, en in zip(starts, ends):
        ln = int(en - st)
        moves_np[pos : pos + ln] = ds.actions[st:en]
        scores_np[pos : pos + ln] = ds.scores[st:en]
        pos += ln
    owner_np = np.repeat(np.arange(len(batch_idx), dtype=np.int64), counts)

    bot_t = (
        torch.from_numpy(ds.bottom[batch_idx]).to(device, non_blocking=True)
        if ds.bottom is not None
        else None
    )
    return (
        torch.from_numpy(ds.hand[batch_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.played[batch_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.last[batch_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.last_by[batch_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.seq15[batch_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.cards_left[batch_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.bombs[batch_idx]).to(device, non_blocking=True),
        torch.from_numpy(moves_np).to(device, non_blocking=True),
        torch.from_numpy(scores_np).to(device, non_blocking=True),
        torch.from_numpy(owner_np).to(device, non_blocking=True),
        bot_t,
        counts,
    )


class AdpGpuTeacher:
    """Bit-exact GPU DouZero-ADP teacher for on-the-fly Dual-Teacher Classic-ADP distillation."""

    def __init__(self, seat_id: int, device: torch.device) -> None:
        from doudizhu_ai.models import ModelRegistry

        self.seat_id = seat_id
        self.device = device
        self.deck = torch.tensor([4] * 13 + [1, 1], dtype=torch.int16, device=device)
        self.therm = torch.tensor(
            [[c > j for j in range(4)] for c in range(5)], dtype=torch.float32, device=device
        )
        reg = ModelRegistry()
        self.model = reg.load_adp()[SEATS[seat_id]].to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.scale = 4.0 if seat_id == 0 else 2.0

    def _cards54(self, c: torch.Tensor) -> torch.Tensor:
        cl = torch.clamp(c.long(), 0, 4)
        sh = cl.shape[:-1]
        out = torch.empty(sh + (54,), dtype=torch.float32, device=self.device)
        out[..., :52] = self.therm[cl[..., :13]].reshape(sh + (52,))
        out[..., 52:] = c[..., 13:].float()
        return out

    def _oh(self, n: torch.Tensor, size: int) -> torch.Tensor:
        out = torch.zeros((n.shape[0], size), dtype=torch.float32, device=self.device)
        valid = (n >= 1) & (n <= size)
        rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if rows.numel() > 0:
            out[rows, n[rows].long() - 1] = 1.0
        return out

    def _oh_bomb(self, b: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((b.shape[0], 15), dtype=torch.float32, device=self.device)
        idx = torch.clamp(b.long(), 0, 14)
        out[torch.arange(b.shape[0], device=self.device), idx] = 1.0
        return out

    @torch.inference_mode()
    def score_scaled(
        self,
        hand: torch.Tensor,
        played: torch.Tensor,
        last: torch.Tensor,
        last_by: torch.Tensor,
        seq15: torch.Tensor,
        left: torch.Tensor,
        bombs: torch.Tensor,
        moves: torch.Tensor,
        owner: torch.Tensor,
    ) -> torch.Tensor:
        b = hand.shape[0]
        hand_i = hand.to(torch.int16)
        played_i = played.to(torch.int16)
        other_i = torch.clamp(self.deck - hand_i - played_i.sum(dim=1), 0, 4)
        z = self._cards54(seq15.to(torch.int16)).reshape(b, 5, 162)
        if self.seat_id == 0:
            x_na = torch.cat([
                self._cards54(hand_i), self._cards54(other_i), self._cards54(last.to(torch.int16)),
                self._cards54(played_i[:, 2]), self._cards54(played_i[:, 1]),
                self._oh(left[:, 2], 17), self._oh(left[:, 1], 17), self._oh_bomb(bombs),
            ], dim=-1)
        else:
            mate = 2 if self.seat_id == 1 else 1
            lb_i = last_by.to(torch.int16)
            x_na = torch.cat([
                self._cards54(hand_i), self._cards54(other_i),
                self._cards54(played_i[:, 0]), self._cards54(played_i[:, mate]),
                self._cards54(last.to(torch.int16)),
                self._cards54(lb_i[:, 0]), self._cards54(lb_i[:, mate]),
                self._oh(left[:, 0], 20), self._oh(left[:, mate], 17), self._oh_bomb(bombs),
            ], dim=-1)
        lstm_o, _ = self.model.lstm(z)
        h_s = lstm_o[:, -1, :].index_select(0, owner)
        x_full = torch.cat([x_na.index_select(0, owner), self._cards54(moves.to(torch.int16))], dim=-1)
        h = F.relu(self.model.dense1(torch.cat([h_s, x_full], dim=-1)))
        h = F.relu(self.model.dense2(h))
        h = F.relu(self.model.dense3(h))
        h = F.relu(self.model.dense4(h))
        h = F.relu(self.model.dense5(h))
        raw = self.model.dense6(h).squeeze(-1)
        # Soft-bounded Classic-ADP score mapped onto ResNet_8x scale ([-2.5, +2.5])
        return 2.5 * torch.tanh(raw / (2.5 * self.scale))


def _segmented_kl_loss(
    pred_8x: torch.Tensor,
    target_8x: torch.Tensor,
    owner: torch.Tensor,
    num_states: int,
    tau: float,
) -> torch.Tensor:
    """Vectorized segmented listwise KL(softmax(target/tau) || softmax(pred/tau)) on GPU."""
    # Compute per-state max for numerical stability via scatter_reduce
    t_scaled = target_8x / tau
    p_scaled = pred_8x / tau

    t_max = torch.full((num_states,), -1e9, dtype=torch.float32, device=pred_8x.device)
    t_max.scatter_reduce_(0, owner, t_scaled, reduce="amax", include_self=True)
    t_exp = torch.exp(t_scaled - t_max.index_select(0, owner))
    t_sum = torch.zeros((num_states,), dtype=torch.float32, device=pred_8x.device)
    t_sum.scatter_add_(0, owner, t_exp)
    t_prob = t_exp / t_sum.index_select(0, owner).clamp_min(1e-12)
    t_logp = (t_scaled - t_max.index_select(0, owner)) - torch.log(
        t_sum.index_select(0, owner).clamp_min(1e-12)
    )

    p_max = torch.full((num_states,), -1e9, dtype=torch.float32, device=pred_8x.device)
    p_max.scatter_reduce_(0, owner, p_scaled, reduce="amax", include_self=True)
    p_shift = p_scaled - p_max.index_select(0, owner)
    p_sum = torch.zeros((num_states,), dtype=torch.float32, device=pred_8x.device)
    p_sum.scatter_add_(0, owner, torch.exp(p_shift))
    p_logp = p_shift - torch.log(p_sum.index_select(0, owner).clamp_min(1e-12))

    # KL per state, then mean across states
    kl_elem = t_prob * (t_logp - p_logp)
    return kl_elem.sum() / float(num_states)


@torch.inference_mode()
def evaluate(
    model: RolloutStudentNet,
    ds: SeatDistillDataset,
    enc: GpuEncoder,
    device: torch.device,
    batch_size: int = 512,
    tau_sharp: float = 0.06,
    tau_broad: float = 0.20,
) -> dict[str, float]:
    model.eval()
    total_states = 0
    total_actions = 0
    top1_hits = 0
    gap005_n = 0
    gap005_hits = 0
    gap020_n = 0
    gap020_hits = 0
    sum_regret = 0.0
    sum_sq_err = 0.0
    sum_kl_sharp = 0.0
    sum_kl_broad = 0.0

    for start in range(0, ds.n_states, batch_size):
        b_idx = np.arange(start, min(start + batch_size, ds.n_states))
        (
            hand, played, last, last_by, seq15, left, bombs,
            moves, scores_t, owner, bot_t, counts,
        ) = _gather_batch(ds, b_idx, device)
        r_nlc, g, a = enc.encode_batch(
            hand, played, last, last_by, seq15, left, bombs, moves, owner, bottom=bot_t
        )
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred_8x = model(r_nlc, g, a, owner).squeeze(-1)
        pred_8x = pred_8x.float()
        target_8x = scores_t * 8.0

        b_n = len(b_idx)
        kl_s = _segmented_kl_loss(pred_8x, target_8x, owner, b_n, tau_sharp).item()
        kl_b = _segmented_kl_loss(pred_8x, target_8x, owner, b_n, tau_broad).item()
        sum_kl_sharp += kl_s * b_n
        sum_kl_broad += kl_b * b_n
        sum_sq_err += F.mse_loss(pred_8x, target_8x, reduction="sum").item()
        total_actions += pred_8x.numel()
        total_states += b_n

        pred_np = pred_8x.cpu().numpy()
        targ_np = scores_t.cpu().numpy()
        pos = 0
        for c in counts:
            ps = pred_np[pos : pos + c]
            ts = targ_np[pos : pos + c]
            p_best = int(ps.argmax())
            t_best = int(ts.argmax())
            hit = int(p_best == t_best)
            top1_hits += hit
            t_max = float(ts[t_best])
            sum_regret += t_max - float(ts[p_best])
            # Second best gap
            if c >= 2:
                # partial sort for top-2
                top2 = np.partition(ts, -2)[-2:]
                gap = float(top2[1] - top2[0])
                if gap >= 0.005:
                    gap005_n += 1
                    gap005_hits += hit
                if gap >= 0.020:
                    gap020_n += 1
                    gap020_hits += hit
            pos += int(c)

    mean_regret = sum_regret / max(1, total_states)
    return {
        "n_states": total_states,
        "top1_acc": top1_hits / max(1, total_states),
        "top1_gap005": gap005_hits / max(1, gap005_n),
        "top1_gap020": gap020_hits / max(1, gap020_n),
        "mean_regret": mean_regret,
        "mean_regret_8x": mean_regret * 8.0,
        "value_rmse_8x": math.sqrt(sum_sq_err / max(1, total_actions)),
        "kl_sharp": sum_kl_sharp / max(1, total_states),
        "kl_broad": sum_kl_broad / max(1, total_states),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Rollout Student distilled from DouZero_ResNet")
    parser.add_argument("--data-dir", nargs="+", required=True)
    parser.add_argument("--seat", choices=SEATS, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-shards", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--use-bottom", action="store_true")
    parser.add_argument("--c-hid", type=int, default=128)
    parser.add_argument("--c-out", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--s-hid", type=int, default=512)
    parser.add_argument("--h-dim", type=int, default=256)
    parser.add_argument("--tau-sharp", type=float, default=0.06)
    parser.add_argument("--tau-broad", type=float, default=0.20)
    parser.add_argument("--w-broad", type=float, default=0.5)
    parser.add_argument("--w-mse", type=float, default=1.0)
    parser.add_argument("--adp-weight", type=float, default=0.0)
    parser.add_argument("--adp-bomb-weight", type=float, default=0.45)
    parser.add_argument("--init-ckpt", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    seat_id = SEATS.index(args.seat)
    shards: list[str] = []
    for dd in args.data_dir:
        shards.extend(sorted(glob.glob(os.path.join(dd, "distill_shard_*.npz"))))
    if len(shards) <= args.val_shards:
        raise RuntimeError(f"Found only {len(shards)} shards in {args.data_dir}")
    train_shards = shards[:-args.val_shards]
    val_shards = shards[-args.val_shards:]
    record_split(args, train=train_shards, validation=val_shards,
                 inputs={"student": Path(args.init_ckpt)} if args.init_ckpt else None)
    print(
        f"Seat={args.seat} (id={seat_id}, use_bottom={args.use_bottom}): "
        f"{len(train_shards)} train shards, {len(val_shards)} val shards",
        flush=True,
    )

    t_load = time.perf_counter()
    train_ds = SeatDistillDataset(train_shards, seat_id, use_bottom=args.use_bottom)
    val_ds = SeatDistillDataset(val_shards, seat_id, use_bottom=args.use_bottom)
    print(
        f"Loaded in {time.perf_counter() - t_load:.1f}s: "
        f"train={train_ds.n_states:,} states ({train_ds.n_actions:,} actions), "
        f"val={val_ds.n_states:,} states ({val_ds.n_actions:,} actions)",
        flush=True,
    )

    c_in = STUDENT_RANK_CHANNELS_BOTTOM if args.use_bottom else STUDENT_RANK_CHANNELS
    g_in = STUDENT_GLOBAL_DIM_BOTTOM if args.use_bottom else STUDENT_GLOBAL_DIM
    model = RolloutStudentNet(
        c_in=c_in,
        g_in=g_in,
        c_hid=args.c_hid,
        c_out=args.c_out,
        num_blocks=args.num_blocks,
        s_hid=args.s_hid,
        h_dim=args.h_dim,
        use_bottom=args.use_bottom,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} ({n_params * 4 / 1e6:.2f} MB fp32, {n_params * 2 / 1e6:.2f} MB fp16)", flush=True)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        sd = {k: v.float() for k, v in ck["state_dict"].items()}
        model.load_state_dict(sd, strict=True)
        print(f"Warm-started from {args.init_ckpt}", flush=True)

    enc = GpuEncoder(device)
    adp_teacher = AdpGpuTeacher(seat_id, device) if args.adp_weight > 0.0 else None
    if adp_teacher is not None:
        print(f"Dual-Teacher Classic-ADP enabled: w={args.adp_weight:.2f}, bomb_w={args.adp_bomb_weight:.2f}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(train_ds.n_states / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(steps_per_epoch, 200)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.seat}.ckpt"
    metrics_path = out_dir / f"{args.seat}_metrics.json"

    best_regret = float("inf")
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    rng = np.random.default_rng(args.seed + seat_id * 101)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(train_ds.n_states)
        ep_loss = 0.0
        ep_kls = 0.0
        ep_mse = 0.0
        ep_steps = 0

        for start in range(0, train_ds.n_states, args.batch_size):
            b_idx = perm[start : start + args.batch_size]
            if len(b_idx) < 4:
                continue  # BatchNorm1d safety
            (
                hand, played, last, last_by, seq15, left, bombs,
                moves, scores_t, owner, bot_t, _counts,
            ) = _gather_batch(train_ds, b_idx, device)
            r_nlc, g, a = enc.encode_batch(
                hand, played, last, last_by, seq15, left, bombs, moves, owner, bottom=bot_t
            )
            target_8x = scores_t * 8.0
            if adp_teacher is not None:
                adp_8x = adp_teacher.score_scaled(
                    hand, played, last, last_by, seq15, left, bombs, moves, owner
                )
                has_bomb = (bombs.index_select(0, owner) > 0) | (moves.max(dim=1).values == 4) | (
                    (moves[:, 13] > 0) & (moves[:, 14] > 0)
                )
                w_a = torch.where(
                    has_bomb,
                    torch.full_like(target_8x, args.adp_bomb_weight),
                    torch.full_like(target_8x, args.adp_weight),
                )
                target_8x = (1.0 - w_a) * target_8x + w_a * adp_8x

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                pred_8x = model(r_nlc, g, a, owner).squeeze(-1)
            # Compute listwise KL & MSE in fp32 for full precision
            pred_f = pred_8x.float()
            kl_s = _segmented_kl_loss(pred_f, target_8x, owner, len(b_idx), args.tau_sharp)
            kl_b = _segmented_kl_loss(pred_f, target_8x, owner, len(b_idx), args.tau_broad)
            mse = F.mse_loss(pred_f, target_8x)
            loss = kl_s + args.w_broad * kl_b + args.w_mse * mse

            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()

            ep_loss += loss.item()
            ep_kls += kl_s.item()
            ep_mse += mse.item()
            ep_steps += 1

        val_m = evaluate(model, val_ds, enc, device, batch_size=args.batch_size,
                         tau_sharp=args.tau_sharp, tau_broad=args.tau_broad)
        el = time.perf_counter() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        rec = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(ep_loss / max(1, ep_steps), 5),
            "train_kl_sharp": round(ep_kls / max(1, ep_steps), 5),
            "train_mse": round(ep_mse / max(1, ep_steps), 5),
            "val_top1": round(val_m["top1_acc"], 5),
            "val_top1_gap005": round(val_m["top1_gap005"], 5),
            "val_top1_gap020": round(val_m["top1_gap020"], 5),
            "val_regret": round(val_m["mean_regret"], 6),
            "val_regret_8x": round(val_m["mean_regret_8x"], 5),
            "val_rmse_8x": round(val_m["value_rmse_8x"], 5),
            "elapsed_sec": round(el, 1),
        }
        history.append(rec)

        marker = ""
        if val_m["mean_regret"] < best_regret:
            best_regret = val_m["mean_regret"]
            best_metrics = dict(rec)
            # Save fp16 state_dict for compact storage (~2.8 MB) + model config
            sd_cpu = {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in model.state_dict().items()
            }
            torch.save(
                {
                    "config": model.config,
                    "seat": args.seat,
                    "state_dict": sd_cpu,
                    "val_metrics": best_metrics,
                    "scale": 8.0,
                },
                str(ckpt_path),
            )
            marker = " *BEST*"

        print(
            f"[Ep {epoch:02d}/{args.epochs}] lr={cur_lr:.5f} loss={rec['train_loss']:.4f} "
            f"| VAL Top1={100*val_m['top1_acc']:.2f}% (gap>=.005: {100*val_m['top1_gap005']:.2f}%, "
            f"gap>=.02: {100*val_m['top1_gap020']:.2f}%) "
            f"Regret={val_m['mean_regret']:.5f} (8x={val_m['mean_regret_8x']:.4f}) "
            f"RMSE8x={val_m['value_rmse_8x']:.4f} ({el:.0f}s){marker}",
            flush=True,
        )

    summary = {
        "seat": args.seat,
        "params": n_params,
        "train_states": train_ds.n_states,
        "val_states": val_ds.n_states,
        "best": best_metrics,
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE {args.seat}: best val_top1={100*best_metrics['val_top1']:.2f}%, "
          f"val_regret={best_metrics['val_regret']:.5f} -> {ckpt_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
