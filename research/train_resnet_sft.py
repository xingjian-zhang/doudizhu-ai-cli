#!/usr/bin/env python3
"""Anchor-Regularized Search-Distilled DouZero_ResNet Fine-Tuning (Phase 3 / v4.0-resnet-sft).

Fine-tunes `weights/resnet/{seat}.ckpt` on:
  1. Exact Multi-World C++ Endgame Teacher states (`eg_sft_v1/eg_sft_shard_*.npz`)
  2. Midgame/Opening Anchor states (`pool_v3/distill_shard_*.npz`, preserving original
     DouZero_ResNet policy & value calibration with zero catastrophic forgetting)
  3. L2-SP weight anchor toward pretrained weights + frozen BatchNorm running statistics!
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.shards import record_split

from doudizhu_ai.models import (
    _RESNET_FARMER_X,
    _RESNET_LANDLORD_X,
    ModelRegistry,
    ResnetModel,
)
from doudizhu_ai.state import POSITIONS

_DECK_COUNTS_LIST = [4] * 13 + [1, 1]


class EndgameSftDataset:
    """In-RAM compact int8 storage for Exact C++ Multi-World Endgame Teacher shards."""

    def __init__(self, shard_paths: list[str], seat_id: int) -> None:
        zbs, acts, eqs, wps, rqs, cnts = [], [], [], [], [], []
        for p in shard_paths:
            d = np.load(p)
            idx = np.nonzero(d["seat"] == seat_id)[0]
            if len(idx) == 0:
                continue
            zbs.append(d["z_base"][idx])
            off = d["offsets"]
            act54_arr = d["act54"]
            eq_arr = d["exact_q"]
            wp_arr = d["exact_wp"]
            rq_arr = d["resnet_q"]
            starts, ends = off[idx], off[idx + 1]
            c = (ends - starts).astype(np.int32)
            cnts.append(c)
            tot = int(c.sum())
            a_b = np.empty((tot, 54), dtype=np.int8)
            eq_b = np.empty((tot,), dtype=np.float32)
            wp_b = np.empty((tot,), dtype=np.float32)
            rq_b = np.empty((tot,), dtype=np.float32)
            pos = 0
            for st, en in zip(starts, ends):
                ln = int(en - st)
                a_b[pos : pos + ln] = act54_arr[st:en]
                eq_b[pos : pos + ln] = eq_arr[st:en]
                wp_b[pos : pos + ln] = wp_arr[st:en]
                rq_b[pos : pos + ln] = rq_arr[st:en]
                pos += ln
            acts.append(a_b)
            eqs.append(eq_b)
            wps.append(wp_b)
            rqs.append(rq_b)

        self.z_base = np.concatenate(zbs, axis=0)
        self.act54 = np.concatenate(acts, axis=0)
        self.exact_q = np.concatenate(eqs, axis=0)
        self.exact_wp = np.concatenate(wps, axis=0)
        self.resnet_q = np.concatenate(rqs, axis=0)
        self.counts = np.concatenate(cnts, axis=0)
        self.offsets = np.zeros(len(self.counts) + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum(self.counts, dtype=np.int64)
        self.n_states = len(self.counts)


class MidgameAnchorDataset:
    """In-RAM compact uint8 storage from `pool_v3/distill_shard_*.npz` (with `bottom`) for ResNet anchoring."""

    def __init__(self, shard_paths: list[str], seat_id: int, max_states: int = 80000) -> None:
        hands, playeds, bots, seq15s, lefts = [], [], [], [], []
        acts, scores, cnts = [], [], []
        tot_s = 0
        for p in shard_paths:
            if tot_s >= max_states:
                break
            d = np.load(p)
            idx = np.nonzero(d["seat"] == seat_id)[0]
            if len(idx) == 0:
                continue
            rem = max_states - tot_s
            if len(idx) > rem:
                idx = idx[:rem]
            hands.append(d["hand"][idx])
            playeds.append(d["played"][idx])
            bots.append(d["bottom"][idx])
            seq15s.append(d["seq15"][idx])
            lefts.append(d["cards_left"][idx])
            off = d["offsets"]
            act_arr = d["actions"]
            sc_arr = d["scores"]
            starts, ends = off[idx], off[idx + 1]
            c = (ends - starts).astype(np.int32)
            cnts.append(c)
            tot_m = int(c.sum())
            a_b = np.empty((tot_m, 15), dtype=np.uint8)
            s_b = np.empty((tot_m,), dtype=np.float32)
            pos = 0
            for st, en in zip(starts, ends):
                ln = int(en - st)
                a_b[pos : pos + ln] = act_arr[st:en]
                s_b[pos : pos + ln] = sc_arr[st:en]
                pos += ln
            acts.append(a_b)
            scores.append(s_b)
            tot_s += len(idx)

        self.hand = np.concatenate(hands, axis=0)
        self.played = np.concatenate(playeds, axis=0)
        self.bottom = np.concatenate(bots, axis=0)
        self.seq15 = np.concatenate(seq15s, axis=0)
        self.cards_left = np.concatenate(lefts, axis=0)
        self.actions = np.concatenate(acts, axis=0)
        self.scores = np.concatenate(scores, axis=0)
        self.counts = np.concatenate(cnts, axis=0)
        self.offsets = np.zeros(len(self.counts) + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum(self.counts, dtype=np.int64)
        self.n_states = len(self.counts)


class ResNetGpuEncoder:
    """Reconstruct exact `(M, 40, 54)` ResNet inputs on GPU from `MidgameAnchorDataset`."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.deck = torch.tensor(_DECK_COUNTS_LIST, dtype=torch.int16, device=device)
        self.therm = torch.tensor(
            [[c > j for j in range(4)] for c in range(5)], dtype=torch.float32, device=device
        )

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

    def encode_anchor_batch(
        self,
        hand: torch.Tensor,
        played: torch.Tensor,
        bottom: torch.Tensor,
        seq15: torch.Tensor,
        left: torch.Tensor,
        moves: torch.Tensor,
        owner: torch.Tensor,
    ) -> torch.Tensor:
        b = hand.shape[0]
        m = moves.shape[0]
        hand_i = hand.to(torch.int16)
        played_i = played.to(torch.int16)
        bot_i = bottom.to(torch.int16)
        seq_i = seq15.to(torch.int16)
        left_i = left.to(torch.int16)
        other_i = torch.clamp(self.deck - hand_i - played_i.sum(dim=1), 0, 4)

        z_base = torch.full((b, 39, 54), -1.0, dtype=torch.float32, device=self.device)
        # Channel 0: left one-hot (landlord 20, up 17, down 17) matching encode_obs_resnet!
        z_base[:, 0, 0:20] = self._oh(left_i[:, 0], 20)
        z_base[:, 0, 20:37] = self._oh(left_i[:, 2], 17)
        z_base[:, 0, 37:54] = self._oh(left_i[:, 1], 17)
        z_base[:, 1] = self._cards54(hand_i)
        z_base[:, 2] = self._cards54(other_i)
        z_base[:, 3] = self._cards54(bot_i)
        z_base[:, 4] = self._cards54(played_i[:, 0])  # landlord
        z_base[:, 5] = self._cards54(played_i[:, 2])  # landlord_up
        z_base[:, 6] = self._cards54(played_i[:, 1])  # landlord_down
        # Match encode_obs_resnet: newest-first at the RIGHT (slots 39-n..38), left-padded with -1.0!
        # Since seq15 is left-padded with zeros (and passes are zeros), put non-empty leading zeros as -1.0
        has_card = (seq_i.sum(dim=2) > 0)  # (B, 15)
        # Mark positions at or after the first non-zero move as valid sequence entries (0 for pass, cards for play)
        seen_any = torch.cumsum(has_card.long(), dim=1) > 0  # (B, 15), True from first real move onward
        seq_rev = torch.flip(seq_i, dims=[1])  # (B, 15, 15), newest first at index 0..n-1
        seen_rev = torch.flip(seen_any, dims=[1])  # (B, 15)
        seq_cards = self._cards54(seq_rev)  # (B, 15, 54)
        # Left-pad unused slots with -1.0 (put valid newest-first at right end of 32-slot window)
        # Wait: in encode_obs_resnet, action_seq_arr[32-n + i] = recent_rev[i], so newest is at 32-n, oldest at 31!
        # Equivalent when n=15: slots 24..38 hold newest-first [0..14] when seen_rev else -1.0!
        seq_masked = torch.where(seen_rev.unsqueeze(-1), seq_cards, torch.full_like(seq_cards, -1.0))
        z_base[:, 24:39] = seq_masked

        z = torch.empty((m, 40, 54), dtype=torch.float32, device=self.device)
        z[:, 0] = self._cards54(moves.to(torch.int16))
        z[:, 1:] = z_base.index_select(0, owner)
        return z


def _segmented_kl(pred: torch.Tensor, target: torch.Tensor, owner: torch.Tensor, n_states: int, tau: float) -> torch.Tensor:
    ts = target / tau
    ps = pred / tau
    t_max = torch.full((n_states,), -1e9, dtype=torch.float32, device=pred.device)
    t_max.scatter_reduce_(0, owner, ts, reduce="amax", include_self=True)
    t_exp = torch.exp(ts - t_max.index_select(0, owner))
    t_sum = torch.zeros((n_states,), dtype=torch.float32, device=pred.device)
    t_sum.scatter_add_(0, owner, t_exp)
    t_prob = t_exp / t_sum.index_select(0, owner).clamp_min(1e-12)
    t_logp = (ts - t_max.index_select(0, owner)) - torch.log(t_sum.index_select(0, owner).clamp_min(1e-12))

    p_max = torch.full((n_states,), -1e9, dtype=torch.float32, device=pred.device)
    p_max.scatter_reduce_(0, owner, ps, reduce="amax", include_self=True)
    p_sh = ps - p_max.index_select(0, owner)
    p_sum = torch.zeros((n_states,), dtype=torch.float32, device=pred.device)
    p_sum.scatter_add_(0, owner, torch.exp(p_sh))
    p_logp = p_sh - torch.log(p_sum.index_select(0, owner).clamp_min(1e-12))

    return (t_prob * (t_logp - p_logp)).sum() / float(n_states)


def _freeze_bn(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


def _gather_eg(ds: EndgameSftDataset, b_idx: np.ndarray, x_row: torch.Tensor, device: torch.device):
    counts = ds.counts[b_idx]
    starts = ds.offsets[b_idx]
    ends = starts + counts
    tot = int(counts.sum())
    a_np = np.empty((tot, 54), dtype=np.int8)
    eq_np = np.empty((tot,), dtype=np.float32)
    rq_np = np.empty((tot,), dtype=np.float32)
    pos = 0
    for st, en in zip(starts, ends):
        ln = int(en - st)
        a_np[pos : pos + ln] = ds.act54[st:en]
        eq_np[pos : pos + ln] = ds.exact_q[st:en]
        rq_np[pos : pos + ln] = ds.resnet_q[st:en]
        pos += ln
    owner_np = np.repeat(np.arange(len(b_idx), dtype=np.int64), counts)
    zb = torch.from_numpy(ds.z_base[b_idx]).to(device, dtype=torch.float32, non_blocking=True)
    act = torch.from_numpy(a_np).to(device, dtype=torch.float32, non_blocking=True)
    owner = torch.from_numpy(owner_np).to(device, non_blocking=True)
    z = torch.empty((tot, 40, 54), dtype=torch.float32, device=device)
    z[:, 0] = act
    z[:, 1:] = zb.index_select(0, owner)
    x = x_row.unsqueeze(0).expand(tot, -1)
    eq = torch.from_numpy(eq_np).to(device, non_blocking=True)
    rq = torch.from_numpy(rq_np).to(device, non_blocking=True)
    return z, x, eq, rq, owner, counts


def _gather_anc(ds: MidgameAnchorDataset, b_idx: np.ndarray, enc: ResNetGpuEncoder, x_row: torch.Tensor, device: torch.device):
    counts = ds.counts[b_idx]
    starts = ds.offsets[b_idx]
    ends = starts + counts
    tot = int(counts.sum())
    m_np = np.empty((tot, 15), dtype=np.uint8)
    s_np = np.empty((tot,), dtype=np.float32)
    pos = 0
    for st, en in zip(starts, ends):
        ln = int(en - st)
        m_np[pos : pos + ln] = ds.actions[st:en]
        s_np[pos : pos + ln] = ds.scores[st:en]
        pos += ln
    owner_np = np.repeat(np.arange(len(b_idx), dtype=np.int64), counts)
    owner = torch.from_numpy(owner_np).to(device, non_blocking=True)
    z = enc.encode_anchor_batch(
        torch.from_numpy(ds.hand[b_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.played[b_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.bottom[b_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.seq15[b_idx]).to(device, non_blocking=True),
        torch.from_numpy(ds.cards_left[b_idx]).to(device, non_blocking=True),
        torch.from_numpy(m_np).to(device, non_blocking=True),
        owner,
    )
    x = x_row.unsqueeze(0).expand(tot, -1)
    sc = torch.from_numpy(s_np).to(device, non_blocking=True)
    return z, x, sc, owner, counts


@torch.inference_mode()
def eval_sft(
    model: ResnetModel,
    orig_model: ResnetModel,
    eg_val: EndgameSftDataset,
    anc_val: MidgameAnchorDataset,
    enc: ResNetGpuEncoder,
    x_row: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    orig_model.eval()
    # 1. Exact Endgame validation
    eg_hits = eg_base_hits = eg_tot = 0
    eg_reg = eg_base_reg = 0.0
    for st in range(0, eg_val.n_states, 128):
        b_idx = np.arange(st, min(st + 128, eg_val.n_states))
        z, x, eq, rq, owner, counts = _gather_eg(eg_val, b_idx, x_row, device)
        pred = model(z, x).squeeze(-1).cpu().numpy()
        eq_np = eq.cpu().numpy()
        rq_np = rq.cpu().numpy()
        pos = 0
        for c in counts:
            ps = pred[pos : pos + c]
            ts = eq_np[pos : pos + c]
            rs = rq_np[pos : pos + c]
            tb = int(ts.argmax())
            pb = int(ps.argmax())
            rb = int(rs.argmax())
            t_max = float(ts[tb])
            eg_tot += 1
            # Tie-aware optimal move rate (counts exact ties as optimal, not index-0 bias!)
            eg_hits += int(float(ts[pb]) >= t_max - 1e-5)
            eg_base_hits += int(float(ts[rb]) >= t_max - 1e-5)
            eg_reg += t_max - float(ts[pb])
            eg_base_reg += t_max - float(ts[rb])
            pos += int(c)

    # 2. Midgame Anchor retention validation (exact functional comparison vs frozen orig_model!)
    anc_hits = anc_tot = 0
    anc_reg = 0.0
    for st in range(0, anc_val.n_states, 128):
        b_idx = np.arange(st, min(st + 128, anc_val.n_states))
        z, x, _sc, owner, counts = _gather_anc(anc_val, b_idx, enc, x_row, device)
        pred = model(z, x).squeeze(-1).cpu().numpy()
        ref = orig_model(z, x).squeeze(-1).cpu().numpy()
        pos = 0
        for c in counts:
            ps = pred[pos : pos + c]
            ts = ref[pos : pos + c]
            tb = int(ts.argmax())
            pb = int(ps.argmax())
            anc_tot += 1
            anc_hits += int(pb == tb)
            anc_reg += float(ts[tb] - ts[pb])
            pos += int(c)

    return {
        "eg_n": eg_tot,
        "eg_top1": eg_hits / max(1, eg_tot),
        "eg_base_top1": eg_base_hits / max(1, eg_tot),
        "eg_regret": eg_reg / max(1, eg_tot),
        "eg_base_regret": eg_base_reg / max(1, eg_tot),
        "anc_top1": anc_hits / max(1, anc_tot),
        "anc_regret": anc_reg / max(1, anc_tot),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eg-dir", required=True)
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--seat", choices=POSITIONS, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--w-anc", type=float, default=1.0)
    parser.add_argument("--w-sp", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.015)
    parser.add_argument("--min-anc-top1", type=float, default=0.92)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seat_id = POSITIONS.index(args.seat)
    x_np = _RESNET_LANDLORD_X if args.seat == "landlord" else _RESNET_FARMER_X
    x_row = torch.from_numpy(x_np).to(device)

    eg_shards = sorted(glob.glob(os.path.join(args.eg_dir, "eg_sft_shard_*.npz")))
    anc_shards = sorted(glob.glob(os.path.join(args.anchor_dir, "distill_shard_*.npz")))
    reg = ModelRegistry(resnet_sft_dir="off")
    source = reg.resnet_path(args.seat)
    destination = Path(args.out_dir) / f"{args.seat}.ckpt"
    if destination.exists() or destination.resolve() == source.resolve():
        raise FileExistsError(f"Choose a fresh SFT destination, found {destination}")
    record_split(args, inputs={"resnet": source},
                 endgame_train=eg_shards[:-4], endgame_validation=eg_shards[-4:],
                 anchor_train=anc_shards[:-4], anchor_validation=anc_shards[-4:])
    eg_tr = EndgameSftDataset(eg_shards[:-4], seat_id)
    eg_va = EndgameSftDataset(eg_shards[-4:], seat_id)
    anc_tr = MidgameAnchorDataset(anc_shards[:-4], seat_id, max_states=60000)
    anc_va = MidgameAnchorDataset(anc_shards[-4:], seat_id, max_states=6000)
    print(
        f"Seat={args.seat}: EG train={eg_tr.n_states:,} val={eg_va.n_states:,} | "
        f"ANC train={anc_tr.n_states:,} val={anc_va.n_states:,}",
        flush=True,
    )

    model = reg.load_resnet()[args.seat].to(device)
    orig_model = copy.deepcopy(model).eval()
    for p in orig_model.parameters():
        p.requires_grad = False
    # Keep frozen copy of original weights for L2-SP regularization
    orig_params = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    _freeze_bn(model)

    enc = ResNetGpuEncoder(device)
    base_m = eval_sft(model, orig_model, eg_va, anc_va, enc, x_row, device)
    print(
        f"[Ep 00 BASE] EG Top1={100*base_m['eg_top1']:.2f}% Regret={base_m['eg_regret']:.5f} | "
        f"ANC Top1={100*base_m['anc_top1']:.2f}% Regret={base_m['anc_regret']:.5f}",
        flush=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    steps_per_ep = math.ceil(eg_tr.n_states / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_ep * args.epochs, eta_min=args.lr * 0.05)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = destination
    best_reg = base_m["eg_regret"]
    best_m = dict(base_m, epoch=0)
    # Initialize output checkpoint with base weights so checkpoint always exists
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(ckpt_path))

    rng = np.random.default_rng(args.seed + seat_id)
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        _freeze_bn(model)
        eg_perm = rng.permutation(eg_tr.n_states)
        for st in range(0, eg_tr.n_states, args.batch_size):
            eg_idx = eg_perm[st : st + args.batch_size]
            if len(eg_idx) < 4:
                continue
            anc_idx = rng.integers(0, anc_tr.n_states, size=len(eg_idx))

            z_e, x_e, eq, _rq, ow_e, _ = _gather_eg(eg_tr, eg_idx, x_row, device)
            z_a, x_a, _sc_a, ow_a, _ = _gather_anc(anc_tr, anc_idx, enc, x_row, device)

            p_e = model(z_e, x_e).squeeze(-1)
            l_eg_kl = _segmented_kl(p_e, eq, ow_e, len(eg_idx), args.tau)
            l_eg_mse = F.mse_loss(p_e, eq) * 20.0
            l_eg = l_eg_kl + 0.5 * l_eg_mse

            with torch.no_grad():
                ref_a = orig_model(z_a, x_a).squeeze(-1)
            p_a = model(z_a, x_a).squeeze(-1)
            l_a_kl = _segmented_kl(p_a, ref_a, ow_a, len(anc_idx), args.tau)
            l_a_mse = F.mse_loss(p_a, ref_a) * 20.0
            l_anc = l_a_kl + 0.5 * l_a_mse

            l_sp = sum(((p - orig_params[k]) ** 2).sum() for k, p in model.named_parameters() if k in orig_params)
            loss = l_eg + args.w_anc * l_anc + args.w_sp * l_sp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()

        m = eval_sft(model, orig_model, eg_va, anc_va, enc, x_row, device)
        el = time.perf_counter() - t0
        mark = ""
        if m["eg_regret"] < best_reg and m["anc_top1"] >= args.min_anc_top1:
            best_reg = m["eg_regret"]
            best_m = dict(m, epoch=ep)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(ckpt_path))
            mark = " *BEST*"
        print(
            f"[Ep {ep:02d}/{args.epochs}] EG Top1={100*m['eg_top1']:.2f}% (base {100*m['eg_base_top1']:.2f}%) "
            f"Regret={m['eg_regret']:.5f} (base {m['eg_base_regret']:.5f}) | "
            f"ANC Top1={100*m['anc_top1']:.2f}% ({el:.0f}s){mark}",
            flush=True,
        )

    (out_dir / f"{args.seat}_metrics.json").write_text(json.dumps({"base": base_m, "best": best_m}, indent=2) + "\n")
    print(f"DONE {args.seat}: best EG Regret {base_m['eg_regret']:.5f} -> {best_m['eg_regret']:.5f}, "
          f"EG Top1 {100*base_m['eg_top1']:.2f}% -> {100*best_m['eg_top1']:.2f}%, ANC Top1={100*best_m['anc_top1']:.2f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
