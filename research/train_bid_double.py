#!/usr/bin/env python3
"""Train Classic-Mode Bid17Net and Double20Net on `bid_shard_*.npz` (exact Classic bombs + spring)."""

from __future__ import annotations

import argparse
import glob
import json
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

from doudizhu_ai.bid_double_net import (
    Bid17Net,
    Double20Net,
    encode_bid17_counts,
    encode_double20_counts,
)


def load_bid_shards(args: argparse.Namespace, resnet_only: bool = True):
    data_dirs, val_shards = args.data_dirs, args.val_shards
    shards: list[str] = []
    for d in data_dirs:
        shards.extend(sorted(glob.glob(os.path.join(d, "bid_shard_*.npz"))))
    shards = sorted(shards)
    if len(shards) <= val_shards:
        raise RuntimeError(f"Only {len(shards)} bid shards found across {data_dirs}")
    # Hold out last val_shards from pool_v1 (or overall sorted list)
    train_sh = shards[:-val_shards]
    val_sh = shards[-val_shards:]
    record_split(args, train=train_sh, validation=val_sh)

    def _read(paths: list[str]):
        inits, wins, bombs, springs, pids = [], [], [], [], []
        for p in paths:
            z = np.load(p)
            pid = z["policy_id"]
            # Use pure ResNet (0) and Temp-ResNet (2) — exclude weaker ADP (1) for accurate Classic ResNet EV!
            mask = (pid != 1) if resnet_only else np.ones(len(pid), dtype=bool)
            inits.append(z["init_counts"][mask])
            wins.append(z["landlord_won"][mask])
            bombs.append(z["bombs"][mask])
            springs.append(z["spring"][mask])
            pids.append(pid[mask])
        init_c = np.concatenate(inits, axis=0)
        ll_won = np.concatenate(wins, axis=0).astype(np.float32)
        bm = np.concatenate(bombs, axis=0).astype(np.float32)
        sp = np.concatenate(springs, axis=0).astype(np.float32)
        pid_all = np.concatenate(pids, axis=0)
        # Weight pure ResNet (0) 1.0 and Temp-ResNet (2) 0.5
        weight = np.where(pid_all == 0, 1.0, 0.5).astype(np.float32)
        # Exact Classic per-farmer unit multiplier: 2^bombs * (2 if spring else 1), capped at 64 for stability
        mult = np.minimum(np.power(2.0, bm) * np.where(sp > 0.5, 2.0, 1.0), 64.0).astype(np.float32)
        signed_u = np.where(ll_won > 0.5, mult, -mult).astype(np.float32)
        log2_m = (bm + sp).astype(np.float32)
        return init_c, ll_won, signed_u, log2_m, weight

    return _read(train_sh), _read(val_sh), len(train_sh), len(val_sh)


def train_bid17(train_data, val_data, out_dir: Path, device: torch.device, epochs: int, bs: int, lr: float, dropout: float = 0.25, wd: float = 1e-3, c_hid: int = 64, c_out: int = 32, mlp_hid: int = 256, seed: int = 42):
    print("\n=== Training Bid17Net ===", flush=True)
    init_tr, won_tr, u_tr, _, w_tr = train_data
    init_va, won_va, u_va, _, w_va = val_data

    # Build role-labeled dataset:
    # role_flag=0 -> Landlord (init_counts[:, 0]), target=(+u, won)
    # role_flag=1 -> Farmer (init_counts[:, 1] and init_counts[:, 2]), target=(-u, 1-won)
    def _build(init_c, won, u, w):
        n = len(won)
        hands = np.concatenate([init_c[:, 0], init_c[:, 1], init_c[:, 2]], axis=0)
        is_ll = np.concatenate([np.ones(n), np.zeros(2 * n)], axis=0).astype(np.float32)
        t_adp = np.concatenate([u, -u, -u], axis=0).astype(np.float32)
        t_win = np.concatenate([won, 1.0 - won, 1.0 - won], axis=0).astype(np.float32)
        wt = np.concatenate([w, w * 0.5, w * 0.5], axis=0).astype(np.float32)
        r, g = encode_bid17_counts(hands)
        return r, g, is_ll, t_adp, t_win, wt

    r_tr, g_tr, ll_tr, adp_tr, win_tr, wt_tr = _build(init_tr, won_tr, u_tr, w_tr)
    r_va, g_va, ll_va, adp_va, win_va, wt_va = _build(init_va, won_va, u_va, w_va)
    print(f"Bid17 samples: train={len(ll_tr):,}, val={len(ll_va):,}", flush=True)

    model = Bid17Net(c_hid=c_hid, c_out=c_out, mlp_hid=mlp_hid, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)

    best_loss = float("inf")
    best_m = {}
    ckpt_path = out_dir / "bid17.ckpt"

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(ll_tr))
        for st in range(0, len(ll_tr), bs):
            idx = perm[st : st + bs]
            if len(idx) < 8:
                continue
            r = torch.from_numpy(r_tr[idx]).to(device)
            g = torch.from_numpy(g_tr[idx]).to(device)
            is_ll = torch.from_numpy(ll_tr[idx]).to(device)
            ta = torch.from_numpy(adp_tr[idx]).to(device)
            tw = torch.from_numpy(win_tr[idx]).to(device)
            wt = torch.from_numpy(wt_tr[idx]).to(device)

            out = model(r, g)
            pred_adp = torch.where(is_ll > 0.5, out[:, 0], out[:, 2])
            pred_wlog = torch.where(is_ll > 0.5, out[:, 1], out[:, 3])

            # Huber loss on ADP (robust to rare 32x/64x bomb outliers) + BCE on win prob
            loss_adp = (F.smooth_l1_loss(pred_adp, ta, beta=2.0, reduction="none") * wt).mean()
            loss_win = (F.binary_cross_entropy_with_logits(pred_wlog, tw, reduction="none") * wt).mean()
            loss = loss_adp + 2.0 * loss_win

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            preds = []
            for st in range(0, len(ll_va), 2048):
                r = torch.from_numpy(r_va[st : st + 2048]).to(device)
                g = torch.from_numpy(g_va[st : st + 2048]).to(device)
                preds.append(model(r, g).cpu().numpy())
            p = np.concatenate(preds, axis=0)

        ll_mask = ll_va > 0.5
        fm_mask = ~ll_mask
        # Exact MSE & R2 & Brier on pure ResNet val games (wt_va == 1.0 for LL, 0.5 for FM)
        ll_adp_mse = float(np.mean((p[ll_mask, 0] - adp_va[ll_mask]) ** 2))
        ll_adp_var = float(np.var(adp_va[ll_mask]))
        ll_r2 = 1.0 - ll_adp_mse / max(1e-8, ll_adp_var)
        ll_wp = 1.0 / (1.0 + np.exp(-np.clip(p[ll_mask, 1], -12, 12)))
        ll_brier = float(np.mean((ll_wp - win_va[ll_mask]) ** 2))
        ll_acc = float(np.mean((ll_wp >= 0.5) == (win_va[ll_mask] > 0.5)))

        fm_adp_mse = float(np.mean((p[fm_mask, 2] - adp_va[fm_mask]) ** 2))
        fm_r2 = 1.0 - fm_adp_mse / max(1e-8, float(np.var(adp_va[fm_mask])))
        fm_wp = 1.0 / (1.0 + np.exp(-np.clip(p[fm_mask, 3], -12, 12)))
        fm_brier = float(np.mean((fm_wp - win_va[fm_mask]) ** 2))

        val_obj = ll_adp_mse + fm_adp_mse + 10.0 * (ll_brier + fm_brier)
        mark = ""
        if val_obj < best_loss:
            best_loss = val_obj
            best_m = {
                "epoch": ep,
                "ll_r2": round(ll_r2, 4),
                "ll_brier": round(ll_brier, 4),
                "ll_acc": round(ll_acc, 4),
                "fm_r2": round(fm_r2, 4),
                "fm_brier": round(fm_brier, 4),
            }
            sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                  for k, v in model.state_dict().items()}
            torch.save({"config": model.config, "state_dict": sd, "val_metrics": best_m}, str(ckpt_path))
            mark = " *BEST*"
        if ep % 5 == 0 or ep == 1 or mark:
            print(
                f"  [Bid17 Ep {ep:02d}/{epochs}] LL R2={ll_r2:.4f} Brier={ll_brier:.4f} Acc={100*ll_acc:.1f}% "
                f"| FM R2={fm_r2:.4f} Brier={fm_brier:.4f}{mark}",
                flush=True,
            )
    return best_m


def train_double20(train_data, val_data, out_dir: Path, device: torch.device, epochs: int, bs: int, lr: float, dropout: float = 0.25, wd: float = 1e-3, c_hid: int = 64, c_out: int = 32, mlp_hid: int = 256, seed: int = 42):
    print("\n=== Training Double20Net ===", flush=True)
    init_tr, won_tr, u_tr, lm_tr, w_tr = train_data
    init_va, won_va, u_va, lm_va, w_va = val_data

    def _build(init_c, won, u, lm, w):
        n = len(won)
        ll20 = init_c[:, 0] + init_c[:, 3]
        d17 = init_c[:, 1]
        u17 = init_c[:, 2]
        bot = init_c[:, 3]
        hands = np.concatenate([ll20, d17, u17], axis=0)
        bots = np.concatenate([bot, bot, bot], axis=0)
        roles = np.concatenate([
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.int64),
            np.full(n, 2, dtype=np.int64),
        ])
        t_adp = np.concatenate([u, -u, -u], axis=0).astype(np.float32)
        t_win = np.concatenate([won, 1.0 - won, 1.0 - won], axis=0).astype(np.float32)
        t_lm = np.concatenate([lm, lm, lm], axis=0).astype(np.float32)
        wt = np.concatenate([w, w, w], axis=0).astype(np.float32)
        r, g = encode_double20_counts(hands, bots, roles)
        return r, g, roles, t_adp, t_win, t_lm, wt

    r_tr, g_tr, rl_tr, adp_tr, win_tr, lmt_tr, wt_tr = _build(init_tr, won_tr, u_tr, lm_tr, w_tr)
    r_va, g_va, rl_va, adp_va, win_va, lmt_va, wt_va = _build(init_va, won_va, u_va, lm_va, w_va)
    print(f"Double20 samples: train={len(rl_tr):,}, val={len(rl_va):,}", flush=True)

    model = Double20Net(c_hid=c_hid, c_out=c_out, mlp_hid=mlp_hid, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed + 100)

    best_loss = float("inf")
    best_m = {}
    ckpt_path = out_dir / "double20.ckpt"

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(rl_tr))
        for st in range(0, len(rl_tr), bs):
            idx = perm[st : st + bs]
            if len(idx) < 8:
                continue
            r = torch.from_numpy(r_tr[idx]).to(device)
            g = torch.from_numpy(g_tr[idx]).to(device)
            ta = torch.from_numpy(adp_tr[idx]).to(device)
            tw = torch.from_numpy(win_tr[idx]).to(device)
            tl = torch.from_numpy(lmt_tr[idx]).to(device)
            wt = torch.from_numpy(wt_tr[idx]).to(device)

            out = model(r, g)
            loss_adp = (F.smooth_l1_loss(out[:, 0], ta, beta=2.0, reduction="none") * wt).mean()
            loss_win = (F.binary_cross_entropy_with_logits(out[:, 1], tw, reduction="none") * wt).mean()
            loss_lm = (F.mse_loss(out[:, 2], tl, reduction="none") * wt).mean()
            loss = loss_adp + 2.0 * loss_win + 0.3 * loss_lm

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            preds = []
            for st in range(0, len(rl_va), 2048):
                r = torch.from_numpy(r_va[st : st + 2048]).to(device)
                g = torch.from_numpy(g_va[st : st + 2048]).to(device)
                preds.append(model(r, g).cpu().numpy())
            p = np.concatenate(preds, axis=0)

        m_res = {}
        tot_obj = 0.0
        for r_id, r_name in enumerate(("ll", "dn", "up")):
            mask = rl_va == r_id
            mse = float(np.mean((p[mask, 0] - adp_va[mask]) ** 2))
            r2 = 1.0 - mse / max(1e-8, float(np.var(adp_va[mask])))
            wp = 1.0 / (1.0 + np.exp(-np.clip(p[mask, 1], -12, 12)))
            brier = float(np.mean((wp - win_va[mask]) ** 2))
            acc = float(np.mean((wp >= 0.5) == (win_va[mask] > 0.5)))
            m_res[f"{r_name}_r2"] = round(r2, 4)
            m_res[f"{r_name}_brier"] = round(brier, 4)
            m_res[f"{r_name}_acc"] = round(acc, 4)
            tot_obj += mse + 10.0 * brier

        mark = ""
        if tot_obj < best_loss:
            best_loss = tot_obj
            best_m = {"epoch": ep, **m_res}
            sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                  for k, v in model.state_dict().items()}
            torch.save({"config": model.config, "state_dict": sd, "val_metrics": best_m}, str(ckpt_path))
            mark = " *BEST*"
        if ep % 5 == 0 or ep == 1 or mark:
            print(
                f"  [Double20 Ep {ep:02d}/{epochs}] "
                f"LL R2={m_res['ll_r2']:.4f} Acc={100*m_res['ll_acc']:.1f}% | "
                f"DN R2={m_res['dn_r2']:.4f} Acc={100*m_res['dn_acc']:.1f}% | "
                f"UP R2={m_res['up_r2']:.4f} Acc={100*m_res['up_acc']:.1f}%{mark}",
                flush=True,
            )
    return best_m


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-shards", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--c-hid", type=int, default=64)
    parser.add_argument("--c-out", type=int, default=32)
    parser.add_argument("--mlp-hid", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 8 or args.epochs < 1:
        parser.error("Training requires --batch-size >= 8 and --epochs >= 1")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    t0 = time.perf_counter()
    tr, va, n_tr, n_va = load_bid_shards(args)
    if len(tr[1]) * 3 < 8 or not len(va[1]):
        parser.error("Need at least eight seat samples for training and a non-empty validation split")
    print(f"Loaded {n_tr} train shards ({len(tr[1]):,} games), {n_va} val shards ({len(va[1]):,} games) in {time.perf_counter()-t0:.1f}s", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(epochs=args.epochs, bs=args.batch_size, lr=args.lr, dropout=args.dropout,
                  wd=args.weight_decay, c_hid=args.c_hid, c_out=args.c_out, mlp_hid=args.mlp_hid,
                  seed=args.seed)
    b17_m = train_bid17(tr, va, out_dir, device, **config)
    d20_m = train_double20(tr, va, out_dir, device, **config)

    summary = {"bid17": b17_m, "double20": d20_m, "train_games": int(len(tr[1])), "val_games": int(len(va[1]))}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
