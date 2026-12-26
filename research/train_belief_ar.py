#!/usr/bin/env python3
"""Train BeliefNetAR (v1.1 Autoregressive Rank-by-Rank Belief Net) on V100 GPU.

Usage (V100 ONLY: --partition=gpu --gres=gpu:1 --account=qmei0):
    venv_v100/bin/python research/train_belief_ar.py \
        --data-dir /scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/data/pool_v1 \
        --out-dir /scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/checkpoints/belief_v1.1_ar \
        --export-npz weights/belief/belief_v1_1_ar.npz
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.belief_ar import BeliefNetAR
from doudizhu_ai.belief_net import build_features_batch_torch
from research.train_belief import load_shards


@torch.no_grad()
def evaluate_ar(
    model: BeliefNetAR,
    data: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 2048,
    temperature: float = 1.0,
    mc_samples: int = 16,
    compute_mc: bool = True,
) -> dict[str, float]:
    model.eval()
    N = data["seat"].shape[0]

    joint_nll_sum = 0.0
    joint_cnt = 0

    # Exact RJ (step 0) metrics + MC marginal metrics for all ranks
    rj_acc_sum = 0.0
    rj_brier_sum = 0.0
    rj_cnt = 0
    pass_rj_acc = 0.0
    pass_rj_cnt = 0

    bj_acc_sum = 0.0
    bj_brier_sum = 0.0
    bj_cnt = 0
    pass_bj_acc = 0.0
    pass_bj_cnt = 0

    card_brier_sum = 0.0
    card_cnt = 0
    two_brier_sum = 0.0
    two_cnt = 0
    ace_brier_sum = 0.0
    ace_cnt = 0

    # Rocket joint accuracy (when both RJ and BJ are unseen & free!)
    rocket_both_brier = 0.0
    rocket_cnt = 0

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        seat = data["seat"][start:end].to(device, dtype=torch.long, non_blocking=True)
        my_hand = data["my_hand"][start:end].to(device, dtype=torch.long, non_blocking=True)
        played = data["played"][start:end].to(device, dtype=torch.long, non_blocking=True)
        bottom = data["bottom"][start:end].to(device, dtype=torch.long, non_blocking=True)
        seq32 = data["seq32"][start:end].to(device, dtype=torch.long, non_blocking=True)
        cards_left = data["cards_left"][start:end].to(device, dtype=torch.long, non_blocking=True)
        opp0 = data["opp0"][start:end].to(device, dtype=torch.long, non_blocking=True)

        seq_x, static_x, free_pool, need0, need1 = build_features_batch_torch(
            seat, my_hand, played, bottom, seq32, cards_left
        )
        locked0 = torch.where(((seat + 1) % 3 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
        free0 = torch.clamp(opp0 - locked0, min=0, max=4)
        nontriv = (need0 > 0) & (need1 > 0)
        if not torch.any(nontriv):
            continue

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            nll, _, step0_probs = model.forward_teacher_forced(
                seq_x, static_x, free_pool, free0, need0, temperature=temperature
            )
        joint_nll_sum += float(nll[nontriv].sum().item())
        joint_cnt += int(nontriv.sum().item())

        rank_f = static_x[:, :450].view(-1, 15, 30)
        has_pass_single = (rank_f[:, :, 24] > 0.0) | (rank_f[:, :, 25] > 0.0)

        # Exact RJ (rank 14, step 0)
        m_rj = nontriv & (free_pool[:, 14] == 1)
        if torch.any(m_rj):
            p_rj = step0_probs[m_rj, 1]
            y_rj = (free0[m_rj, 14] == 1).float()
            rj_acc_sum += float(((p_rj >= 0.5) == (y_rj > 0.5)).float().sum().item())
            rj_brier_sum += float(((p_rj - y_rj) ** 2).sum().item())
            rj_cnt += int(m_rj.sum().item())

            pm = m_rj & has_pass_single[:, 14]
            if torch.any(pm):
                pass_rj_acc += float(((step0_probs[pm, 1] >= 0.5) == (free0[pm, 14] == 1)).float().sum().item())
                pass_rj_cnt += int(pm.sum().item())

        if compute_mc:
            samps = model.sample_batch_torch(
                seq_x, static_x, free_pool, need0, n_samples=mc_samples, temperature=temperature
            ).float()  # (B, K, 15)
            exp_k = samps.mean(dim=1)  # (B, 15)
            rmask = nontriv.unsqueeze(1) & (free_pool >= 1)
            u_f = torch.clamp(free_pool.float(), min=1.0)
            p_frac = exp_k / u_f
            y_frac = free0.float() / u_f
            brier_r = (p_frac - y_frac) ** 2
            card_brier_sum += float((brier_r * free_pool.float())[rmask].sum().item())
            card_cnt += int(free_pool[rmask].sum().item())

            m_bj = nontriv & (free_pool[:, 13] == 1)
            if torch.any(m_bj):
                p_bj = p_frac[m_bj, 13]
                y_bj = (free0[m_bj, 13] == 1).float()
                bj_acc_sum += float(((p_bj >= 0.5) == (y_bj > 0.5)).float().sum().item())
                bj_brier_sum += float(((p_bj - y_bj) ** 2).sum().item())
                bj_cnt += int(m_bj.sum().item())
                pm_bj = m_bj & has_pass_single[:, 13]
                if torch.any(pm_bj):
                    pass_bj_acc += float(((p_frac[pm_bj, 13] >= 0.5) == (free0[pm_bj, 13] == 1)).float().sum().item())
                    pass_bj_cnt += int(pm_bj.sum().item())

            m_two = nontriv & (free_pool[:, 12] >= 1)
            if torch.any(m_two):
                two_brier_sum += float(brier_r[m_two, 12].sum().item())
                two_cnt += int(m_two.sum().item())

            m_ace = nontriv & (free_pool[:, 11] >= 1)
            if torch.any(m_ace):
                ace_brier_sum += float(brier_r[m_ace, 11].sum().item())
                ace_cnt += int(m_ace.sum().item())

            # Rocket joint indicator: both RJ & BJ in free_pool -> P(opp0 holds rocket)
            m_rk = nontriv & (free_pool[:, 14] == 1) & (free_pool[:, 13] == 1)
            if torch.any(m_rk):
                p_rk = ((samps[m_rk, :, 14] == 1) & (samps[m_rk, :, 13] == 1)).float().mean(dim=1)
                y_rk = ((free0[m_rk, 14] == 1) & (free0[m_rk, 13] == 1)).float()
                rocket_both_brier += float(((p_rk - y_rk) ** 2).sum().item())
                rocket_cnt += int(m_rk.sum().item())

    out = {
        "n_states": float(joint_cnt),
        "joint_nll": joint_nll_sum / max(1, joint_cnt),
        "rj_acc": rj_acc_sum / max(1, rj_cnt),
        "rj_brier": rj_brier_sum / max(1, rj_cnt),
        "pass_rj_acc": pass_rj_acc / max(1, pass_rj_cnt),
    }
    if compute_mc:
        out.update(
            {
                "card_brier": card_brier_sum / max(1, card_cnt),
                "bj_acc": bj_acc_sum / max(1, bj_cnt),
                "bj_brier": bj_brier_sum / max(1, bj_cnt),
                "pass_bj_acc": pass_bj_acc / max(1, pass_bj_cnt),
                "two_brier": two_brier_sum / max(1, two_cnt),
                "ace_brier": ace_brier_sum / max(1, ace_cnt),
                "rocket_brier": rocket_both_brier / max(1, rocket_cnt),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Train BeliefNetAR (v1.1) on V100")
    parser.add_argument("--data-dirs", nargs="+", required=True, help="One or more directories with belief_shard_*.npz")
    parser.add_argument("--val-dir", default=None, help="Directory whose last --val-shards are locked val (defaults to data_dirs[0])")
    parser.add_argument("--val-shards", type=int, default=4)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--export-npz", default=None)
    parser.add_argument("--t-ch", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=320)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--d-ar", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--delta-reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    val_dir = args.val_dir or args.data_dirs[0]
    val_candidates = sorted(glob.glob(str(Path(val_dir) / "belief_shard_*.npz")))
    val_files = val_candidates[-args.val_shards :]
    val_set = set(str(Path(p).resolve()) for p in val_files)

    train_files: list[str] = []
    for ddir in args.data_dirs:
        for p in sorted(glob.glob(str(Path(ddir) / "belief_shard_*.npz"))):
            if str(Path(p).resolve()) not in val_set:
                train_files.append(p)
    print(f"Shards: {len(train_files)} train, {len(val_files)} val (locked)", flush=True)

    t0 = time.perf_counter()
    train_data = load_shards(train_files)
    val_data = load_shards(val_files)
    n_train = train_data["seat"].shape[0]
    n_val = val_data["seat"].shape[0]
    print(f"Loaded {n_train:,} train and {n_val:,} val samples in {time.perf_counter() - t0:.1f}s", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = BeliefNetAR(
        t_ch=args.t_ch,
        hidden=args.hidden,
        n_blocks=args.n_blocks,
        d_ar=args.d_ar,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"BeliefNetAR(t_ch={args.t_ch}, hidden={args.hidden}, n_blocks={args.n_blocks}, d_ar={args.d_ar}): "
        f"{n_params:,} params ({n_params*2/1e6:.2f} MB fp16)",
        flush=True,
    )

    # Exact uniform reference (temperature=0.0 -> pure hypergeometric)
    unif_m = evaluate_ar(model, val_data, device, batch_size=args.batch_size, temperature=0.0, compute_mc=True)
    print(
        f"[Uniform Val] joint_nll={unif_m['joint_nll']:.4f}, brier={unif_m['card_brier']:.4f}, "
        f"RJ={unif_m['rj_acc']*100:.2f}%, BJ={unif_m['bj_acc']*100:.2f}%, rocket_brier={unif_m['rocket_brier']:.4f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(100, total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_nll = float("inf")
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        perm = torch.from_numpy(rng.permutation(n_train))
        tr_loss_sum = 0.0
        tr_cnt = 0

        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            seat = train_data["seat"][idx].to(device, dtype=torch.long, non_blocking=True)
            my_hand = train_data["my_hand"][idx].to(device, dtype=torch.long, non_blocking=True)
            played = train_data["played"][idx].to(device, dtype=torch.long, non_blocking=True)
            bottom = train_data["bottom"][idx].to(device, dtype=torch.long, non_blocking=True)
            seq32 = train_data["seq32"][idx].to(device, dtype=torch.long, non_blocking=True)
            cards_left = train_data["cards_left"][idx].to(device, dtype=torch.long, non_blocking=True)
            opp0 = train_data["opp0"][idx].to(device, dtype=torch.long, non_blocking=True)

            seq_x, static_x, free_pool, need0, need1 = build_features_batch_torch(
                seat, my_hand, played, bottom, seq32, cards_left
            )
            locked0 = torch.where(((seat + 1) % 3 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
            free0 = torch.clamp(opp0 - locked0, min=0, max=4)
            nontriv = (need0 > 0) & (need1 > 0)
            if not torch.any(nontriv):
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                nll, delta_all, _ = model.forward_teacher_forced(seq_x, static_x, free_pool, free0, need0)
            loss_nll = nll[nontriv].mean()
            loss = loss_nll + args.delta_reg * (delta_all ** 2).mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs_n = int(nontriv.sum().item())
            tr_loss_sum += float(loss_nll.item()) * bs_n
            tr_cnt += bs_n

        tr_nll = tr_loss_sum / max(1, tr_cnt)
        # Full MC evaluation every 5 epochs + epoch 1 + final epoch; fast exact NLL+RJ every epoch
        do_mc = (epoch == 1) or (epoch % 5 == 0) or (epoch == args.epochs)
        val_m = evaluate_ar(model, val_data, device, batch_size=args.batch_size, compute_mc=do_mc)
        ep_sec = time.perf_counter() - ep_t0
        bits_gain = (unif_m["joint_nll"] - val_m["joint_nll"]) / math.log(2.0)
        lr_now = scheduler.get_last_lr()[0]

        rec = {
            "epoch": epoch,
            "lr": lr_now,
            "train_joint_nll": round(tr_nll, 5),
            "val_joint_nll": round(val_m["joint_nll"], 5),
            "bits_gain": round(bits_gain, 4),
            "rj_acc": round(val_m["rj_acc"], 5),
            "pass_rj_acc": round(val_m["pass_rj_acc"], 5),
            "sec": round(ep_sec, 1),
        }
        if do_mc:
            rec.update(
                {
                    "val_brier": round(val_m["card_brier"], 5),
                    "bj_acc": round(val_m["bj_acc"], 5),
                    "pass_bj_acc": round(val_m["pass_bj_acc"], 5),
                    "rocket_brier": round(val_m["rocket_brier"], 5),
                }
            )
        history.append(rec)

        improved = val_m["joint_nll"] < best_val_nll
        mark = "*" if improved else " "
        extra = (
            f" | brier={val_m['card_brier']:.4f} BJ={val_m['bj_acc']*100:.2f}% "
            f"pBJ={val_m['pass_bj_acc']*100:.2f}% rkBr={val_m['rocket_brier']:.4f}"
            if do_mc
            else ""
        )
        print(
            f"Ep {epoch:02d}/{args.epochs} ({ep_sec:4.1f}s) lr={lr_now:.2e} | "
            f"tr={tr_nll:.4f} val={val_m['joint_nll']:.4f} (+{bits_gain:.3f} bits) | "
            f"RJ={val_m['rj_acc']*100:.2f}% pRJ={val_m['pass_rj_acc']*100:.2f}%{extra} {mark}",
            flush=True,
        )

        if improved:
            best_val_nll = val_m["joint_nll"]
            best_metrics = dict(val_m)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "t_ch": args.t_ch,
                        "hidden": args.hidden,
                        "n_blocks": args.n_blocks,
                        "d_ar": args.d_ar,
                    },
                    "epoch": epoch,
                    "val_metrics": val_m,
                },
                out_dir / "best.pt",
            )

    # Reload best and calibrate temperature + full MC evaluation
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_t = 1.0
    best_t_nll = best_val_nll
    for cand_t in (0.90, 0.95, 1.0, 1.05, 1.10):
        tm = evaluate_ar(model, val_data, device, batch_size=args.batch_size, temperature=cand_t, compute_mc=False)
        if tm["joint_nll"] < best_t_nll:
            best_t_nll = tm["joint_nll"]
            best_t = cand_t
    best_metrics = evaluate_ar(
        model, val_data, device, batch_size=args.batch_size, temperature=best_t, mc_samples=32, compute_mc=True
    )
    print(
        f"Calibrated T={best_t:.2f} -> val_joint_nll={best_metrics['joint_nll']:.5f} "
        f"(+{(unif_m['joint_nll']-best_metrics['joint_nll'])/math.log(2):.3f} bits), "
        f"brier={best_metrics['card_brier']:.4f}, RJ={best_metrics['rj_acc']*100:.2f}%, "
        f"BJ={best_metrics['bj_acc']*100:.2f}%, rocket_brier={best_metrics['rocket_brier']:.4f}",
        flush=True,
    )

    npz_out = out_dir / "belief_ar.npz"
    model.export_numpy_weights(npz_out, fp16=True, temperature=best_t)
    size_mb = npz_out.stat().st_size / (1024 * 1024)
    print(f"Exported compact NumPy weights to {npz_out} ({size_mb:.2f} MB compressed)", flush=True)
    if args.export_npz:
        model.export_numpy_weights(args.export_npz, fp16=True, temperature=best_t)
        print(f"Copied runtime weights to {args.export_npz}", flush=True)

    summary = {
        "config": vars(args),
        "n_params": n_params,
        "npz_size_mb": round(size_mb, 3),
        "calibrated_temperature": best_t,
        "uniform_val": unif_m,
        "best_val": best_metrics,
        "bits_gain_vs_uniform": round((unif_m["joint_nll"] - best_metrics["joint_nll"]) / math.log(2.0), 4),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_dir / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
