#!/usr/bin/env python3
"""Train BeliefNetV1 on V100 GPU with Exact Constrained Joint DP Log-Likelihood.

Usage (on V100 via sbatch --partition=gpu --gres=gpu:1 --account=qmei0):
    venv_v100/bin/python research/train_belief.py \
        --data-dir /scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/data/pool_v1 \
        --out-dir /scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/checkpoints/belief_v1.0 \
        --export-npz weights/belief/belief_v1.npz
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

from doudizhu_ai.belief_net import (
    BeliefNetV1,
    build_features_batch_torch,
    exact_dp_joint_nll_torch,
    exact_dp_marginals_torch,
)


def load_shards(files: list[str]) -> dict[str, torch.Tensor]:
    """Load list of belief_shard_*.npz files into compact uint8 CPU tensors."""
    keys = ("seat", "my_hand", "played", "bottom", "seq32", "cards_left", "opp0", "opp1")
    bufs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for f in files:
        d = np.load(f)
        for k in keys:
            bufs[k].append(d[k])
    out = {k: torch.from_numpy(np.concatenate(bufs[k], axis=0)) for k in keys}
    return out


@torch.no_grad()
def evaluate_dataset(
    model: BeliefNetV1 | None,
    data: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 2048,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Evaluate model (or uniform baseline if model is None) on held-out shards."""
    if model is not None:
        model.eval()
    N = data["seat"].shape[0]

    joint_nll_sum = 0.0
    joint_cnt = 0

    marg_nll_sum = 0.0
    marg_rank_cnt = 0

    card_brier_sum = 0.0
    card_cnt = 0

    # Top-card trackers: ranks 14 (RJ), 13 (BJ), 12 (2), 11 (A)
    top_ranks = {14: "rj", 13: "bj", 12: "two", 11: "ace"}
    top_acc_num = {r: 0.0 for r in top_ranks}
    top_brier_sum = {r: 0.0 for r in top_ranks}
    top_nll_sum = {r: 0.0 for r in top_ranks}
    top_cnt = {r: 0 for r in top_ranks}

    # Pass-on-high-single subset (opp0 or opp1 has pass_single_above > 0 on RJ or BJ)
    pass_rj_acc = 0.0
    pass_rj_brier = 0.0
    pass_rj_cnt = 0
    pass_bj_acc = 0.0
    pass_bj_brier = 0.0
    pass_bj_cnt = 0

    k_vals = torch.arange(5, device=device, dtype=torch.float32).view(1, 1, 5)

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
        locked0 = torch.minimum(locked0, free_pool + locked0)  # already exact in data
        free0 = torch.clamp(opp0 - locked0, min=0, max=4)

        # Keep only nontrivial split states (need0 > 0 and need1 > 0)
        nontriv = (need0 > 0) & (need1 > 0)
        if not torch.any(nontriv):
            continue

        if model is None:
            delta = torch.zeros((end - start, 15, 5), device=device, dtype=torch.float32)
        else:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                delta = model(seq_x, static_x).float() * float(temperature)

        nll = exact_dp_joint_nll_torch(delta, free_pool, free0, need0)
        joint_nll_sum += float(nll[nontriv].sum().item())
        joint_cnt += int(nontriv.sum().item())

        marginals, _ = exact_dp_marginals_torch(delta, free_pool, need0)  # (B, 15, 5)

        # Rank-level mask: nontrivial state AND free_pool[r] >= 1
        rmask = nontriv.unsqueeze(1) & (free_pool >= 1)  # (B, 15)
        p_true = marginals.gather(dim=2, index=free0.unsqueeze(2)).squeeze(2)
        nll_r = -torch.log(torch.clamp(p_true, min=1e-7))
        marg_nll_sum += float(nll_r[rmask].sum().item())
        marg_rank_cnt += int(rmask.sum().item())

        # Per-card Brier: compare predicted fraction E[k_r]/u_r vs true k_r/u_r, weighted by u_r
        exp_k = (marginals * k_vals).sum(dim=2)  # (B, 15)
        u_f = torch.clamp(free_pool.float(), min=1.0)
        p_frac = exp_k / u_f
        y_frac = free0.float() / u_f
        brier_r = (p_frac - y_frac) ** 2
        card_brier_sum += float((brier_r * free_pool.float())[rmask].sum().item())
        card_cnt += int(free_pool[rmask].sum().item())

        # Top-card metrics
        # Extract pass_single_above from static_x (rank_f is first 450 dims -> (B, 15, 30), cols 24,25)
        rank_f = static_x[:, :450].view(-1, 15, 30)
        has_pass_single = (rank_f[:, :, 24] > 0.0) | (rank_f[:, :, 25] > 0.0)

        for r in top_ranks:
            m_r = rmask[:, r]
            cnt_r = int(m_r.sum().item())
            if cnt_r == 0:
                continue
            top_cnt[r] += cnt_r
            top_nll_sum[r] += float(nll_r[m_r, r].sum().item())
            top_brier_sum[r] += float(brier_r[m_r, r].sum().item())
            if r in (13, 14):
                # Binary single-copy card: accuracy of argmax P(k=1) >= 0.5
                pred1 = marginals[m_r, r, 1] >= 0.5
                acc = (pred1 == (free0[m_r, r] == 1)).float()
                top_acc_num[r] += float(acc.sum().item())

                pm = m_r & has_pass_single[:, r]
                pc = int(pm.sum().item())
                if pc > 0:
                    p_acc = ((marginals[pm, r, 1] >= 0.5) == (free0[pm, r] == 1)).float().sum().item()
                    p_br = float(brier_r[pm, r].sum().item())
                    if r == 14:
                        pass_rj_acc += p_acc
                        pass_rj_brier += p_br
                        pass_rj_cnt += pc
                    else:
                        pass_bj_acc += p_acc
                        pass_bj_brier += p_br
                        pass_bj_cnt += pc
            else:
                # Multi-copy card (2 or A): exact count argmax accuracy
                pred_k = marginals[m_r, r, :].argmax(dim=1)
                top_acc_num[r] += float((pred_k == free0[m_r, r]).float().sum().item())

    out: dict[str, float] = {
        "n_states": float(joint_cnt),
        "joint_nll": joint_nll_sum / max(1, joint_cnt),
        "marg_nll": marg_nll_sum / max(1, marg_rank_cnt),
        "card_brier": card_brier_sum / max(1, card_cnt),
    }
    for r, name in top_ranks.items():
        c = max(1, top_cnt[r])
        out[f"{name}_acc"] = top_acc_num[r] / c
        out[f"{name}_brier"] = top_brier_sum[r] / c
        out[f"{name}_nll"] = top_nll_sum[r] / c
    out["pass_rj_acc"] = pass_rj_acc / max(1, pass_rj_cnt)
    out["pass_rj_brier"] = pass_rj_brier / max(1, pass_rj_cnt)
    out["pass_rj_cnt"] = float(pass_rj_cnt)
    out["pass_bj_acc"] = pass_bj_acc / max(1, pass_bj_cnt)
    out["pass_bj_brier"] = pass_bj_brier / max(1, pass_bj_cnt)
    out["pass_bj_cnt"] = float(pass_bj_cnt)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Train BeliefNetV1 on V100")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--export-npz", default=None)
    parser.add_argument("--val-shards", type=int, default=4)
    parser.add_argument("--t-ch", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=320)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--delta-reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    all_shards = sorted(glob.glob(str(Path(args.data_dir) / "belief_shard_*.npz")))
    if len(all_shards) <= args.val_shards:
        raise RuntimeError(f"Expected > {args.val_shards} shards in {args.data_dir}, found {len(all_shards)}")
    train_files = all_shards[: -args.val_shards]
    val_files = all_shards[-args.val_shards :]
    print(f"Shards: {len(train_files)} train, {len(val_files)} val ({Path(val_files[0]).name}..{Path(val_files[-1]).name})", flush=True)

    t0 = time.perf_counter()
    train_data = load_shards(train_files)
    val_data = load_shards(val_files)
    n_train = train_data["seat"].shape[0]
    n_val = val_data["seat"].shape[0]
    print(f"Loaded {n_train:,} train and {n_val:,} val samples in {time.perf_counter() - t0:.1f}s", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate exact uniform baseline on held-out val shards
    unif_metrics = evaluate_dataset(None, val_data, device, batch_size=args.batch_size)
    print(
        f"[Uniform Val] joint_nll={unif_metrics['joint_nll']:.4f}, marg_nll={unif_metrics['marg_nll']:.4f}, "
        f"brier={unif_metrics['card_brier']:.4f}, RJ_acc={unif_metrics['rj_acc']*100:.2f}%, "
        f"BJ_acc={unif_metrics['bj_acc']*100:.2f}%, 2_brier={unif_metrics['two_brier']:.4f}, "
        f"pass_RJ_acc={unif_metrics['pass_rj_acc']*100:.2f}% (n={int(unif_metrics['pass_rj_cnt'])})",
        flush=True,
    )

    model = BeliefNetV1(
        t_ch=args.t_ch, hidden=args.hidden, n_blocks=args.n_blocks, dropout=args.dropout
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BeliefNetV1(t_ch={args.t_ch}, hidden={args.hidden}, n_blocks={args.n_blocks}): {n_params:,} params ({n_params*2/1e6:.2f} MB fp16)", flush=True)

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
                delta = model(seq_x, static_x)
            # Exact DP loss in fp32 for full log-sum-exp precision
            delta_f32 = delta.float()
            nll = exact_dp_joint_nll_torch(delta_f32, free_pool, free0, need0)
            loss_nll = nll[nontriv].mean()
            loss = loss_nll + args.delta_reg * (delta_f32 ** 2).mean()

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
        val_m = evaluate_dataset(model, val_data, device, batch_size=args.batch_size)
        ep_sec = time.perf_counter() - ep_t0
        bits_gain = (unif_metrics["joint_nll"] - val_m["joint_nll"]) / math.log(2.0)
        lr_now = scheduler.get_last_lr()[0]

        rec = {
            "epoch": epoch,
            "lr": lr_now,
            "train_joint_nll": round(tr_nll, 5),
            "val_joint_nll": round(val_m["joint_nll"], 5),
            "bits_gain": round(bits_gain, 4),
            "val_marg_nll": round(val_m["marg_nll"], 5),
            "val_brier": round(val_m["card_brier"], 5),
            "rj_acc": round(val_m["rj_acc"], 5),
            "bj_acc": round(val_m["bj_acc"], 5),
            "two_brier": round(val_m["two_brier"], 5),
            "ace_brier": round(val_m["ace_brier"], 5),
            "pass_rj_acc": round(val_m["pass_rj_acc"], 5),
            "pass_bj_acc": round(val_m["pass_bj_acc"], 5),
            "sec": round(ep_sec, 1),
        }
        history.append(rec)

        improved = val_m["joint_nll"] < best_val_nll
        mark = "*" if improved else " "
        print(
            f"Ep {epoch:02d}/{args.epochs} ({ep_sec:4.1f}s) lr={lr_now:.2e} | "
            f"tr={tr_nll:.4f} val={val_m['joint_nll']:.4f} (+{bits_gain:.3f} bits) | "
            f"marg={val_m['marg_nll']:.4f} brier={val_m['card_brier']:.4f} | "
            f"RJ={val_m['rj_acc']*100:.2f}% BJ={val_m['bj_acc']*100:.2f}% "
            f"pRJ={val_m['pass_rj_acc']*100:.2f}% pBJ={val_m['pass_bj_acc']*100:.2f}% {mark}",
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
                    },
                    "epoch": epoch,
                    "val_metrics": val_m,
                },
                out_dir / "best.pt",
            )

    # Reload best checkpoint and calibrate temperature on val
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_t = 1.0
    best_t_nll = best_val_nll
    for cand_t in (0.85, 0.90, 0.95, 1.0, 1.05, 1.10):
        tm = evaluate_dataset(model, val_data, device, batch_size=args.batch_size, temperature=cand_t)
        if tm["joint_nll"] < best_t_nll:
            best_t_nll = tm["joint_nll"]
            best_t = cand_t
            best_metrics = dict(tm)
    print(f"Calibrated temperature T={best_t:.2f} -> val_joint_nll={best_t_nll:.5f}", flush=True)

    # Export compact fp16 NumPy runtime weights
    npz_out = out_dir / "belief_v1.npz"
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
        "uniform_val": unif_metrics,
        "best_val": best_metrics,
        "bits_gain_vs_uniform": round((unif_metrics["joint_nll"] - best_metrics["joint_nll"]) / math.log(2.0), 4),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_dir / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
