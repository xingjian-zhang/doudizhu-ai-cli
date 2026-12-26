#!/usr/bin/env python3
"""Two-stage V100 trainer for BeliefNetARV3 (v1.4: Tactical Matrix + 4-Head Rank Self-Attention).

Stage 1: Train on full 5.64M states (pool_v1 + belief_pool_v2 + belief_pool_resnet).
Stage 2: High-skill ResNet-family polish on 1.54M belief_pool_resnet states.
Evaluates simultaneously on BOTH locked Mixed-Pool Val (84k) AND locked High-Skill ResNet Val (88k).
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

from doudizhu_ai.belief_ar_v3 import BeliefNetARV3, build_features_v3_batch_torch
from doudizhu_ai.belief_ar_v4 import BeliefNetARV4
from doudizhu_ai.belief_transformer import BeliefNetTransformer
from research.train_belief import load_shards


@torch.no_grad()
def evaluate_v3(
    model: BeliefNetARV3,
    data: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 2048,
    temperature: float = 1.0,
    mc_samples: int = 16,
    compute_mc: bool = False,
) -> dict[str, float]:
    model.eval()
    N = data["seat"].shape[0]
    joint_nll_sum = rj_acc_sum = pass_rj_acc = 0.0
    joint_cnt = rj_cnt = pass_rj_cnt = 0
    card_brier_sum = bj_acc_sum = pass_bj_acc = rocket_brier_sum = 0.0
    card_cnt = bj_cnt = pass_bj_cnt = rocket_cnt = 0

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        seat = data["seat"][start:end].to(device, dtype=torch.long, non_blocking=True)
        my_hand = data["my_hand"][start:end].to(device, dtype=torch.long, non_blocking=True)
        played = data["played"][start:end].to(device, dtype=torch.long, non_blocking=True)
        bottom = data["bottom"][start:end].to(device, dtype=torch.long, non_blocking=True)
        seq32 = data["seq32"][start:end].to(device, dtype=torch.long, non_blocking=True)
        cards_left = data["cards_left"][start:end].to(device, dtype=torch.long, non_blocking=True)
        opp0 = data["opp0"][start:end].to(device, dtype=torch.long, non_blocking=True)

        seq_x, rank_x, glob_x, free_pool, need0, need1 = build_features_v3_batch_torch(
            seat, my_hand, played, bottom, seq32, cards_left
        )
        locked0 = torch.where(((seat + 1) % 3 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
        free0 = torch.clamp(opp0 - locked0, min=0, max=4)
        nontriv = (need0 > 0) & (need1 > 0)
        if not torch.any(nontriv):
            continue

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            nll, _, step0_probs = model.forward_teacher_forced(
                seq_x, rank_x, glob_x, free_pool, free0, need0, temperature=temperature
            )
        joint_nll_sum += float(nll[nontriv].sum().item())
        joint_cnt += int(nontriv.sum().item())

        has_pass_single = (rank_x[:, 24, :] > 0.0) | (rank_x[:, 25, :] > 0.0)
        m_rj = nontriv & (free_pool[:, 14] == 1)
        if torch.any(m_rj):
            rj_acc_sum += float(((step0_probs[m_rj, 1] >= 0.5) == (free0[m_rj, 14] == 1)).float().sum().item())
            rj_cnt += int(m_rj.sum().item())
            pm = m_rj & has_pass_single[:, 14]
            if torch.any(pm):
                pass_rj_acc += float(((step0_probs[pm, 1] >= 0.5) == (free0[pm, 14] == 1)).float().sum().item())
                pass_rj_cnt += int(pm.sum().item())

        if compute_mc:
            samps = model.sample_batch_torch(
                seq_x, rank_x, glob_x, free_pool, need0, n_samples=mc_samples, temperature=temperature
            ).float()
            exp_k = samps.mean(dim=1)
            rmask = nontriv.unsqueeze(1) & (free_pool >= 1)
            u_f = torch.clamp(free_pool.float(), min=1.0)
            p_frac = exp_k / u_f
            y_frac = free0.float() / u_f
            brier_r = (p_frac - y_frac) ** 2
            card_brier_sum += float((brier_r * free_pool.float())[rmask].sum().item())
            card_cnt += int(free_pool[rmask].sum().item())

            m_bj = nontriv & (free_pool[:, 13] == 1)
            if torch.any(m_bj):
                bj_acc_sum += float(((p_frac[m_bj, 13] >= 0.5) == (free0[m_bj, 13] == 1)).float().sum().item())
                bj_cnt += int(m_bj.sum().item())
                pm_bj = m_bj & has_pass_single[:, 13]
                if torch.any(pm_bj):
                    pass_bj_acc += float(((p_frac[pm_bj, 13] >= 0.5) == (free0[pm_bj, 13] == 1)).float().sum().item())
                    pass_bj_cnt += int(pm_bj.sum().item())

            m_rk = nontriv & (free_pool[:, 14] == 1) & (free_pool[:, 13] == 1)
            if torch.any(m_rk):
                p_rk = ((samps[m_rk, :, 14] == 1) & (samps[m_rk, :, 13] == 1)).float().mean(dim=1)
                y_rk = ((free0[m_rk, 14] == 1) & (free0[m_rk, 13] == 1)).float()
                rocket_brier_sum += float(((p_rk - y_rk) ** 2).sum().item())
                rocket_cnt += int(m_rk.sum().item())

    out = {
        "joint_nll": joint_nll_sum / max(1, joint_cnt),
        "rj_acc": rj_acc_sum / max(1, rj_cnt),
        "pass_rj_acc": pass_rj_acc / max(1, pass_rj_cnt),
    }
    if compute_mc:
        out.update(
            {
                "card_brier": card_brier_sum / max(1, card_cnt),
                "bj_acc": bj_acc_sum / max(1, bj_cnt),
                "pass_bj_acc": pass_bj_acc / max(1, pass_bj_cnt),
                "rocket_brier": rocket_brier_sum / max(1, rocket_cnt),
            }
        )
    return out


def _train_stage(
    model: BeliefNetARV3,
    train_data: dict[str, torch.Tensor],
    val_mix: dict[str, torch.Tensor],
    val_res: dict[str, torch.Tensor],
    device: torch.device,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    delta_reg: float,
    seed: int,
    stage_name: str,
    best_res_nll: float,
) -> float:
    n_train = train_data["seat"].shape[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(150, total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        perm = torch.from_numpy(rng.permutation(n_train))
        tr_sum = 0.0
        tr_cnt = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            seat = train_data["seat"][idx].to(device, dtype=torch.long, non_blocking=True)
            my_hand = train_data["my_hand"][idx].to(device, dtype=torch.long, non_blocking=True)
            played = train_data["played"][idx].to(device, dtype=torch.long, non_blocking=True)
            bottom = train_data["bottom"][idx].to(device, dtype=torch.long, non_blocking=True)
            seq32 = train_data["seq32"][idx].to(device, dtype=torch.long, non_blocking=True)
            cards_left = train_data["cards_left"][idx].to(device, dtype=torch.long, non_blocking=True)
            opp0 = train_data["opp0"][idx].to(device, dtype=torch.long, non_blocking=True)

            seq_x, rank_x, glob_x, free_pool, need0, need1 = build_features_v3_batch_torch(
                seat, my_hand, played, bottom, seq32, cards_left
            )
            locked0 = torch.where(((seat + 1) % 3 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
            free0 = torch.clamp(opp0 - locked0, min=0, max=4)
            nontriv = (need0 > 0) & (need1 > 0)
            if not torch.any(nontriv):
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                nll, delta_all, _ = model.forward_teacher_forced(
                    seq_x, rank_x, glob_x, free_pool, free0, need0
                )
            loss_nll = nll[nontriv].mean()
            loss = loss_nll + delta_reg * (delta_all ** 2).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bn = int(nontriv.sum().item())
            tr_sum += float(loss_nll.item()) * bn
            tr_cnt += bn

        tr_nll = tr_sum / max(1, tr_cnt)
        mm = evaluate_v3(model, val_mix, device, batch_size=batch_size, compute_mc=False)
        mr = evaluate_v3(model, val_res, device, batch_size=batch_size, compute_mc=(epoch == epochs))
        bm = (8.4234 - mm["joint_nll"]) / math.log(2.0)
        br = (8.9083 - mr["joint_nll"]) / math.log(2.0)
        ep_sec = time.perf_counter() - ep_t0

        imp = mr["joint_nll"] < best_res_nll
        mark = "*" if imp else " "
        print(
            f"[{stage_name}] Ep {epoch:02d}/{epochs} ({ep_sec:4.1f}s) lr={scheduler.get_last_lr()[0]:.2e} | "
            f"tr={tr_nll:.4f} | MIX={mm['joint_nll']:.4f} (+{bm:.3f}b) | "
            f"RES={mr['joint_nll']:.4f} (+{br:.3f}b) RJ={mr['rj_acc']*100:.2f}% pRJ={mr['pass_rj_acc']*100:.2f}% {mark}",
            flush=True,
        )
        if imp:
            best_res_nll = mr["joint_nll"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "t_ch": model.t_ch,
                        "r_ch": model.r_ch,
                        "hidden": model.hidden,
                        "n_blocks": model.n_blocks,
                        "d_ar": model.d_ar,
                    },
                    "stage": stage_name,
                    "epoch": epoch,
                    "val_mix": mm,
                    "val_res": mr,
                },
                out_dir / "best.pt",
            )
            model.export_numpy_weights(out_dir / "belief_v1_4_arv3.npz", fp16=True, temperature=1.0)
    return best_res_nll


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-stage V100 trainer for BeliefNetARV3 (v1.4)")
    parser.add_argument("--mix-dirs", nargs="+", required=True)
    parser.add_argument("--res-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--arch", choices=("v3", "v4", "tf"), default="v3")
    parser.add_argument("--t-ch", type=int, default=72)
    parser.add_argument("--r-ch", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--n-blocks", type=int, default=2)
    parser.add_argument("--d-ar", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=46)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    val_mix_files = sorted(glob.glob(str(Path(args.mix_dirs[0]) / "belief_shard_*.npz")))[-4:]
    val_res_files = sorted(glob.glob(str(Path(args.res_dir) / "belief_shard_*.npz")))[-4:]
    val_set = set(str(Path(p).resolve()) for p in val_mix_files + val_res_files)

    s1_files: list[str] = []
    for d in list(args.mix_dirs) + [args.res_dir]:
        for p in sorted(glob.glob(str(Path(d) / "belief_shard_*.npz"))):
            if str(Path(p).resolve()) not in val_set:
                s1_files.append(p)
    s2_files = [
        p
        for p in sorted(glob.glob(str(Path(args.res_dir) / "belief_shard_*.npz")))
        if str(Path(p).resolve()) not in val_set
    ]

    t0 = time.perf_counter()
    val_mix = load_shards(val_mix_files)
    val_res = load_shards(val_res_files)
    s1_data = load_shards(s1_files)
    print(
        f"Loaded Stage1={s1_data['seat'].shape[0]:,}, ValMix={val_mix['seat'].shape[0]:,}, "
        f"ValRes={val_res['seat'].shape[0]:,} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.arch == "tf":
        model = BeliefNetTransformer(
            t_ch=args.t_ch, r_ch=args.r_ch, hidden=args.hidden,
            n_blocks=args.n_blocks, d_ar=args.d_ar, dropout=args.dropout,
        ).to(device)
    elif args.arch == "v4":
        model = BeliefNetARV4(t_ch=72, r_ch=64, hidden=352, n_blocks=3, d_ar=48, dropout=args.dropout).to(device)
    else:
        model = BeliefNetARV3(t_ch=72, r_ch=64, hidden=352, n_blocks=3, d_ar=48, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{model.__class__.__name__}: {n_params:,} params ({n_params*2/1e6:.2f} MB fp16)", flush=True)

    best_nll = _train_stage(
        model, s1_data, val_mix, val_res, device, out_dir,
        epochs=args.stage1_epochs, batch_size=args.batch_size, lr=2e-3, weight_decay=2e-4,
        delta_reg=1e-4, seed=args.seed, stage_name="S1-5.6M", best_res_nll=float("inf"),
    )
    del s1_data
    if args.stage2_epochs > 0:
        s2_data = load_shards(s2_files)
        print(f"Loaded Stage2 ResNet polish={s2_data['seat'].shape[0]:,}", flush=True)
        ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        best_nll = _train_stage(
            model, s2_data, val_mix, val_res, device, out_dir,
            epochs=args.stage2_epochs, batch_size=args.batch_size, lr=4e-4, weight_decay=3e-4,
            delta_reg=1e-4, seed=args.seed + 100, stage_name="S2-ResNet", best_res_nll=best_nll,
        )

    ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    mm = evaluate_v3(model, val_mix, device, batch_size=args.batch_size, mc_samples=32, compute_mc=True)
    mr = evaluate_v3(model, val_res, device, batch_size=args.batch_size, mc_samples=32, compute_mc=True)
    npz_out = out_dir / "belief_v1_4_arv3.npz"
    model.export_numpy_weights(npz_out, fp16=True, temperature=1.0)
    size_mb = npz_out.stat().st_size / (1024 * 1024)
    print(
        f"FINAL ({size_mb:.2f} MB) | MIX={mm['joint_nll']:.4f} (+{(8.4234-mm['joint_nll'])/math.log(2):.3f}b) | "
        f"RES={mr['joint_nll']:.4f} (+{(8.9083-mr['joint_nll'])/math.log(2):.3f}b) "
        f"brier={mr['card_brier']:.4f} RJ={mr['rj_acc']*100:.2f}% BJ={mr['bj_acc']*100:.2f}% "
        f"pRJ={mr['pass_rj_acc']*100:.2f}% pBJ={mr['pass_bj_acc']*100:.2f}% rkBr={mr['rocket_brier']:.4f}",
        flush=True,
    )
    (out_dir / "metrics.json").write_text(
        json.dumps({"n_params": n_params, "npz_size_mb": round(size_mb, 3), "val_mix": mm, "val_res": mr}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
