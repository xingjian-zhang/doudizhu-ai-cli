#!/usr/bin/env python3
"""Train BeliefNetTransformerV2 (v1.8, meta_arch=8) on V100 with EMA + Aux Rocket/Bomb Loss.

Trains on all 5.64M states (pool_v1 + belief_pool_v2 + belief_pool_resnet, strictly holding out
the last 4 shards of pool_v1 = val_mix and last 4 shards of belief_pool_resnet = val_res).
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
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

from doudizhu_ai.belief_transformer_v2 import BeliefNetTransformerV2, build_features_v3_batch_torch


@torch.no_grad()
def evaluate_v2(
    model: BeliefNetTransformerV2,
    data: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 2048,
    mc_samples: int = 32,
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
            nll, _, step0_probs, _, _ = model.forward_teacher_forced(
                seq_x, rank_x, glob_x, free_pool, free0, need0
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
                seq_x, rank_x, glob_x, free_pool, need0, n_samples=mc_samples, temperature=1.0
            ).float()
            exp_k = samps.mean(dim=1)
            mask = nontriv.unsqueeze(1) & (free_pool > 0)
            u_f = torch.clamp(free_pool.float(), min=1.0)
            p_card = exp_k / u_f
            y_card = free0.float() / u_f
            card_brier_sum += float((((p_card - y_card) ** 2) * mask.float()).sum().item())
            card_cnt += int(mask.sum().item())

            m_bj = nontriv & (free_pool[:, 13] == 1)
            if torch.any(m_bj):
                p_bj = exp_k[m_bj, 13]
                y_bj = free0[m_bj, 13] == 1
                bj_acc_sum += float(((p_bj >= 0.5) == y_bj).float().sum().item())
                bj_cnt += int(m_bj.sum().item())
                pm_bj = m_bj & has_pass_single[:, 13]
                if torch.any(pm_bj):
                    pass_bj_acc += float(
                        ((exp_k[pm_bj, 13] >= 0.5) == (free0[pm_bj, 13] == 1)).float().sum().item()
                    )
                    pass_bj_cnt += int(pm_bj.sum().item())

            m_rk = nontriv & (free_pool[:, 14] == 1) & (free_pool[:, 13] == 1)
            if torch.any(m_rk):
                p_rk = ((samps[m_rk, :, 14] == 1) & (samps[m_rk, :, 13] == 1)).float().mean(dim=1)
                y_rk = ((free0[m_rk, 14] == 1) & (free0[m_rk, 13] == 1)).float()
                rocket_brier_sum += float(((p_rk - y_rk) ** 2).sum().item())
                rocket_cnt += int(m_rk.sum().item())

    return {
        "joint_nll": joint_nll_sum / max(1, joint_cnt),
        "rj_acc": rj_acc_sum / max(1, rj_cnt),
        "pass_rj_acc": pass_rj_acc / max(1, pass_rj_cnt),
        "bj_acc": bj_acc_sum / max(1, bj_cnt) if compute_mc else 0.0,
        "pass_bj_acc": pass_bj_acc / max(1, pass_bj_cnt) if compute_mc else 0.0,
        "card_brier": card_brier_sum / max(1, card_cnt) if compute_mc else 0.0,
        "rocket_brier": rocket_brier_sum / max(1, rocket_cnt) if compute_mc else 0.0,
    }


def load_shards(files: list[str]) -> dict[str, torch.Tensor]:
    """Load list of belief_shard_*.npz files into compact uint8 CPU tensors."""
    keys = ("seat", "my_hand", "played", "bottom", "seq32", "cards_left", "opp0", "opp1")
    bufs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for f in files:
        d = np.load(f)
        for k in keys:
            bufs[k].append(d[k])
    return {k: torch.from_numpy(np.concatenate(bufs[k], axis=0)) for k in keys}


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix-dirs", nargs="+", required=True)
    parser.add_argument("--res-dir", required=True)
    parser.add_argument("--val-mix-dir", type=str, default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--t-ch", type=int, default=88)
    parser.add_argument("--r-ch", type=int, default=96)
    parser.add_argument("--n-t-layers", type=int, default=2)
    parser.add_argument("--n-r-layers", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--n-blocks", type=int, default=1)
    parser.add_argument("--d-ar", type=int, default=80)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--aux-weight", type=float, default=0.06)
    parser.add_argument("--resume", type=str, default="", help="Initialize weights only. Optimizer and step restart.")
    parser.add_argument("--seed", type=int, default=48)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    val_mix_dir = args.val_mix_dir if args.val_mix_dir else args.mix_dirs[0]
    val_mix_files = sorted(glob.glob(str(Path(val_mix_dir) / "belief_shard_*.npz")))[-4:]
    val_res_files = sorted(glob.glob(str(Path(args.res_dir) / "belief_shard_*.npz")))[-4:]
    val_set = set(str(Path(p).resolve()) for p in val_mix_files + val_res_files)

    train_files: list[str] = []
    for d in list(args.mix_dirs) + [args.res_dir]:
        for p in sorted(glob.glob(str(Path(d) / "belief_shard_*.npz"))):
            if str(Path(p).resolve()) not in val_set:
                train_files.append(p)

    t0 = time.perf_counter()
    record_split(args, train=train_files, validation_mix=val_mix_files, validation_resnet=val_res_files,
                 inputs={"belief": Path(args.resume)} if args.resume else None)
    val_mix = load_shards(val_mix_files)
    val_res = load_shards(val_res_files)
    tr_data = load_shards(train_files)
    n_tr = tr_data["seat"].shape[0]
    print(
        f"Loaded Train={n_tr:,}, ValMix={val_mix['seat'].shape[0]:,}, ValRes={val_res['seat'].shape[0]:,} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = BeliefNetTransformerV2(
        t_ch=args.t_ch,
        r_ch=args.r_ch,
        n_t_layers=args.n_t_layers,
        n_r_layers=args.n_r_layers,
        hidden=args.hidden,
        n_blocks=args.n_blocks,
        d_ar=args.d_ar,
        dropout=args.dropout,
    ).to(device)
    if args.resume:
        ck_res = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck_res["state_dict"])
        print(f"Resumed weights from {args.resume}", flush=True)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_export_params = sum(p.numel() for k, p in model.named_parameters() if not k.startswith("aux_"))
    print(
        f"BeliefNetTransformerV2: {n_export_params:,} export params ({n_export_params*2/1e6:.2f} MB raw fp16)",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    steps_per_epoch = math.ceil(n_tr / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(500, steps_per_epoch // 4)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_res_nll = float("inf")
    global_step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        perm = torch.randperm(n_tr)
        tr_nll_sum = 0.0
        tr_cnt = 0

        for start in range(0, n_tr, args.batch_size):
            idx = perm[start : start + args.batch_size]
            seat = tr_data["seat"][idx].to(device, dtype=torch.long, non_blocking=True)
            my_hand = tr_data["my_hand"][idx].to(device, dtype=torch.long, non_blocking=True)
            played = tr_data["played"][idx].to(device, dtype=torch.long, non_blocking=True)
            bottom = tr_data["bottom"][idx].to(device, dtype=torch.long, non_blocking=True)
            seq32 = tr_data["seq32"][idx].to(device, dtype=torch.long, non_blocking=True)
            cards_left = tr_data["cards_left"][idx].to(device, dtype=torch.long, non_blocking=True)
            opp0 = tr_data["opp0"][idx].to(device, dtype=torch.long, non_blocking=True)

            seq_x, rank_x, glob_x, free_pool, need0, need1 = build_features_v3_batch_torch(
                seat, my_hand, played, bottom, seq32, cards_left
            )
            locked0 = torch.where(((seat + 1) % 3 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
            free0 = torch.clamp(opp0 - locked0, min=0, max=4)
            nontriv = (need0 > 0) & (need1 > 0)
            if not torch.any(nontriv):
                continue

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                nll, delta_all, _, aux_rk_logit, aux_bm_logit = model.forward_teacher_forced(
                    seq_x, rank_x, glob_x, free_pool, free0, need0
                )
                loss = nll[nontriv].mean() + 1e-4 * (delta_all[nontriv] ** 2).mean()

                if args.aux_weight > 0.0:
                    rk_mask = nontriv & (free_pool[:, 14] == 1) & (free_pool[:, 13] == 1)
                    if torch.any(rk_mask):
                        y_rk = ((free0[rk_mask, 14] == 1) & (free0[rk_mask, 13] == 1)).float()
                        loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(aux_rk_logit[rk_mask], y_rk)
                    bm_mask = nontriv & (free_pool[:, :13] == 4).any(dim=1)
                    if torch.any(bm_mask):
                        y_bm = (free0[bm_mask, :13] == 4).any(dim=1).float()
                        loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(aux_bm_logit[bm_mask], y_bm)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            global_step += 1
            eff_decay = min(args.ema_decay, float(global_step + 10) / float(global_step + 100))
            _update_ema(ema_model, model, eff_decay)

            tr_nll_sum += float(nll[nontriv].sum().item())
            tr_cnt += int(nontriv.sum().item())

        mm_ema = evaluate_v2(ema_model, val_mix, device, batch_size=2048)
        mr_ema = evaluate_v2(ema_model, val_res, device, batch_size=2048)
        mr_raw = evaluate_v2(model, val_res, device, batch_size=2048)
        use_ema = mr_ema["joint_nll"] <= mr_raw["joint_nll"]
        eval_m = ema_model if use_ema else model
        mm = mm_ema if use_ema else evaluate_v2(model, val_mix, device, batch_size=2048)
        mr = mr_ema if use_ema else mr_raw
        tag = "EMA" if use_ema else "RAW"

        star = " "
        if mr["joint_nll"] < best_res_nll:
            best_res_nll = mr["joint_nll"]
            star = "*"
            torch.save({"state_dict": eval_m.state_dict(), "ep": ep, "tag": tag}, out_dir / "best.pt")
            eval_m.export_numpy_weights(out_dir / "belief_v1_8_tf2.npz", fp16=True, temperature=1.0)

        print(
            f"[TFv2-5.6M] Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) "
            f"lr={sched.get_last_lr()[0]:.2e} [{tag}] | tr={tr_nll_sum/max(1,tr_cnt):.4f} | "
            f"MIX={mm['joint_nll']:.4f} (+{(8.4234-mm['joint_nll'])/math.log(2):.3f}b) | "
            f"RES={mr['joint_nll']:.4f} (+{(8.9083-mr['joint_nll'])/math.log(2):.3f}b) "
            f"RJ={mr['rj_acc']*100:.2f}% pRJ={mr['pass_rj_acc']*100:.2f}% (rawRES={mr_raw['joint_nll']:.4f}) {star}",
            flush=True,
        )

    ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    mm = evaluate_v2(model, val_mix, device, batch_size=2048, mc_samples=32, compute_mc=True)
    mr = evaluate_v2(model, val_res, device, batch_size=2048, mc_samples=32, compute_mc=True)
    npz_out = out_dir / "belief_v1_8_tf2.npz"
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
        json.dumps({"n_export_params": n_export_params, "npz_size_mb": round(size_mb, 3), "val_mix": mm, "val_res": mr}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
