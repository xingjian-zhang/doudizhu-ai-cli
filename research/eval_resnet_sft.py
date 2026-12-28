#!/usr/bin/env python3
"""Evaluate fine-tuned DouZero_ResNet SFT vs original DouZero_ResNet at budget=0 across suites."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.cards import legal_actions
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.state import classic_terminal_score
from doudizhu_ai.simulation import MutableGame, game_from_deal

_CAND_REG: ModelRegistry | None = None
_BASE_REG: ModelRegistry | None = None


def _init_worker(sft_dir: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _CAND_REG, _BASE_REG
    _CAND_REG = ModelRegistry(resnet_sft_dir=sft_dir, student_dir="off")
    _CAND_REG.load_resnet()
    _BASE_REG = ModelRegistry(resnet_sft_dir="off", student_dir="off")
    _BASE_REG.load_resnet()


def _pick(reg: ModelRegistry, state) -> list[int]:
    acts = legal_actions(state.hand, state.last_move)
    if len(acts) == 1:
        return list(acts[0])
    hl = len(state.hand)
    for a in acts:
        if len(a) == hl:
            return list(a)
    return list(max(reg.score_actions_resnet(state, acts), key=lambda x: x[1])[0])


def _play_pair(task: tuple[int, dict[str, Any], bool]) -> dict[str, Any]:
    idx, item, is_eg = task
    assert _CAND_REG is not None and _BASE_REG is not None
    base = MutableGame.from_dict(item) if is_eg else game_from_deal(item)
    out: dict[str, Any] = {"idx": idx}
    for cand_side in ("landlord", "peasants"):
        g = base.clone()
        while True:
            is_c = (cand_side == "landlord" and g.pos == "landlord") or (
                cand_side == "peasants" and g.pos != "landlord"
            )
            act = _pick(_CAND_REG if is_c else _BASE_REG, g.to_state())
            w = g.step(act)
            if w is not None:
                sc = classic_terminal_score(w, g.bomb_count, g.landlord_moves, g.peasant_moves)
                ts = sc["landlord"] if cand_side == "landlord" else (sc["landlord_down"] + sc["landlord_up"])
                out[cand_side] = {"won": w == cand_side, "unit_score": float(ts) / 2.0}
                break
    return out


def _run_suite(pool: mp.pool.Pool, name: str, path: str, is_eg: bool) -> dict[str, Any]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    res = list(pool.imap_unordered(_play_pair, [(i, it, is_eg) for i, it in enumerate(items)]))
    res.sort(key=lambda r: r["idx"])
    n = len(res)
    ll_w = sum(1 for p in res if p["landlord"]["won"])
    fm_w = sum(1 for p in res if p["peasants"]["won"])
    ll_s = [p["landlord"]["unit_score"] for p in res]
    fm_s = [p["peasants"]["unit_score"] for p in res]
    deltas = [(a + b) / 2.0 for a, b in zip(ll_s, fm_s)]
    m = statistics.mean(deltas)
    se = statistics.stdev(deltas) / math.sqrt(n) if n > 1 else 0.0
    t = m / se if se > 1e-12 else 0.0
    sw = sum(1 for p in res if p["landlord"]["won"] and p["peasants"]["won"])
    lo = sum(1 for p in res if not p["landlord"]["won"] and not p["peasants"]["won"])
    return {
        "suite": name,
        "deals": n,
        "games": 2 * n,
        "overall_wp": round((ll_w + fm_w) / (2 * n), 4),
        "overall_unit_adp": round(m, 4),
        "paired_se": round(se, 4),
        "paired_t": round(t, 3),
        "as_landlord_wp": round(ll_w / n, 4),
        "as_farmers_wp": round(fm_w / n, 4),
        "deal_pairs": f"{sw}W / {n - sw - lo}D / {lo}L",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", required=True)
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args()

    ctx = mp.get_context("spawn")
    report = {"sft_dir": args.sft_dir, "raw_budget0_vs_orig_resnet": {}}
    with ctx.Pool(processes=args.procs, initializer=_init_worker, initargs=(args.sft_dir,)) as pool:
        for name, rel, is_eg in (
            ("endgame100", "research/endgame_dev100.json", True),
            ("dev100", "research/deals_dev100.json", False),
            ("test200", "research/deals_test200.json", False),
        ):
            r = _run_suite(pool, name, str(_REPO_ROOT / rel), is_eg)
            report["raw_budget0_vs_orig_resnet"][name] = r
            print(
                f"[SFT raw vs orig | {name:10s}] WP={100*r['overall_wp']:.2f}%, "
                f"unit_ADP={r['overall_unit_adp']:+.4f} ± {r['paired_se']:.4f} (t={r['paired_t']:+.2f}), "
                f"pairs={r['deal_pairs']} ({r['elapsed_sec']}s)",
                flush=True,
            )

    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
