#!/usr/bin/env python3
"""Direct symmetric Head-to-Head benchmark between two Neural Belief checkpoints (A vs B).

Both agents run the exact same `search_play` engine, with separate belief checkpoints,
temperatures and stratification settings. Supports running across `deals_dev100.json`, `deals_test200.json`,
or both combined (300 deals = 600 games) in parallel across 36 CPUs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai import belief_net as bn_mod
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_play
from doudizhu_ai.belief import BeliefConfig
from doudizhu_ai.state import GameState, validate_budget
from research.eval_suite import play_pair, summarize
from research.provenance import digest, resnet_hashes, write_json

_REG: ModelRegistry | None = None
_CONFIGS: dict[str, BeliefConfig] = {}


def _init_h2h(path_a, path_b, temp_a, temp_b, strat_a, strat_b) -> None:
    global _REG
    _REG = ModelRegistry()
    _REG.load_resnet()
    _REG.load_adp()
    _CONFIGS["a"] = BeliefConfig(bn_mod.load_fast_belief_net(path_a), temp_a, strat_a)
    _CONFIGS["b"] = BeliefConfig(bn_mod.load_fast_belief_net(path_b), temp_b, strat_b)


def _move(agent: str, state: GameState, budget_sec: float, top_k: int, seed: int):
    assert _REG is not None
    result = search_play(
        state, _REG, budget_sec=budget_sec, top_k=top_k, seed=seed,
        workers=1, belief_config=_CONFIGS[agent],
    )
    return list(result["best_action"]["cards"]), result


def _play_pair(task: dict[str, Any]) -> dict[str, Any]:
    return play_pair(task, _move)


def main() -> int:
    parser = argparse.ArgumentParser(description="Direct H2H between two belief checkpoints")
    parser.add_argument("--label", required=True)
    parser.add_argument("--path-a", required=True)
    parser.add_argument("--path-b", required=True)
    parser.add_argument("--temp-a", type=float, default=None)
    parser.add_argument("--temp-b", type=float, default=None)
    parser.add_argument("--strat-a", action="store_true")
    parser.add_argument("--strat-b", action="store_true")
    parser.add_argument("--suites", nargs="+", required=True)
    parser.add_argument("--budget", type=validate_budget, default=1.0)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--procs", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args()

    deals: list[dict[str, Any]] = []
    for sp in args.suites:
        deals.extend(json.loads(Path(sp).read_text(encoding="utf-8")))

    tasks = [
        {"idx": i, "item": d, "is_endgame": False, "cand_agent": "a", "opp_agent": "b",
          "budget_sec": args.budget, "top_k": args.top_k, "seed": args.seed}
        for i, d in enumerate(deals)
    ]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=min(args.procs, len(tasks)),
        initializer=_init_h2h,
        initargs=(args.path_a, args.path_b, args.temp_a, args.temp_b, args.strat_a, args.strat_b),
    ) as pool:
        results = []
        for done_i, r in enumerate(pool.imap_unordered(_play_pair, tasks), 1):
            results.append(r)
            if done_i % 40 == 0 or done_i == len(tasks):
                el = time.perf_counter() - t0
                w = sum(int(x["landlord"]["won"]) + int(x["peasants"]["won"]) for x in results)
                adp = sum(x["landlord"]["unit_score"] + x["peasants"]["unit_score"] for x in results) / (2 * len(results))
                print(f"[{args.label}] {done_i}/{len(tasks)} deals ({el:.1f}s): WP={100*w/(2*len(results)):.1f}%, ADP={adp:+.4f}", flush=True)
    results.sort(key=lambda r: r["idx"])
    registry = ModelRegistry()
    summary = summarize(
        results, label=args.label, elapsed_sec=time.perf_counter() - t0,
        meta={
            **vars(args),
            "root_blend": registry.root_student is not None,
            "resnet_sha256": resnet_hashes(registry),
            "inputs_sha256": {p: digest(Path(p)) for p in [args.path_a, args.path_b, *args.suites]},
        },
    )
    print(json.dumps(summary, indent=2), flush=True)
    write_json(Path(args.json_out), {**summary, "pairs": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
