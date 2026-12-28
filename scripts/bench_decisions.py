"""Run from the repo root with python -m scripts.bench_decisions on a CPU node."""

import argparse
import itertools
import json
import resource
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from doudizhu_ai import search

from research.eval_suite import MutableGame, game_from_deal
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_bid, search_double, search_play


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, help="Save individual measurements as JSON")
    parser.add_argument("--fixed", action="store_true", help="Fix rollout work with a synthetic scheduling clock")
    args = parser.parse_args()
    measurements = []
    deal = json.loads(Path("research/deals_dev100.json").read_text())[0]
    early = game_from_deal(deal).to_state()
    positions = json.loads(Path("research/endgame_dev100.json").read_text())
    middle = MutableGame.from_dict(positions[0]).to_state()
    late = min(
        (
            MutableGame.from_dict(p)
            for p in positions
            if not p["last_move"] and len(set(p["hands"][p["pos"]])) >= 2
        ),
        key=lambda g: sum(map(len, g.hands.values())),
    ).to_state()
    registry = ModelRegistry()
    options = dict(registry=registry, workers=1, seed=42)
    cases = {
        "bid": lambda: search_bid(
            deal["landlord_down"], "first", [], "classic", budget_sec=0, **options
        ),
        "double": lambda: search_double(early, budget_sec=0, **options),
        "fast": lambda: search_play(early, budget_sec=0, **options),
        "opening": lambda: search_play(early, mode="search", budget_sec=0.5, **options),
        "midgame": lambda: search_play(middle, mode="search", budget_sec=0.5, **options),
        "endgame": lambda: search_play(late, mode="endgame", budget_sec=1, **options),
    }
    for name, run in cases.items():
        if args.fixed and name in ("opening", "midgame"):
            tick = 0.06 if name == "opening" else 0.025
            counter = itertools.count()
            search.time = SimpleNamespace(perf_counter=lambda: next(counter) * tick)
        else:
            search.time = time
        run()  # Warm models and native code outside timed samples.
        samples = []
        for _ in range(7 if name in ("opening", "midgame", "endgame") else 51):
            if args.fixed and name in ("opening", "midgame"):
                counter = itertools.count()
            start = time.perf_counter()
            result = run()
            seconds = time.perf_counter() - start
            stats = result["stats"]
            worlds = stats.get("worlds_evaluated", 0)
            samples.append((seconds, worlds / seconds))
            measurements.append({"case": name, "seconds": seconds, "worlds": worlds,
                                 "action": result["best_action"], "strategy": result["strategy_used"]})
        latency, throughput = map(statistics.median, zip(*samples))
        print(
            name,
            result["strategy_used"],
            result["best_action"],
            round(latency * 1000, 3),
            "ms",
            round(throughput, 1),
            "worlds/s",
        )
    search.time = time
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("Peak RSS (Linux KiB)", peak)
    if args.samples:
        args.samples.parent.mkdir(parents=True, exist_ok=True)
        args.samples.write_text(json.dumps({"fixed": args.fixed, "peak_rss": peak, "samples": measurements}))


if __name__ == "__main__":
    main()
