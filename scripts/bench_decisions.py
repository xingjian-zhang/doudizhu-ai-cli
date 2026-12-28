"""Run from the repo root with python -m scripts.bench_decisions on a CPU node."""

import json
import resource
import statistics
import time
from pathlib import Path

from research.eval_suite import MutableGame, game_from_deal
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import search_bid, search_double, search_play


def main() -> None:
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
        run()  # Warm models and native code outside timed samples.
        samples = []
        for _ in range(7 if name in ("opening", "midgame", "endgame") else 51):
            start = time.perf_counter()
            result = run()
            seconds = time.perf_counter() - start
            stats = result["stats"]
            worlds = stats.get("worlds_evaluated", 0)
            samples.append((seconds, worlds / seconds))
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
    print("Peak RSS (Linux KiB)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
