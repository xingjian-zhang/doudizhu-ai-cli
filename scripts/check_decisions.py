"""Emit comparable JSONL on stdout. Run once per checkout with the same weights and native library."""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

from doudizhu_ai import search
from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.endgame import generate_legal_moves_cpp
from doudizhu_ai.models import ModelRegistry
from research.eval_suite import MutableGame, game_from_deal


def emit(case, index, value):
    print(json.dumps([case, index, value], sort_keys=True, allow_nan=False))


def decision(case, index, fn, *args, **options):
    # Only advance the engine's scheduling clock. The native solver retains its real deadline.
    ticks = itertools.count()
    clock = search.time
    try:
        search.time = SimpleNamespace(perf_counter=lambda: next(ticks) * 0.01)
        result = fn(*args, workers=1, seed=42, **options)
    finally:
        search.time = clock
    result["stats"].pop("elapsed_ms", None)
    result["stats"].pop("nodes_searched", None)
    emit(case, index, result)


def main() -> None:
    deals = json.loads(Path("research/deals_dev100.json").read_text())
    puzzles = json.loads(Path("research/endgame_dev100.json").read_text())
    openings = [game_from_deal(d).to_state() for d in deals]
    endings = [MutableGame.from_dict(p).to_state() for p in puzzles]
    states = openings + endings
    default = ModelRegistry(root_student_dir="off")
    blended = ModelRegistry(root_student_dir="bundled")
    fallback = ModelRegistry(bid_double_dir="off")
    for index, state in enumerate(states):
        legal = legal_actions(state.hand, state.last_move)
        assert sorted(legal) == sorted(generate_legal_moves_cpp(state.hand, state.last_move))
        emit("worlds", index, sample_determinizations(state, 8, rng=random.Random(42)))
        for case, registry in (("fast", default), ("blend", blended)):
            decision(case, index, search.search_play, state, registry, mode="fast", budget_sec=0)
    for index, state in enumerate(openings[:10]):
        hand = deals[index]["landlord_down"]
        for case, registry in (("net", default), ("fallback", fallback)):
            decision("double-" + case, index, search.search_double, state, registry, budget_sec=0)
            decision("bid-" + case, index, search.search_bid, hand, "first", [], "classic", registry, budget_sec=0)
        decision("score", index, search.search_bid, hand, "first", [], "score", default, budget_sec=0)
    for index, state in enumerate(openings[:3] + endings[:13]):
        decision("search", index, search.search_play, state, default, mode="search", budget_sec=0.11)
    for index, state in enumerate(sorted(endings, key=lambda s: sum(s.cards_left.values()))[:25]):
        for mode in ("auto", "endgame"):
            decision(mode, index, search.search_play, state, default, mode=mode, budget_sec=0.8)


if __name__ == "__main__":
    main()
