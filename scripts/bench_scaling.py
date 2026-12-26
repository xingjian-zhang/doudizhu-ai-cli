#!/usr/bin/env python3
"""Empirical Test-Time Scaling Benchmark for doudizhu-ai.

Compares Test-Time Search (DouZero_ResNet Top-K + C++17 Exact Endgame Solver +
Multi-Core Constraint-Filtered PIMC Rollouts) against Raw DouZero_ResNet (budget=0.0)
under exact Classic Mode scoring (bombs 2^n + Spring/Anti-Spring 2x):

  1. Full-Game Symmetric Benchmark: N deals (2N symmetric games, swapping Landlord/Farmers)
     using PerfectDou's eval_200.pkl deals.
  2. Focused Endgame Puzzle Benchmark: N realistic endgame states (<=20 cards left,
     non-trivial decision point extracted from ResNet self-play on fresh deals;
     2N symmetric continuations) comparing C++ Endgame Solver + Belief vs Raw ResNet.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Ensure local package is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.cards import is_bomb_or_rocket, legal_actions
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import (
    _get_or_create_pool,
    search_play,
    shutdown_worker_pool,
)
from doudizhu_ai.state import NEXT_POS, POSITIONS, GameState, classic_terminal_score


@dataclass
class MutableGame:
    hands: dict[str, list[int]]
    three_landlord_cards: list[int]
    played_cards: dict[str, list[int]]
    action_seq: list[tuple[str, list[int]]]
    last_move: list[int]
    last_move_pos: str | None
    bomb_count: int
    landlord_moves: int
    peasant_moves: int
    pos: str
    turns: int = 0

    def clone(self) -> MutableGame:
        return MutableGame(
            hands={p: list(self.hands[p]) for p in POSITIONS},
            three_landlord_cards=list(self.three_landlord_cards),
            played_cards={p: list(self.played_cards[p]) for p in POSITIONS},
            action_seq=[(p, list(a)) for p, a in self.action_seq],
            last_move=list(self.last_move),
            last_move_pos=self.last_move_pos,
            bomb_count=self.bomb_count,
            landlord_moves=self.landlord_moves,
            peasant_moves=self.peasant_moves,
            pos=self.pos,
            turns=self.turns,
        )

    def to_state(self) -> GameState:
        return GameState(
            position=self.pos,
            hand=list(self.hands[self.pos]),
            three_landlord_cards=list(self.three_landlord_cards),
            played_cards={p: list(self.played_cards[p]) for p in POSITIONS},
            action_seq=list(self.action_seq),
            cards_left={p: len(self.hands[p]) for p in POSITIONS},
            last_move=list(self.last_move),
            last_move_pos=self.last_move_pos,
            bomb_count=self.bomb_count,
            landlord_moves_count=self.landlord_moves,
            peasant_moves_count=self.peasant_moves,
        )

    def step(self, action: list[int]) -> str | None:
        """Apply action and return winner ('landlord' | 'peasants') if terminal, else None."""
        pos = self.pos
        self.action_seq.append((pos, list(action)))
        self.turns += 1

        if action:
            for c in action:
                self.hands[pos].remove(c)
            self.played_cards[pos].extend(action)
            self.played_cards[pos].sort()
            if is_bomb_or_rocket(action):
                self.bomb_count += 1
            if pos == "landlord":
                self.landlord_moves += 1
            else:
                self.peasant_moves += 1
            self.last_move = list(action)
            self.last_move_pos = pos

            if len(self.hands[pos]) == 0:
                return "landlord" if pos == "landlord" else "peasants"

        next_pos = NEXT_POS[pos]
        if self.last_move_pos == next_pos:
            self.last_move = []
            self.last_move_pos = None
        self.pos = next_pos
        return None


def game_from_deal(deal: dict[str, list[int]]) -> MutableGame:
    return MutableGame(
        hands={p: sorted(int(c) for c in deal[p]) for p in POSITIONS},
        three_landlord_cards=sorted(int(c) for c in deal["three_landlord_cards"]),
        played_cards={p: [] for p in POSITIONS},
        action_seq=[],
        last_move=[],
        last_move_pos=None,
        bomb_count=0,
        landlord_moves=0,
        peasant_moves=0,
        pos="landlord",
        turns=0,
    )


@dataclass
class SearchTelemetry:
    total_turns: int = 0
    forced_turns: int = 0
    endgame_exact_triggers: int = 0
    pimc_triggers: int = 0
    base_resnet_triggers: int = 0
    total_rollouts: int = 0
    total_pimc_worlds: int = 0
    total_endgame_worlds: int = 0
    total_endgame_nodes: int = 0
    pimc_elapsed_ms: list[float] = field(default_factory=list)
    endgame_elapsed_ms: list[float] = field(default_factory=list)

    def record(self, res: dict[str, Any]) -> None:
        self.total_turns += 1
        strat = res.get("strategy_used", "")
        stats = res.get("stats", {})
        sims = int(stats.get("simulations_run", 0))
        worlds = int(stats.get("worlds_evaluated", 0))
        nodes = int(stats.get("nodes_searched", 0))
        elapsed = float(stats.get("elapsed_ms", 0.0))

        if strat == "forced_single_legal":
            self.forced_turns += 1
        elif strat == "endgame_exact":
            self.endgame_exact_triggers += 1
            self.total_endgame_worlds += worlds
            self.total_endgame_nodes += nodes
            self.endgame_elapsed_ms.append(elapsed)
        elif strat in ("pimc_rollout", "pimc_search"):
            self.pimc_triggers += 1
            self.total_rollouts += sims
            self.total_pimc_worlds += worlds
            self.pimc_elapsed_ms.append(elapsed)
        else:
            self.base_resnet_triggers += 1

    def summary(self) -> dict[str, Any]:
        non_forced = self.total_turns - self.forced_turns
        return {
            "total_search_turns": self.total_turns,
            "forced_single_legal": self.forced_turns,
            "non_forced_search_turns": non_forced,
            "pimc_triggers": self.pimc_triggers,
            "endgame_exact_triggers": self.endgame_exact_triggers,
            "base_resnet_fallbacks": self.base_resnet_triggers,
            "total_rollouts": self.total_rollouts,
            "avg_rollouts_per_pimc_move": (
                round(self.total_rollouts / self.pimc_triggers, 1)
                if self.pimc_triggers
                else 0.0
            ),
            "avg_rollouts_per_non_forced_move": (
                round(self.total_rollouts / non_forced, 1) if non_forced else 0.0
            ),
            "avg_pimc_worlds_per_move": (
                round(self.total_pimc_worlds / self.pimc_triggers, 1)
                if self.pimc_triggers
                else 0.0
            ),
            "total_endgame_nodes": self.total_endgame_nodes,
            "avg_endgame_nodes_per_trigger": (
                round(self.total_endgame_nodes / self.endgame_exact_triggers, 1)
                if self.endgame_exact_triggers
                else 0.0
            ),
            "avg_endgame_worlds_per_trigger": (
                round(self.total_endgame_worlds / self.endgame_exact_triggers, 1)
                if self.endgame_exact_triggers
                else 0.0
            ),
            "mean_pimc_ms": (
                round(statistics.mean(self.pimc_elapsed_ms), 1)
                if self.pimc_elapsed_ms
                else 0.0
            ),
            "mean_endgame_ms": (
                round(statistics.mean(self.endgame_elapsed_ms), 1)
                if self.endgame_elapsed_ms
                else 0.0
            ),
        }


def choose_resnet_action(state: GameState, registry: ModelRegistry) -> list[int]:
    actions = legal_actions(state.hand, state.last_move)
    if len(actions) == 1:
        return list(actions[0])
    scored = registry.score_actions_resnet(state, actions)
    return list(max(scored, key=lambda x: x[1])[0])


def play_from_state(
    start_game: MutableGame,
    search_side: str,  # "landlord" or "peasants"
    registry: ModelRegistry,
    budget_sec: float,
    workers: int,
    top_k: int,
    rng: random.Random,
    telemetry: SearchTelemetry,
    opponent_registry: ModelRegistry | None = None,
) -> dict[str, Any]:
    g = start_game.clone()
    opp_reg = opponent_registry if opponent_registry is not None else registry
    while True:
        state = g.to_state()
        is_search_turn = (
            (search_side == "landlord" and g.pos == "landlord")
            or (search_side == "peasants" and g.pos != "landlord")
        )
        if is_search_turn:
            res = search_play(
                state=state,
                registry=registry,
                budget_sec=budget_sec,
                top_k=top_k,
                workers=workers,
                mode="auto",
                rollout_policy="adp",
                seed=rng.randint(0, 2**31 - 1),
            )
            telemetry.record(res)
            chosen = list(res["best_action"]["cards"])
        else:
            chosen = choose_resnet_action(state, opp_reg)

        winner = g.step(chosen)
        if winner is not None:
            scores = classic_terminal_score(
                winner=winner,
                bomb_count=g.bomb_count,
                landlord_moves=g.landlord_moves,
                peasant_moves=g.peasant_moves,
            )
            search_won = (winner == search_side)
            # Zero-sum Classic table score for the Search side (+/- 2 * mult)
            search_table_score = (
                scores["landlord"]
                if search_side == "landlord"
                else (scores["landlord_down"] + scores["landlord_up"])
            )
            # Standard DouZero unit score (+/- 1 * mult, i.e., table_score / 2)
            search_unit_score = search_table_score / 2.0
            return {
                "winner": winner,
                "search_side": search_side,
                "search_won": search_won,
                "search_table_score": float(search_table_score),
                "search_unit_score": float(search_unit_score),
                "landlord_table_score": float(scores["landlord"]),
                "bombs": g.bomb_count,
                "spring": winner == "landlord" and g.peasant_moves == 0,
                "anti_spring": winner != "landlord" and g.landlord_moves <= 1,
                "turns": g.turns,
            }


def extract_endgame_states(
    deals: list[dict[str, list[int]]],
    target_count: int,
    max_total_cards: int,
    registry: ModelRegistry,
) -> list[tuple[int, MutableGame]]:
    """Play deals with raw ResNet and extract realistic non-trivial endgame states (<=max_total_cards)."""
    extracted: list[tuple[int, MutableGame]] = []
    for idx, deal in enumerate(deals):
        if len(extracted) >= target_count:
            break
        g = game_from_deal(deal)
        picked: MutableGame | None = None
        while True:
            total_left = sum(len(g.hands[p]) for p in POSITIONS)
            if total_left <= max_total_cards:
                acts = legal_actions(g.hands[g.pos], g.last_move)
                hand_len = len(g.hands[g.pos])
                has_instant_win = any(len(a) == hand_len for a in acts)
                # Pick first non-trivial decision point (multiple legal moves, not an instant win-in-1)
                if len(acts) >= 2 and not has_instant_win and total_left >= 8:
                    picked = g.clone()
                    break
            state = g.to_state()
            chosen = choose_resnet_action(state, registry)
            winner = g.step(chosen)
            if winner is not None:
                break
        if picked is not None:
            extracted.append((idx, picked))
    return extracted


def summarize_symmetric_results(
    label: str,
    games_ll: list[dict[str, Any]],
    games_fm: list[dict[str, Any]],
    telemetry: SearchTelemetry,
    elapsed_sec: float,
) -> dict[str, Any]:
    all_games = games_ll + games_fm
    n_deals = len(games_ll)
    n_games = len(all_games)

    ll_wins = sum(1 for r in games_ll if r["search_won"])
    fm_wins = sum(1 for r in games_fm if r["search_won"])
    total_wins = ll_wins + fm_wins

    ll_table_adp = sum(r["search_table_score"] for r in games_ll) / n_deals
    fm_table_adp = sum(r["search_table_score"] for r in games_fm) / n_deals
    overall_table_adp = sum(r["search_table_score"] for r in all_games) / n_games
    overall_unit_adp = sum(r["search_unit_score"] for r in all_games) / n_games

    # Paired deal-level net advantage (cancels deal bias)
    deal_unit_deltas = [
        (a["search_unit_score"] + b["search_unit_score"]) / 2.0
        for a, b in zip(games_ll, games_fm)
    ]
    deal_win_diffs = [
        int(a["search_won"]) + int(b["search_won"]) for a, b in zip(games_ll, games_fm)
    ]
    sweeps_2_0 = sum(1 for w in deal_win_diffs if w == 2)
    splits_1_1 = sum(1 for w in deal_win_diffs if w == 1)
    losses_0_2 = sum(1 for w in deal_win_diffs if w == 0)

    return {
        "benchmark": label,
        "deals": n_deals,
        "symmetric_games": n_games,
        "elapsed_sec": round(elapsed_sec, 2),
        "overall_wp": round(total_wins / n_games, 4),
        "overall_wins": total_wins,
        "overall_losses": n_games - total_wins,
        "search_as_landlord_wp": round(ll_wins / n_deals, 4),
        "search_as_landlord_wins": f"{ll_wins}/{n_deals}",
        "search_as_farmers_wp": round(fm_wins / n_deals, 4),
        "search_as_farmers_wins": f"{fm_wins}/{n_deals}",
        "overall_unit_adp": round(overall_unit_adp, 4),
        "overall_table_adp": round(overall_table_adp, 4),
        "search_as_landlord_table_adp": round(ll_table_adp, 4),
        "search_as_farmers_table_adp": round(fm_table_adp, 4),
        "deal_pairs_2_0_vs_1_1_vs_0_2": f"{sweeps_2_0}W / {splits_1_1}D / {losses_0_2}L",
        "deal_unit_adp_mean": round(statistics.mean(deal_unit_deltas), 4),
        "deal_unit_adp_stdev": (
            round(statistics.stdev(deal_unit_deltas), 4) if len(deal_unit_deltas) > 1 else 0.0
        ),
        "telemetry": telemetry.summary(),
    }


def warmup_pool(registry: ModelRegistry, workers: int, sample_deal: dict[str, list[int]]) -> float:
    """Preload models and warm up the persistent spawn ProcessPoolExecutor."""
    t0 = time.perf_counter()
    registry.load_resnet()
    registry.load_adp()
    if workers > 1:
        pool = _get_or_create_pool(workers, registry, "adp", allow_cold_start=True)
        if pool is not None:
            # Run a tiny search_play call so all worker processes finish importing torch/ADP.
            g = game_from_deal(sample_deal)
            search_play(
                state=g.to_state(),
                registry=registry,
                budget_sec=0.3,
                top_k=4,
                workers=workers,
                mode="pimc",
                rollout_policy="adp",
                seed=0,
            )
    return time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description="doudizhu-ai empirical test-time scaling benchmark")
    parser.add_argument(
        "--eval-pkl",
        type=str,
        default="/home/antigravity/doudizhu-poc/PerfectDou/eval_200.pkl",
        help="Path to PerfectDou eval_200.pkl",
    )
    parser.add_argument("--deals", type=int, default=20, help="Number of deals per benchmark (2x symmetric games)")
    parser.add_argument("--budget", type=float, default=1.0, help="Search budget/move (s) for full-game benchmark")
    parser.add_argument("--endgame-budget", type=float, default=0.5, help="Search budget/move (s) for endgame benchmark")
    parser.add_argument("--endgame-max-cards", type=int, default=20, help="Max total cards for extracted endgame puzzles")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    parser.add_argument("--top-k", type=int, default=6, help="Top-K ResNet candidates")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save full JSON summary")
    args = parser.parse_args()

    with open(args.eval_pkl, "rb") as f:
        deals: list[dict[str, list[int]]] = pickle.load(f)

    if len(deals) < args.deals:
        raise ValueError(f"eval_pkl only has {len(deals)} deals, requested {args.deals}")

    rng = random.Random(args.seed)
    registry = ModelRegistry()
    orig_registry = ModelRegistry(resnet_sft_dir="off", student_dir="off")
    orig_registry.load_resnet()

    print(f"Warming up models and {args.workers}-worker spawn pool...", flush=True)
    warm_sec = warmup_pool(registry, args.workers, deals[0])
    print(f"Warmup complete in {warm_sec:.2f}s.\n", flush=True)

    try:
        # ------------------------------------------------------------------
        # Benchmark 1: Full-Game Symmetric Scaling (first N deals = 2N games)
        # ------------------------------------------------------------------
        print(
            f"=== Benchmark 1: Full-Game Scaling ({args.deals} deals = {2 * args.deals} symmetric games) ===\n"
            f"    Search+Endgame (budget={args.budget}s, workers={args.workers}, top_k={args.top_k}) "
            f"vs Raw DouZero_ResNet (budget=0.0s)",
            flush=True,
        )
        t_full0 = time.perf_counter()
        full_tel = SearchTelemetry()
        full_ll: list[dict[str, Any]] = []
        full_fm: list[dict[str, Any]] = []

        for i in range(args.deals):
            g0 = game_from_deal(deals[i])
            r_ll = play_from_state(
                g0, "landlord", registry, args.budget, args.workers, args.top_k, rng, full_tel, orig_registry
            )
            r_fm = play_from_state(
                g0, "peasants", registry, args.budget, args.workers, args.top_k, rng, full_tel, orig_registry
            )
            full_ll.append(r_ll)
            full_fm.append(r_fm)
            w_so_far = sum(1 for r in full_ll + full_fm if r["search_won"])
            g_so_far = len(full_ll) + len(full_fm)
            adp_so_far = sum(r["search_unit_score"] for r in full_ll + full_fm) / g_so_far
            print(
                f"  Deal {i+1:02d}/{args.deals}: "
                f"as_LL={'W' if r_ll['search_won'] else 'L'}({r_ll['search_unit_score']:+.0f}) | "
                f"as_FM={'W' if r_fm['search_won'] else 'L'}({r_fm['search_unit_score']:+.0f}) | "
                f"cum WP={w_so_far}/{g_so_far} ({100.0*w_so_far/g_so_far:.1f}%), "
                f"unit_ADP={adp_so_far:+.3f}, eg_triggers={full_tel.endgame_exact_triggers}",
                flush=True,
            )

        full_summary = summarize_symmetric_results(
            "full_game_scaling",
            full_ll,
            full_fm,
            full_tel,
            time.perf_counter() - t_full0,
        )
        print("\n[Full-Game Summary]", json.dumps(full_summary, indent=2), "\n", flush=True)

        # ------------------------------------------------------------------
        # Benchmark 2: Focused Endgame Puzzle Benchmark (20 fresh deals = 40 plays)
        # ------------------------------------------------------------------
        endgame_pool = deals[args.deals :] if len(deals) >= 2 * args.deals else deals
        print(
            f"Extracting {args.deals} realistic endgame puzzles (<= {args.endgame_max_cards} cards left)...",
            flush=True,
        )
        puzzles = extract_endgame_states(
            endgame_pool, args.deals, args.endgame_max_cards, orig_registry
        )
        avg_cards = statistics.mean(
            sum(len(g.hands[p]) for p in POSITIONS) for _, g in puzzles
        )
        print(
            f"=== Benchmark 2: Focused Endgame Scaling ({len(puzzles)} puzzles = {2 * len(puzzles)} symmetric plays, "
            f"avg {avg_cards:.1f} cards left) ===\n"
            f"    C++ Endgame Solver + Belief (budget={args.endgame_budget}s, workers={args.workers}) "
            f"vs Raw DouZero_ResNet (budget=0.0s)",
            flush=True,
        )
        t_eg0 = time.perf_counter()
        eg_tel = SearchTelemetry()
        eg_ll: list[dict[str, Any]] = []
        eg_fm: list[dict[str, Any]] = []

        for idx, (src_deal_idx, eg_game) in enumerate(puzzles):
            r_ll = play_from_state(
                eg_game, "landlord", registry, args.endgame_budget, args.workers, args.top_k, rng, eg_tel, orig_registry
            )
            r_fm = play_from_state(
                eg_game, "peasants", registry, args.endgame_budget, args.workers, args.top_k, rng, eg_tel, orig_registry
            )
            eg_ll.append(r_ll)
            eg_fm.append(r_fm)
            w_so_far = sum(1 for r in eg_ll + eg_fm if r["search_won"])
            g_so_far = len(eg_ll) + len(eg_fm)
            adp_so_far = sum(r["search_unit_score"] for r in eg_ll + eg_fm) / g_so_far
            cards_now = sum(len(eg_game.hands[p]) for p in POSITIONS)
            print(
                f"  Puzzle {idx+1:02d}/{len(puzzles)} (deal#{src_deal_idx}, {cards_now} cards): "
                f"as_LL={'W' if r_ll['search_won'] else 'L'}({r_ll['search_unit_score']:+.0f}) | "
                f"as_FM={'W' if r_fm['search_won'] else 'L'}({r_fm['search_unit_score']:+.0f}) | "
                f"cum WP={w_so_far}/{g_so_far} ({100.0*w_so_far/g_so_far:.1f}%), "
                f"unit_ADP={adp_so_far:+.3f}, eg_triggers={eg_tel.endgame_exact_triggers}",
                flush=True,
            )

        eg_summary = summarize_symmetric_results(
            "endgame_puzzle_scaling",
            eg_ll,
            eg_fm,
            eg_tel,
            time.perf_counter() - t_eg0,
        )
        eg_summary["avg_start_cards_left"] = round(avg_cards, 2)
        print("\n[Endgame Puzzle Summary]", json.dumps(eg_summary, indent=2), flush=True)

        combined = {
            "config": {
                "eval_pkl": args.eval_pkl,
                "deals": args.deals,
                "full_budget_sec": args.budget,
                "endgame_budget_sec": args.endgame_budget,
                "endgame_max_cards": args.endgame_max_cards,
                "workers": args.workers,
                "top_k": args.top_k,
                "seed": args.seed,
                "warmup_sec": round(warm_sec, 2),
            },
            "full_game": full_summary,
            "endgame_puzzles": eg_summary,
        }
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved benchmark report to {out_path}", flush=True)

    finally:
        shutdown_worker_pool()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
