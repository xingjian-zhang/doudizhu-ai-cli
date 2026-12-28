"""Agent-friendly JSON CLI and persistent NDJSON stdio server for doudizhu-ai."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

from doudizhu_ai.cards import (
    FULL_DECK,
    classify_move,
    format_cards,
    format_compact,
    is_bomb_or_rocket,
    legal_actions,
    parse_cards,
)
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.root_blend import blend_root_scores, score_play_root
from doudizhu_ai.state import NEXT_POS, POSITIONS, GameState, classic_terminal_score, validate_budget

logger = logging.getLogger("doudizhu_ai.cli")


def _configure_logging() -> None:
    """Ensure all logs go strictly to stderr so stdout remains clean JSON."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _format_action_obj(cards: list[int]) -> dict[str, Any]:
    combo_type, rank = classify_move(cards)
    return {
        "cards": format_cards(cards),
        "compact": format_compact(cards),
        "codes": list(cards),
        "combo_type": combo_type,
        "rank": rank,
        "is_pass": len(cards) == 0,
        "is_bomb": is_bomb_or_rocket(cards),
    }


def _load_json_payload(args: argparse.Namespace) -> dict[str, Any]:
    raw_json = getattr(args, "json", None)
    input_path = getattr(args, "input", None)
    if raw_json is not None:
        data = json.loads(raw_json)
    elif input_path is not None:
        if input_path == "-":
            data = json.load(sys.stdin)
        else:
            data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    else:
        text = sys.stdin.read().strip()
        if not text:
            raise ValueError("No JSON input provided (use --json, --input, or stdin)")
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Input JSON must be an object")
    return data


def _handle_legal(params: dict[str, Any]) -> dict[str, Any]:
    if "hand" not in params:
        raise ValueError("Missing required field 'hand'")
    # Allow minimal payload {"hand": "...", "last_move": "..."} without full GameState
    if "position" in params:
        state = GameState.from_dict(params)
        hand = state.hand
        rival_move = state.last_move
        position = state.position
    else:
        hand = parse_cards(params["hand"])
        rival_move = parse_cards(params.get("last_move", params.get("rival_move", [])))
        position = "landlord"

    actions = legal_actions(hand, rival_move)
    rival_type, rival_rank = classify_move(rival_move)
    return {
        "position": position,
        "hand": format_cards(hand),
        "hand_compact": format_compact(hand),
        "rival_move": format_cards(rival_move),
        "rival_move_compact": format_compact(rival_move),
        "rival_combo_type": rival_type,
        "rival_rank": rival_rank,
        "count": len(actions),
        "actions": [_format_action_obj(a) for a in actions],
    }


def _fallback_play_resnet(
    state: GameState,
    registry: ModelRegistry,
    top_k: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    actions = legal_actions(state.hand, state.last_move)
    if not actions:
        raise ValueError("No legal actions available for given state")
    root_blend = registry.root_student is not None
    if len(actions) == 1:
        best = actions[0]
        combo, _ = classify_move(best)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "best_action": {
                "cards": list(best),
                "cards_str": format_cards(best),
                "compact": format_compact(best),
                "combo_type": combo,
                "is_pass": len(best) == 0,
            },
            "strategy_used": "forced_single_legal",
            "candidates": [
                {
                    "cards": list(best),
                    "compact": format_compact(best),
                    "combo_type": combo,
                    "base_score": 0.0,
                    "resnet_score": None,
                    "search_adp": 0.0,
                    "search_wp": None,
                    "rollouts": 0,
                    "exact_solved": 0,
                }
            ],
            "stats": {
                "root_blend": root_blend,
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "nodes_searched": 0,
                "belief": {},
            },
        }

    raw = registry.score_actions_resnet(state, actions)
    resnet_scores = {tuple(a): round(float(q), 6) for a, q in raw}
    scored = sorted(blend_root_scores(state, registry, raw), key=lambda pair: pair[1], reverse=True)
    best_cards, _ = scored[0]
    best_combo, _ = classify_move(best_cards)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    candidates = []
    for act, sc in scored[: max(1, top_k)]:
        combo, _ = classify_move(act)
        candidates.append(
            {
                "cards": list(act),
                "compact": format_compact(act),
                "combo_type": combo,
                "base_score": round(float(sc), 6),
                "resnet_score": resnet_scores[tuple(act)],
                "search_adp": round(float(sc), 6),
                "search_wp": None,
                "rollouts": 0,
                "exact_solved": 0,
            }
        )

    return {
        "best_action": {
            "cards": list(best_cards),
            "cards_str": format_cards(best_cards),
            "compact": format_compact(best_cards),
            "combo_type": best_combo,
            "is_pass": len(best_cards) == 0,
        },
        "strategy_used": "base_resnet",
        "candidates": candidates,
        "stats": {
            "root_blend": root_blend,
            "resnet_best_action": sorted(max(raw, key=lambda pair: pair[1])[0]),
            "elapsed_ms": round(elapsed_ms, 2),
            "simulations_run": 0,
            "worlds_evaluated": 0,
            "nodes_searched": 0,
            "belief": {},
        },
    }


def _handle_play(
    params: dict[str, Any],
    registry: ModelRegistry,
    *,
    budget: float = 10.0,
    mode: str = "auto",
    top_k: int = 6,
    workers: int = 4,
    rollout_policy: str = "adp",
    seed: int | None = None,
) -> dict[str, Any]:
    state_dict = params.get("state", params)
    state = GameState.from_dict(state_dict)

    budget = validate_budget(params.get("budget", budget))
    mode = str(params.get("mode", mode))
    top_k = int(params.get("top_k", top_k))
    workers = int(params.get("workers", workers))
    rollout_policy = str(params.get("rollout_policy", rollout_policy))
    if "seed" in params and params["seed"] is not None:
        seed = int(params["seed"])

    try:
        from doudizhu_ai.search import search_play
    except ImportError:
        logger.warning("doudizhu_ai.search not available; falling back to base DouZero_ResNet")
        return _fallback_play_resnet(state, registry, top_k=top_k)

    return search_play(
        state=state,
        registry=registry,
        budget_sec=budget,
        top_k=top_k,
        workers=workers,
        mode=mode,
        rollout_policy=rollout_policy,
        seed=seed,
    )


def _fallback_bid_sl(
    hand17: list[int],
    position: str,
    bid_history: list[dict[str, Any]],
    rule_mode: str,
    registry: ModelRegistry,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sl_score = registry.score_bid_sl(hand17)

    if rule_mode == "classic":
        has_called = any(
            str(e.get("action", "")).lower() in ("call", "rob", "1", "2", "3")
            for e in bid_history
        )
        if not has_called:
            legal: list[Any] = ["call", "pass"]
            decision: Any = "call" if sl_score >= 0.0 else "pass"
        else:
            legal = ["rob", "pass"]
            decision = "rob" if sl_score >= 0.25 else "pass"
    elif rule_mode == "score":
        max_bid = 0
        for e in bid_history:
            act = e.get("action", 0)
            try:
                max_bid = max(max_bid, int(act))
            except (TypeError, ValueError):
                pass
        legal = [0] + [b for b in (1, 2, 3) if b > max_bid]
        if sl_score >= 0.45 and 3 in legal:
            decision = 3
        elif sl_score >= 0.15 and 2 in legal:
            decision = 2
        elif sl_score >= -0.10 and 1 in legal:
            decision = 1
        else:
            decision = 0
    else:
        raise ValueError(f"Unsupported bid rule mode: {rule_mode!r} (expected 'classic' or 'score')")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "best_action": decision,
        "strategy_used": "sl_fast",
        "sl_score": round(sl_score, 6),
        "candidates": [
            {
                "action": act,
                "expected_adp": round(sl_score if act == decision else -sl_score, 6),
                "win_rate": None,
                "landlord_rate": None,
                "rollouts": 0,
            }
            for act in legal
        ],
        "stats": {
            "elapsed_ms": round(elapsed_ms, 2),
            "simulations_run": 0,
            "worlds_evaluated": 0,
            "rule_mode": rule_mode,
        },
    }


def _handle_bid(
    params: dict[str, Any],
    registry: ModelRegistry,
    *,
    rule: str = "classic",
    budget: float = 0.0,
    workers: int = 4,
    seed: int | None = None,
) -> dict[str, Any]:
    if "hand" not in params:
        raise ValueError("Missing required field 'hand' (17 cards)")
    hand17 = parse_cards(params["hand"])
    if len(hand17) != 17:
        raise ValueError(f"Bid requires a 17-card hand, got {len(hand17)} cards")

    position = str(params.get("position", "first"))
    bid_history = list(params.get("bid_history") or [])
    rule_mode = str(params.get("rule", params.get("rule_mode", rule)))
    budget = validate_budget(params.get("budget", budget))
    workers = int(params.get("workers", workers))
    if "seed" in params and params["seed"] is not None:
        seed = int(params["seed"])

    try:
        from doudizhu_ai.search import search_bid
    except ImportError:
        logger.warning("doudizhu_ai.search not available; falling back to SLModel")
        return _fallback_bid_sl(hand17, position, bid_history, rule_mode, registry)

    return search_bid(
        hand17=hand17,
        position=position,
        bid_history=bid_history,
        rule_mode=rule_mode,
        registry=registry,
        budget_sec=budget,
        workers=workers,
        seed=seed,
    )


def _fallback_double(state: GameState, registry: ModelRegistry) -> dict[str, Any]:
    t0 = time.perf_counter()
    if state.position == "landlord":
        scored = registry.score_actions_resnet(state)
        est = max(s for _, s in scored) if scored else 0.0
    else:
        sl = registry.score_bid_sl(state.hand) if len(state.hand) == 17 else 0.0
        est = -sl
    if est >= 0.75:
        decision, mult = "super_double", 4
    elif est >= 0.30:
        decision, mult = "double", 2
    else:
        decision, mult = "no_double", 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "best_action": decision,
        "multiplier": mult,
        "strategy_used": "fast_heuristic",
        "candidates": [
            {
                "action": act,
                "multiplier": m,
                "expected_adp": round(float(est * m), 6),
                "win_rate": None,
                "rollouts": 0,
            }
            for act, m in (("no_double", 1), ("double", 2), ("super_double", 4))
        ],
        "stats": {
            "elapsed_ms": round(elapsed_ms, 2),
            "simulations_run": 0,
            "worlds_evaluated": 0,
        },
    }


def _handle_double(
    params: dict[str, Any],
    registry: ModelRegistry,
    *,
    budget: float = 0.0,
    workers: int = 4,
    seed: int | None = None,
) -> dict[str, Any]:
    state_dict = params.get("state", params)
    state = GameState.from_dict(state_dict)
    budget = validate_budget(params.get("budget", budget))
    workers = int(params.get("workers", workers))
    if "seed" in params and params["seed"] is not None:
        seed = int(params["seed"])

    try:
        from doudizhu_ai.search import search_double
    except ImportError:
        logger.warning("doudizhu_ai.search not available; falling back to heuristic")
        return _fallback_double(state, registry)

    return search_double(
        state=state,
        registry=registry,
        budget_sec=budget,
        workers=workers,
        seed=seed,
    )


def _run_selfplay(
    games: int,
    budget: float,
    workers: int,
    mode: str,
    landlord_policy: str,
    farmer_policy: str,
    seed: int | None,
    registry: ModelRegistry,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    search_play_fn = None
    if budget > 0.0 and ("search" in (landlord_policy, farmer_policy)):
        try:
            from doudizhu_ai.search import search_play as _sp
            search_play_fn = _sp
        except ImportError:
            search_play_fn = None

    landlord_wins = 0
    farmer_wins = 0
    total_landlord_score = 0.0
    total_bombs = 0
    spring_count = 0
    anti_spring_count = 0
    total_turns = 0
    game_logs: list[dict[str, Any]] = []

    for g_idx in range(games):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        hands: dict[str, list[int]] = {
            "landlord": sorted(deck[:20]),
            "landlord_down": sorted(deck[20:37]),
            "landlord_up": sorted(deck[37:54]),
        }
        three_landlord_cards = sorted(deck[17:20])
        played_cards: dict[str, list[int]] = {p: [] for p in POSITIONS}
        action_seq: list[tuple[str, list[int]]] = []
        last_move: list[int] = []
        last_move_pos: str | None = None
        bomb_count = 0
        landlord_moves = 0
        peasant_moves = 0
        pos = "landlord"
        turns = 0

        while True:
            state = GameState(
                position=pos,
                hand=list(hands[pos]),
                three_landlord_cards=list(three_landlord_cards),
                played_cards={p: list(played_cards[p]) for p in POSITIONS},
                action_seq=list(action_seq),
                cards_left={p: len(hands[p]) for p in POSITIONS},
                last_move=list(last_move),
                last_move_pos=last_move_pos,
                bomb_count=bomb_count,
                landlord_moves_count=landlord_moves,
                peasant_moves_count=peasant_moves,
            )
            policy = landlord_policy if pos == "landlord" else farmer_policy
            actions = legal_actions(state.hand, state.last_move)

            if len(actions) == 1:
                chosen = actions[0]
            elif policy == "adp":
                chosen = registry.best_action_adp(state, actions)
            elif policy == "search" and search_play_fn is not None and budget > 0.0:
                res = search_play_fn(
                    state=state,
                    registry=registry,
                    budget_sec=budget,
                    workers=workers,
                    mode=mode,
                    seed=rng.randint(0, 2**31 - 1),
                )
                best_obj = res["best_action"]
                chosen = parse_cards(best_obj.get("codes", best_obj.get("cards", [])))
            elif policy == "resnet":
                scored = registry.score_actions_resnet(state, actions)
                chosen = max(scored, key=lambda pair: pair[1])[0]
            else:
                scored = score_play_root(state, registry, actions)
                chosen = max(scored, key=lambda pair: pair[1])[0]

            action_seq.append((pos, list(chosen)))
            turns += 1

            if chosen:
                for c in chosen:
                    hands[pos].remove(c)
                played_cards[pos].extend(chosen)
                played_cards[pos].sort()
                if is_bomb_or_rocket(chosen):
                    bomb_count += 1
                if pos == "landlord":
                    landlord_moves += 1
                else:
                    peasant_moves += 1
                last_move = list(chosen)
                last_move_pos = pos

                if len(hands[pos]) == 0:
                    winner = "landlord" if pos == "landlord" else "peasants"
                    scores = classic_terminal_score(
                        winner=winner,
                        bomb_count=bomb_count,
                        landlord_moves=landlord_moves,
                        peasant_moves=peasant_moves,
                    )
                    is_spring = winner == "landlord" and peasant_moves == 0
                    is_anti_spring = winner != "landlord" and landlord_moves <= 1
                    if winner == "landlord":
                        landlord_wins += 1
                    else:
                        farmer_wins += 1
                    total_landlord_score += scores["landlord"]
                    total_bombs += bomb_count
                    spring_count += int(is_spring)
                    anti_spring_count += int(is_anti_spring)
                    total_turns += turns
                    game_logs.append(
                        {
                            "game": g_idx + 1,
                            "winner": winner,
                            "turns": turns,
                            "bombs": bomb_count,
                            "spring": is_spring,
                            "anti_spring": is_anti_spring,
                            "scores": scores,
                        }
                    )
                    break

            next_pos = NEXT_POS[pos]
            if last_move_pos == next_pos:
                last_move = []
                last_move_pos = None
            pos = next_pos

    elapsed_sec = time.perf_counter() - t0
    return {
        "games": games,
        "root_blend": registry.root_student is not None and "search" in (landlord_policy, farmer_policy),
        "landlord_policy": landlord_policy,
        "farmer_policy": farmer_policy,
        "budget_per_move": budget,
        "landlord_wins": landlord_wins,
        "farmer_wins": farmer_wins,
        "landlord_win_rate": round(landlord_wins / games, 4) if games else 0.0,
        "avg_landlord_score": round(total_landlord_score / games, 4) if games else 0.0,
        "avg_turns": round(total_turns / games, 2) if games else 0.0,
        "total_bombs": total_bombs,
        "springs": spring_count,
        "anti_springs": anti_spring_count,
        "elapsed_sec": round(elapsed_sec, 3),
        "results": game_logs,
    }


def _serve_stdio(registry: ModelRegistry, preload: bool = False) -> int:
    if preload:
        registry.load_resnet()
        registry.preload_root_student()
        registry.load_adp()
        registry.load_bid_sl()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("NDJSON request must be a JSON object")
            req_id = req.get("id")
            cmd = req.get("cmd")
            params = req.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError("'params' must be a JSON object")

            if cmd == "ping":
                result: dict[str, Any] = {"status": "pong"}
            elif cmd == "legal":
                result = _handle_legal(params)
            elif cmd == "play":
                result = _handle_play(params, registry)
            elif cmd == "bid":
                result = _handle_bid(params, registry)
            elif cmd == "double":
                result = _handle_double(params, registry)
            elif cmd in ("quit", "exit"):
                sys.stdout.write(
                    json.dumps({"id": req_id, "ok": True, "result": {"status": "bye"}}, ensure_ascii=False)
                    + "\n"
                )
                sys.stdout.flush()
                return 0
            else:
                raise ValueError(f"Unknown cmd: {cmd!r}")

            resp = {"id": req_id, "ok": True, "result": result}
        except Exception as exc:
            logger.exception("Error handling serve-stdio request id=%r", req_id)
            resp = {"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}

        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="doudizhu-ai",
        description="Classic Dou Dizhu (欢乐斗地主) Test-Time Search AI CLI (JSON stdout)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_io_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", type=str, default=None, help="Inline JSON payload")
        p.add_argument("--input", type=str, default=None, help="Path to JSON input file (or '-' for stdin)")

    # legal
    p_legal = sub.add_parser("legal", help="List all legal actions with combo types")
    _add_io_flags(p_legal)

    # play
    p_play = sub.add_parser("play", help="Choose the strongest legal move under a time budget")
    _add_io_flags(p_play)
    p_play.add_argument("--budget", type=validate_budget, default=10.0, help="Search time budget in seconds (0 = fast ResNet)")
    p_play.add_argument("--mode", choices=["auto", "fast", "search"], default="auto")
    p_play.add_argument("--top-k", type=int, default=6, help="Top-K ResNet candidates to search")
    p_play.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    p_play.add_argument("--rollout-policy", choices=["adp", "resnet"], default="adp")
    p_play.add_argument("--seed", type=int, default=None)

    # bid
    p_bid = sub.add_parser("bid", help="Decide Classic call/rob or Score 0-3 bidding action")
    _add_io_flags(p_bid)
    p_bid.add_argument("--rule", choices=["classic", "score"], default="classic")
    p_bid.add_argument("--budget", type=validate_budget, default=0.0, help="Search time budget in seconds (0 = instant Bid17Net)")
    p_bid.add_argument("--workers", type=int, default=4)
    p_bid.add_argument("--seed", type=int, default=None)

    # double
    p_double = sub.add_parser("double", help="Decide no_double (1x) / double (2x) / super_double (4x)")
    _add_io_flags(p_double)
    p_double.add_argument("--budget", type=validate_budget, default=0.0, help="Search time budget in seconds (0 = instant Double20Net)")
    p_double.add_argument("--workers", type=int, default=4)
    p_double.add_argument("--seed", type=int, default=None)

    # serve-stdio
    p_serve = sub.add_parser("serve-stdio", help="Persistent NDJSON server over stdin/stdout")
    p_serve.add_argument("--preload", action="store_true", help="Preload all models at startup")

    # interactive
    p_inter = sub.add_parser(
        "interactive",
        help="Stateful concise REPL for vision/GUI agents and human terminal play",
    )
    p_inter.add_argument(
        "--budget",
        type=validate_budget,
        default=1.0,
        help="Per-move search budget in seconds (default: 1.0s for snappy interactive play)",
    )
    p_inter.add_argument("--mode", choices=["auto", "fast", "search"], default="auto")
    p_inter.add_argument("--top-k", type=int, default=6, help="Top-K ResNet candidates to search")
    p_inter.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    p_inter.add_argument("--rollout-policy", choices=["adp", "resnet"], default="adp")
    p_inter.add_argument("--verbose", action="store_true", help="Show extra strategy/telemetry line")
    p_inter.add_argument(
        "--no-wp",
        action="store_true",
        help="Hide real-time win-rate bar & telemetry on PLAY/BID/DOUBLE lines",
    )
    p_inter.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI terminal colors",
    )
    p_inter.add_argument(
        "--plain",
        action="store_true",
        help="Ultra-minimal output (bare 'PLAY <cards>' only, disables WP bar & colors)",
    )
    p_inter.add_argument(
        "--card-format",
        choices=["compact", "spaced"],
        default="compact",
        help="Output card format in PLAY lines (default: compact, e.g. 'PLAY 667788')",
    )
    p_inter.add_argument(
        "--no-preload",
        action="store_true",
        help="Skip preloading models at startup (lazy-load on first query)",
    )
    p_inter.add_argument(
        "--no-prompt",
        action="store_true",
        help="Disable '> ' interactive prompt even on a TTY",
    )
    p_inter.add_argument(
        "--live-file",
        type=str,
        default=None,
        help="JSON snapshot path for `doudizhu-ai watch` (default: ~/.doudizhu_ai/live.json)",
    )
    p_inter.add_argument(
        "--no-live",
        action="store_true",
        help="Disable writing live snapshot JSON for `doudizhu-ai watch`",
    )
    p_inter.add_argument(
        "--games-dir",
        type=str,
        default=None,
        help="Directory to auto-save completed game replays (default: ~/.doudizhu_ai/games)",
    )
    p_inter.add_argument(
        "--no-save-games",
        action="store_true",
        help="Disable auto-saving completed game replays",
    )
    p_inter.add_argument(
        "--source",
        type=str,
        default=None,
        help="Label stored in saved replays, e.g. 'real' for games against real players",
    )
    p_inter.add_argument("--seed", type=int, default=None)

    # watch (dedicated human Rich HUD spectator)
    p_watch = sub.add_parser(
        "watch",
        help="Open a live Rich HUD spectator dashboard synced with `doudizhu-ai interactive`",
    )
    p_watch.add_argument(
        "--live-file",
        type=str,
        default=None,
        help="JSON snapshot path to watch (default: ~/.doudizhu_ai/live.json)",
    )
    p_watch.add_argument(
        "--poll",
        type=float,
        default=0.15,
        help="Polling interval in seconds (default: 0.15)",
    )

    # selfplay
    p_sp = sub.add_parser("selfplay", help="Run local self-play games and print summary JSON")
    p_sp.add_argument("--games", type=int, default=5, help="Number of games to simulate")
    p_sp.add_argument("--budget", type=validate_budget, default=0.0, help="Per-move search budget in seconds")
    p_sp.add_argument("--mode", choices=["auto", "fast", "search"], default="auto")
    p_sp.add_argument("--workers", type=int, default=4)
    p_sp.add_argument("--landlord-policy", choices=["resnet", "adp", "search"], default=None)
    p_sp.add_argument("--farmer-policy", choices=["resnet", "adp", "search"], default=None)
    p_sp.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "legal":
            result = _handle_legal(_load_json_payload(args))
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            return 0

        if args.command == "watch":
            from doudizhu_ai.ui import DEFAULT_LIVE_FILE, run_watch

            target = Path(args.live_file).expanduser() if args.live_file else DEFAULT_LIVE_FILE
            return run_watch(live_file=target, poll_sec=max(0.05, float(args.poll)))

        registry = ModelRegistry()
        if args.command == "serve-stdio":
            return _serve_stdio(registry, preload=args.preload)

        if args.command == "interactive":
            from doudizhu_ai.session import InteractiveSession, run_interactive_repl
            from doudizhu_ai.ui import DEFAULT_LIVE_FILE

            show_wp = not (args.no_wp or args.plain)
            use_color = False if (args.no_color or args.plain) else None
            live_file = None if args.no_live else (Path(args.live_file).expanduser() if args.live_file else DEFAULT_LIVE_FILE)
            default_games_dir = Path.home() / ".doudizhu_ai" / "games"
            games_dir = None if args.no_save_games else (Path(args.games_dir).expanduser() if args.games_dir else default_games_dir)
            session = InteractiveSession(
                registry=registry,
                budget=args.budget,
                workers=args.workers,
                top_k=args.top_k,
                mode=args.mode,
                rollout_policy=args.rollout_policy,
                verbose=args.verbose,
                show_wp=show_wp,
                card_format=args.card_format,
                live_file=live_file,
                games_dir=games_dir,
                source=args.source,
                seed=args.seed,
            )
            show_prompt = False if args.no_prompt else None
            return run_interactive_repl(
                session,
                show_prompt=show_prompt,
                use_color=use_color,
                preload=not args.no_preload,
            )

        if args.command == "play":
            payload = _load_json_payload(args)
            registry.preload_root_student()
            result = _handle_play(
                payload,
                registry,
                budget=args.budget,
                mode=args.mode,
                top_k=args.top_k,
                workers=args.workers,
                rollout_policy=args.rollout_policy,
                seed=args.seed,
            )
        elif args.command == "bid":
            payload = _load_json_payload(args)
            result = _handle_bid(
                payload,
                registry,
                rule=args.rule,
                budget=args.budget,
                workers=args.workers,
                seed=args.seed,
            )
        elif args.command == "double":
            payload = _load_json_payload(args)
            result = _handle_double(
                payload,
                registry,
                budget=args.budget,
                workers=args.workers,
                seed=args.seed,
            )
        elif args.command == "selfplay":
            default_pol = "search" if args.budget > 0.0 or registry.root_student else "resnet"
            ll_pol = args.landlord_policy or default_pol
            fm_pol = args.farmer_policy or default_pol
            result = _run_selfplay(
                games=args.games,
                budget=args.budget,
                workers=args.workers,
                mode=args.mode,
                landlord_policy=ll_pol,
                farmer_policy=fm_pol,
                seed=args.seed,
                registry=registry,
            )
        else:
            raise ValueError(f"Unknown command: {args.command}")

        sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        sys.stdout.flush()
        return 0

    except Exception as exc:
        logger.debug("CLI error", exc_info=True)
        sys.stderr.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
