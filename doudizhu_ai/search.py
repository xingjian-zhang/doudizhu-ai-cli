"""Test-Time Search Engine for Classic-Mode Dou Dizhu.

Combines:
1. DouZero_ResNet prior & Top-K candidate pruning.
2. Multi-threaded C++17 Exact Endgame Alpha-Beta Solver (`endgame_exact`) across
   constraint-filtered determinizations (releasing the GIL via ctypes).
3. Multi-core PIMC Rollout Search (`pimc_rollout`) using Common Random Numbers (CRN)
   and fast DouZero-ADP rollouts under exact Classic Mode scoring (bombs + Spring/Anti-Spring
   + doubling multipliers), with Bayesian ResNet prior shrinkage for low budgets.
4. Monte Carlo Bidding Search (`search_bid`) supporting both Classic Mode (叫/抢地主)
   and Score Mode (0/1/2/3), with SLModel opponent modeling and per-world landlord rollout caching.
5. Monte Carlo Doubling Search (`search_double`) evaluating no_double (1x), double (2x),
   and super_double (4x) with risk-adjusted Lower Confidence Bound (LCB) thresholds.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import logging
import math
import multiprocessing as mp
import os
import random
import sys
import threading
import time
from typing import Any, Callable, Iterator

from doudizhu_ai.belief import (
    BeliefConfig,
    POSITIONS,
    sample_bidding_worlds,
    sample_determinizations,
)
from doudizhu_ai.cards import (
    classify_move,
    format_cards,
    format_compact,
    is_bomb_or_rocket,
    legal_actions,
)
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.root_blend import blend_root_scores
from doudizhu_ai.rollout import _resolve_step_policy, simulate_batch
from doudizhu_ai.state import NEXT_POS, GameState, classic_terminal_score, validate_budget

logger = logging.getLogger("doudizhu_ai.search")


_ENDGAME_WARNED = False


def _load_endgame_fns() -> tuple[Any, Any] | None:
    """Return the endgame solver functions, or None if the C++ library cannot be loaded.

    The library is loaded here, not on first solve, so callers can fall back to rollouts.
    """
    global _ENDGAME_WARNED
    try:
        from doudizhu_ai.endgame import (
            _load_library,
            is_endgame_eligible,
            solve_perfect_endgame,
        )

        _load_library()
    except (ImportError, OSError) as exc:
        if not _ENDGAME_WARNED:
            _ENDGAME_WARNED = True
            logger.warning("Exact endgame solver unavailable; using rollouts instead: %s", exc)
        return None
    return is_endgame_eligible, solve_perfect_endgame



def estimate_win_rate_from_resnet(base_score: float) -> float:
    """Map DouZero_ResNet value output (~[-0.25, +0.25]) to calibrated win probability."""
    clamped = max(-1.0, min(1.0, float(base_score)))
    return round(1.0 / (1.0 + math.exp(-12.0 * clamped)), 4)


def estimate_win_rate_from_sl(sl_score: float) -> float:
    """Map SLModel Net2 bidding score to approximate win probability."""
    clamped = max(-3.0, min(3.0, float(sl_score)))
    return round(1.0 / (1.0 + math.exp(-2.5 * clamped)), 4)

# ---------------------------------------------------------------------------
# Persistent spawn-safe ProcessPoolExecutor (Linux + macOS safe with PyTorch)
# ---------------------------------------------------------------------------

_POOL_LOCK = threading.Lock()
_PROCESS_POOL: ProcessPoolExecutor | None = None
_PROCESS_POOL_WORKERS: int = 0
_PROCESS_POOL_KWARGS: dict[str, Any] | None = None

# Worker-local state (populated inside spawned child processes)
_WORKER_REGISTRY: ModelRegistry | None = None

# Cold pool startup takes ~1.5-2.0s (importing torch + loading ADP checkpoints).
# Only pay cold spawn cost when budget_sec >= this threshold; once warm (e.g. serve-stdio),
# always reuse the warm pool for any budget.
_COLD_POOL_MIN_BUDGET_SEC = 2.5


def _worker_init(registry_kwargs: dict[str, Any]) -> None:
    """Initializer executed once inside each spawned worker process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _WORKER_REGISTRY
    reg = ModelRegistry(**registry_kwargs)
    _preload_rollouts(reg)
    _WORKER_REGISTRY = reg


def _extract_registry_kwargs(registry: ModelRegistry) -> dict[str, Any]:
    """Extract checkpoint path overrides from a ModelRegistry for worker processes."""
    # Root ranking runs in the parent only, even when enabled via the environment.
    kwargs: dict[str, Any] = {"root_student_dir": "off"}
    for attr in ("resnet_dir", "adp_dir", "bid_sl_path"):
        val = getattr(registry, attr, None)
        if val is not None:
            kwargs[attr] = str(val)
    for attr in ("student_dir", "bid_double_dir", "resnet_sft_dir"):
        if hasattr(registry, attr):
            path = getattr(registry, attr)
            kwargs[attr] = "off" if path is None else str(path)
    return kwargs


def _is_real_registry(registry: Any) -> bool:
    """Return True if registry is a real ModelRegistry (not a unit-test mock)."""
    return type(registry) is ModelRegistry


def _can_spawn_workers() -> bool:
    """Return False when invoked from <stdin>/REPL where Python spawn cannot re-import __main__."""
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return False
    main_spec = getattr(main_mod, "__spec__", None)
    if main_spec is not None:
        return True
    main_file = getattr(main_mod, "__file__", None)
    if not main_file or main_file.startswith("<"):
        return False
    return os.path.isfile(main_file)


def _get_or_create_pool(
    workers: int,
    registry: ModelRegistry,
    allow_cold_start: bool,
) -> ProcessPoolExecutor | None:
    """Return a warm spawn-based ProcessPoolExecutor if appropriate, else None."""
    if workers <= 1 or not _is_real_registry(registry) or not _can_spawn_workers():
        return None

    reg_kwargs = _extract_registry_kwargs(registry)
    with _POOL_LOCK:
        global _PROCESS_POOL, _PROCESS_POOL_WORKERS, _PROCESS_POOL_KWARGS
        if (
            _PROCESS_POOL is not None
            and _PROCESS_POOL_WORKERS == workers
            and _PROCESS_POOL_KWARGS == reg_kwargs
        ):
            return _PROCESS_POOL

        if not allow_cold_start:
            return None

        if _PROCESS_POOL is not None:
            try:
                _PROCESS_POOL.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            _PROCESS_POOL = None

        ctx = mp.get_context("spawn")
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(reg_kwargs,),
        )
        _PROCESS_POOL = pool
        _PROCESS_POOL_WORKERS = workers
        _PROCESS_POOL_KWARGS = reg_kwargs
        return pool


def shutdown_worker_pool() -> None:
    """Cleanly terminate the cached multiprocessing pool (called atexit or manually)."""
    with _POOL_LOCK:
        global _PROCESS_POOL, _PROCESS_POOL_WORKERS, _PROCESS_POOL_KWARGS
        if _PROCESS_POOL is not None:
            try:
                _PROCESS_POOL.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            _PROCESS_POOL = None
            _PROCESS_POOL_WORKERS = 0
            _PROCESS_POOL_KWARGS = None


atexit.register(shutdown_worker_pool)


# ---------------------------------------------------------------------------
# Fast Rollout Helpers
# ---------------------------------------------------------------------------


def _format_action_obj(cards: list[int]) -> dict[str, Any]:
    """Build canonical action dict for JSON outputs."""
    c_sorted = sorted(cards)
    combo_type, _ = classify_move(c_sorted)
    return {
        "cards": c_sorted,
        "cards_str": format_cards(c_sorted),
        "compact": format_compact(c_sorted),
        "combo_type": combo_type,
        "is_pass": len(c_sorted) == 0,
    }


def _remove_cards_sorted(hand: list[int], action: list[int]) -> list[int]:
    """Remove cards in sorted `action` from sorted `hand` in O(len(hand))."""
    if not action:
        return hand
    res: list[int] = []
    i = 0
    n_act = len(action)
    for c in hand:
        if i < n_act and c == action[i]:
            i += 1
        else:
            res.append(c)
    if i != n_act:
        # Defensive fallback if inputs were unsorted.
        rem = list(hand)
        for c in action:
            rem.remove(c)
        rem.sort()
        return rem
    return res


def _choose_rollout_action(
    sim_state: GameState,
    actions: list[list[int]],
    registry: ModelRegistry,
    rollout_policy: str,
) -> list[int]:
    """Pick the next move during a rollout with fast-paths for forced & winning-in-1 moves."""
    if len(actions) == 1:
        return actions[0]

    hand_len = len(sim_state.hand)
    # Winning-in-1 fast path: if we can empty our hand immediately, do so
    # (preferring bomb/rocket if multiple full-hand plays ever existed).
    winning: list[int] | None = None
    for a in actions:
        if len(a) == hand_len:
            if winning is None or is_bomb_or_rocket(a):
                winning = a
    if winning is not None:
        return winning

    if rollout_policy == "resnet":
        scored = registry.score_actions_resnet(sim_state, actions)
        return max(scored, key=lambda x: x[1])[0]

    if rollout_policy == "student":
        return registry.best_action_student(sim_state, actions)

    if rollout_policy == "resnet_sgt8_top8":
        if registry.has_student() and len(actions) > 8:
            scored_s = registry.score_actions_student(sim_state, actions)
            order = sorted(range(len(scored_s)), key=lambda i: (-scored_s[i][1], i))
            top_acts = [scored_s[i][0] for i in order[:8]]
            scored_r = registry.score_actions_resnet(sim_state, top_acts)
            return max(scored_r, key=lambda x: x[1])[0]
        scored = registry.score_actions_resnet(sim_state, actions)
        return max(scored, key=lambda x: x[1])[0]

    return registry.best_action_adp(sim_state, actions)


def _simulate_rollout_outcome(
    world: dict[str, list[int]],
    start_pos: str,
    three_landlord_cards: list[int],
    played_cards: dict[str, list[int]],
    action_seq: list[tuple[str, list[int]]],
    last_move: list[int],
    last_move_pos: str | None,
    bomb_count: int,
    landlord_moves_count: int,
    peasant_moves_count: int,
    first_action: list[int] | None,
    registry: ModelRegistry,
    rollout_policy: str = "adp",
    max_plies: int = 200,
    endgame_leaf_max_cards: int = 0,
    endgame_leaf_min_hand: int = 0,
    max_multiplier: int = 0,
) -> tuple[str, int, int, int]:
    """Play a sampled world to terminal and return `(winner_pos, bomb_count, L_moves, P_moves)`.

    One game at a time: the reference for `rollout.simulate_batch`, which searches use instead.
    """
    hands = {p: list(world[p]) for p in POSITIONS}
    played = {p: list(played_cards.get(p, [])) for p in POSITIONS}
    seq = list(action_seq)
    cards_left = {p: len(hands[p]) for p in POSITIONS}

    pos = start_pos
    cur_last = list(last_move)
    cur_last_pos = last_move_pos
    bombs = bomb_count
    l_moves = landlord_moves_count
    p_moves = peasant_moves_count

    solve_leaf = None
    if endgame_leaf_max_cards > 0:
        try:
            from doudizhu_ai.endgame import _load_library, solve_perfect_endgame
            from doudizhu_ai.rollout import _eff_bombs_from_abs_score

            _load_library()
            solve_leaf = solve_perfect_endgame
        except Exception:
            solve_leaf = None

    sim_state = GameState(
        position=pos,
        hand=hands[pos],
        three_landlord_cards=three_landlord_cards,
        played_cards=played,
        action_seq=seq,
        cards_left=cards_left,
        last_move=cur_last,
        last_move_pos=cur_last_pos,
        bomb_count=bombs,
        landlord_moves_count=l_moves,
        peasant_moves_count=p_moves,
    )

    leaf_failed = False
    for ply in range(max_plies):
        if solve_leaf is not None and ply >= 3 and not leaf_failed:
            tot_cards = cards_left["landlord"] + cards_left["landlord_down"] + cards_left["landlord_up"]
            min_hand = min(cards_left["landlord"], cards_left["landlord_down"], cards_left["landlord_up"])
            if tot_cards <= endgame_leaf_max_cards and min_hand <= endgame_leaf_min_hand:
                r = solve_leaf(
                    hands=hands,
                    current_pos=pos,
                    last_move=cur_last,
                    last_move_pos=cur_last_pos,
                    bomb_count=bombs,
                    landlord_moves=l_moves,
                    peasant_moves=p_moves,
                    base_score=1,
                    max_multiplier=max_multiplier,
                    max_nodes=30_000,
                    time_limit_ms=5,
                )
                if r.solved:
                    winner = "landlord" if r.landlord_score > 0 else "peasants"
                    eff_bombs = _eff_bombs_from_abs_score(int(round(abs(r.landlord_score))))
                    return winner, eff_bombs, 2, 2
                leaf_failed = True

        if ply == 0 and first_action is not None:
            chosen = sorted(first_action)
        else:
            sim_state.position = pos
            sim_state.hand = hands[pos]
            sim_state.last_move = cur_last
            sim_state.last_move_pos = cur_last_pos
            sim_state.bomb_count = bombs
            sim_state.landlord_moves_count = l_moves
            sim_state.peasant_moves_count = p_moves

            actions = legal_actions(hands[pos], cur_last)
            if not actions:
                chosen = []
            else:
                step_policy = rollout_policy
                if rollout_policy in ("hybrid", "hybrid_student", "hybrid_student_top8"):
                    step_policy = _resolve_step_policy(rollout_policy, ply)
                chosen = _choose_rollout_action(sim_state, actions, registry, step_policy)

        if chosen:
            hands[pos] = _remove_cards_sorted(hands[pos], chosen)
            played[pos].extend(chosen)
            cards_left[pos] -= len(chosen)
            seq.append((pos, chosen))
            cur_last = chosen
            cur_last_pos = pos
            if is_bomb_or_rocket(chosen):
                bombs += 1
            if pos == "landlord":
                l_moves += 1
            else:
                p_moves += 1

            if cards_left[pos] == 0:
                return pos, bombs, l_moves, p_moves
        else:
            seq.append((pos, []))

        pos = NEXT_POS[pos]
        if cur_last_pos == pos:
            cur_last = []
            cur_last_pos = None

    # Fallback if max_plies reached (should never occur in valid Dou Dizhu).
    winner = min(POSITIONS, key=lambda p: cards_left[p])
    return winner, bombs, l_moves, p_moves


def _score_outcome_for_pos(
    outcome: tuple[str, int, int, int],
    target_pos: str,
    base_score: int,
    multipliers: dict[str, int],
    max_multiplier: int | None,
) -> float:
    """Compute signed Classic-Mode payoff for `target_pos` from a rollout outcome tuple."""
    winner_pos, bombs, l_moves, p_moves = outcome
    scores = classic_terminal_score(
        winner=winner_pos,
        bomb_count=bombs,
        landlord_moves=l_moves,
        peasant_moves=p_moves,
        base_score=base_score,
        multipliers=multipliers,
        max_multiplier=max_multiplier,
    )
    return float(scores[target_pos])


# ---------------------------------------------------------------------------
# Worker Entry Points (must be module top-level for spawn pickling)
# ---------------------------------------------------------------------------


def _simulate_games(
    worlds: list[dict[str, list[int]]],
    three_landlord_cards: list[list[int]],
    first_actions: list[list[int]] | None,
    registry: ModelRegistry,
    endgame_leaf_max_cards: int = 0,
    endgame_leaf_min_hand: int = 0,
    max_multiplier: int = 0,
    **shared: Any,
) -> list[tuple[str, int, int, int]]:
    """Roll out one game per entry of `worlds`; batched unless `registry` is a test double."""
    if _is_real_registry(registry):
        return simulate_batch(
            worlds=worlds,
            three_landlord_cards=three_landlord_cards,
            first_actions=first_actions,
            registry=registry,
            endgame_leaf_max_cards=endgame_leaf_max_cards,
            endgame_leaf_min_hand=endgame_leaf_min_hand,
            max_multiplier=max_multiplier,
            **shared,
        )
    return [
        _simulate_rollout_outcome(
            world=world,
            three_landlord_cards=three_landlord_cards[i],
            first_action=first_actions[i] if first_actions is not None else None,
            registry=registry,
            endgame_leaf_max_cards=endgame_leaf_max_cards,
            endgame_leaf_min_hand=endgame_leaf_min_hand,
            max_multiplier=max_multiplier,
            **shared,
        )
        for i, world in enumerate(worlds)
    ]


# Aim for tasks of about this length: long enough to batch well, short enough to stop on time.
_TARGET_TASK_SEC = 0.15
_MAX_WORLDS_PER_TASK = 64
# Pool tasks finish at slightly different times, so aim to be done this much early.
_POOL_DEADLINE_MARGIN_SEC = 0.05


def _task_size(worlds_per_second: float, remaining: float) -> int:
    size = int(worlds_per_second * min(_TARGET_TASK_SEC, 0.9 * remaining))
    if size < 1 and remaining > 0.12:
        return 1  # Initial model loading can underestimate steady-state speed.
    return min(size, _MAX_WORLDS_PER_TASK)


def _preload_rollouts(registry: ModelRegistry) -> None:
    if _is_real_registry(registry):
        registry.load_adp()
        registry.load_resnet()
        if registry.has_student():
            registry.load_student()


def _run_until_deadline(
    fn: Callable[..., Any],
    make_args: Callable[[list[Any]], tuple[Any, ...]],
    next_worlds: Callable[[int], list[Any]],
    pool: ProcessPoolExecutor | None,
    workers: int,
    deadline: float,
    registry: ModelRegistry,
) -> Iterator[Any]:
    """Yield `fn(*make_args(worlds))` for fresh worlds until `deadline`, in `pool` or in-process.

    Task size follows the measured speed, so batches grow quickly and shrink near the deadline.
    """
    if pool is not None:
        deadline -= _POOL_DEADLINE_MARGIN_SEC
    rate: float | None = None  # worlds per second in one task

    def task_size() -> int:
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            return 0
        if rate is None:
            return 1 if pool is None else 2
        return _task_size(rate, remaining)

    if pool is None:
        _preload_rollouts(registry)
        while size := task_size():
            chunk = next_worlds(size)
            started = time.perf_counter()
            result = fn(*make_args(chunk), registry=registry)
            rate = size / max(time.perf_counter() - started, 1e-6)
            yield result
        return

    in_flight: dict[Any, tuple[int, float]] = {}

    def submit() -> None:
        if size := task_size():
            args = make_args(next_worlds(size))
            in_flight[pool.submit(fn, *args)] = (size, time.perf_counter())

    for _ in range(workers):
        submit()
    while in_flight:
        fut = next(as_completed(list(in_flight)))
        size, started = in_flight.pop(fut)
        result = fut.result()
        rate = size / max(time.perf_counter() - started, 1e-6)
        submit()
        yield result


def _eval_play_world_batch(
    state_payload: dict[str, Any],
    worlds: list[dict[str, list[int]]],
    candidate_actions: list[list[int]],
    rollout_policy: str,
    registry: ModelRegistry | None = None,
) -> list[list[tuple[float, float]]]:
    """Evaluate all `candidate_actions` on each world in `worlds` (CRN).

    Default "adp" opens with ResNet, then uses the student when available
    or ADP otherwise. Explicit "adp_fast" uses ADP throughout.

    Returns a list (one per world) of `(adp_score, win_prob)` tuples aligned with
    `candidate_actions`.
    """
    reg = registry if registry is not None else _WORKER_REGISTRY
    assert reg is not None, "Worker registry not initialized"

    pos = state_payload["position"]
    three_l = state_payload["three_landlord_cards"]
    played = state_payload["played_cards"]
    seq = state_payload["action_seq"]
    last_move = state_payload["last_move"]
    last_move_pos = state_payload["last_move_pos"]
    bombs = state_payload["bomb_count"]
    l_moves = state_payload["landlord_moves_count"]
    p_moves = state_payload["peasant_moves_count"]
    base_score = state_payload["base_score"]
    multipliers = state_payload["multipliers"]
    max_mult = state_payload["max_multiplier"]
    if rollout_policy == "resnet":
        eff_policy = "resnet"
    elif rollout_policy == "adp_fast":
        eff_policy = "adp"
    elif rollout_policy in ("student", "hybrid_student", "hybrid_student_top8"):
        eff_policy = rollout_policy if reg.has_student() else (
            "adp" if rollout_policy == "student" else "hybrid"
        )
    else:
        # Default "adp" rollout:
        #   - Plies 0..2: exact Shared-State FastResnet (Student Top-8 pre-filter when more than 8 moves are legal)
        #   - Plies 3+: Dual-Teacher Classic-ADP Student (+ batched C++ endgame leaf <=16 on Landlord).
        eff_policy = "hybrid_student_top8" if reg.has_student() else "hybrid"

    eg_leaf_max = int(state_payload.get("endgame_leaf_max_cards", 0))
    eg_leaf_min = int(state_payload.get("endgame_leaf_min_hand", 0))

    outcomes = _simulate_games(
        worlds=[world for world in worlds for _ in candidate_actions],
        three_landlord_cards=[three_l] * (len(worlds) * len(candidate_actions)),
        first_actions=candidate_actions * len(worlds),
        registry=reg,
        start_pos=pos,
        played_cards=played,
        action_seq=seq,
        last_move=last_move,
        last_move_pos=last_move_pos,
        bomb_count=bombs,
        landlord_moves_count=l_moves,
        peasant_moves_count=p_moves,
        rollout_policy=eff_policy,
        endgame_leaf_max_cards=eg_leaf_max,
        endgame_leaf_min_hand=eg_leaf_min,
        max_multiplier=max_mult or 0,
    )
    evals: list[tuple[float, float]] = []
    for outcome in outcomes:
        sc = _score_outcome_for_pos(outcome, pos, base_score, multipliers, max_mult)
        evals.append((sc, 1.0 if sc > 0.0 else 0.0))
    k = len(candidate_actions)
    return [evals[i : i + k] for i in range(0, len(evals), k)]


def _eval_double_world_batch(
    state_payload: dict[str, Any],
    worlds: list[dict[str, list[int]]],
    registry: ModelRegistry | None = None,
) -> list[tuple[str, int, int, int]]:
    """Simulate full playouts from `state_payload` for each world (used by `search_double`)."""
    reg = registry if registry is not None else _WORKER_REGISTRY
    assert reg is not None, "Worker registry not initialized"

    # Play starts from landlord if action_seq is empty, else state_payload['position'].
    start_pos = state_payload["rollout_start_pos"]
    three_l = state_payload["three_landlord_cards"]
    played = state_payload["played_cards"]
    seq = state_payload["action_seq"]
    last_move = state_payload["last_move"]
    last_move_pos = state_payload["last_move_pos"]
    bombs = state_payload["bomb_count"]
    l_moves = state_payload["landlord_moves_count"]
    p_moves = state_payload["peasant_moves_count"]

    return _simulate_games(
        worlds=worlds,
        three_landlord_cards=[three_l] * len(worlds),
        first_actions=None,
        registry=reg,
        start_pos=start_pos,
        played_cards=played,
        action_seq=seq,
        last_move=last_move,
        last_move_pos=last_move_pos,
        bomb_count=bombs,
        landlord_moves_count=l_moves,
        peasant_moves_count=p_moves,
        rollout_policy="student" if reg.has_student() else "adp",
    )


# ---------------------------------------------------------------------------
# Candidate Selection & Endgame Score Conversion
# ---------------------------------------------------------------------------


def _select_top_k_candidates(
    scored: list[tuple[list[int], float]],
    hand_len: int,
    top_k: int,
    gap_cutoff: float | None = 0.075,
    special_margin: float = 0.035,
    min_keep: int = 1,
) -> list[tuple[list[int], float]]:
    """Select competitive Top-K candidates calibrated to DouZero_ResNet's [-0.25, +0.25] scale.

    - Start with the play prior's top move. Extras can displace it at very small top_k.
    - When `gap_cutoff` is set, prunes clearly dominated moves more than `gap_cutoff`
      below `best_score` (keeping at least `min_keep` candidates) so search budget
      focuses on genuinely close decisions (and skips noisy PIMC when prior is certain).
    - Preserves pass / top bomb only when within `special_margin` of `best_score`.
    """
    if len(scored) <= 1:
        return list(scored)

    best_score = scored[0][1]
    selected: list[tuple[list[int], float]] = [scored[0]]
    selected_keys = {tuple(scored[0][0])}

    for a, s in scored[1:]:
        if len(selected) >= top_k:
            break
        if gap_cutoff is None or (best_score - s) <= gap_cutoff or len(selected) < min_keep:
            selected.append((a, s))
            selected_keys.add(tuple(a))

    extras: list[tuple[list[int], float]] = []

    # 1. Prioritize any winning-in-1 move regardless of prior score.
    for a, s in scored:
        if len(a) == hand_len and tuple(a) not in selected_keys:
            extras.append((a, s))
            selected_keys.add(tuple(a))

    # 2. Preserve pass only if within calibrated ResNet margin of best_score.
    for a, s in scored:
        if (
            len(a) == 0
            and (best_score - s) <= special_margin
            and tuple(a) not in selected_keys
        ):
            extras.append((a, s))
            selected_keys.add(tuple(a))
            break

    # 3. Preserve highest-scoring bomb/rocket only if within calibrated ResNet margin.
    for a, s in scored:
        if (
            is_bomb_or_rocket(a)
            and (best_score - s) <= special_margin
            and tuple(a) not in selected_keys
        ):
            extras.append((a, s))
            selected_keys.add(tuple(a))
            break

    # Reserve space for extras in priority order, retaining the leading prefix.
    limit = max(top_k + 1, 2)
    if not extras:
        return selected
    slots = max(0, limit - len(extras))
    return selected[:slots] + extras[:limit]


def _endgame_landlord_score_to_player_score(
    raw_landlord_score: float,
    state: GameState,
) -> float:
    """Convert the solver's `landlord_score` into the Classic-Mode score for `state.position`.

    The solver returns `+/- base_score * common_mult` (bombs and spring only). As in
    `classic_terminal_score`, `max_multiplier` caps each landlord-vs-farmer settlement after
    individual doubling. That payoff never decreases as the raw score rises, so converting
    the solver's minimax value afterwards is still exact.
    """
    common_mult = abs(raw_landlord_score) / state.base_score
    landlord_mult = state.multipliers["landlord"]

    def _stake(farmer: str) -> float:
        mult = common_mult * landlord_mult * state.multipliers[farmer]
        if state.max_multiplier is not None and state.max_multiplier > 0:
            mult = min(mult, state.max_multiplier)
        return state.base_score * mult

    if state.position == "landlord":
        stake = _stake("landlord_down") + _stake("landlord_up")
        return stake if raw_landlord_score > 0 else -stake
    stake = _stake(state.position)
    return -stake if raw_landlord_score > 0 else stake


def _position_unit(state: GameState) -> float:
    """Uncapped payoff for one base unit, including individual doubles."""
    cur = classic_terminal_score(
        winner="landlord",
        bomb_count=0,
        landlord_moves=2,
        peasant_moves=1,
        base_score=1,
        multipliers=state.multipliers,
        max_multiplier=None,
    )
    return abs(cur[state.position])


def _play_payload(state: GameState, *, solve_leaves: bool) -> dict[str, Any]:
    """Copy public state for workers. Pair verification always uses neural rollouts."""
    return {
        "position": state.position,
        "three_landlord_cards": list(state.three_landlord_cards),
        "played_cards": {p: list(state.played_cards.get(p, [])) for p in POSITIONS},
        "action_seq": [(p, list(a)) for p, a in state.action_seq],
        "last_move": list(state.last_move),
        "last_move_pos": state.last_move_pos,
        "bomb_count": state.bomb_count,
        "landlord_moves_count": state.landlord_moves_count,
        "peasant_moves_count": state.peasant_moves_count,
        "base_score": state.base_score,
        "multipliers": dict(state.multipliers),
        "max_multiplier": state.max_multiplier,
        "endgame_leaf_max_cards": 16 if solve_leaves else 0,
        "endgame_leaf_min_hand": 5 if solve_leaves else 0,
    }


def _mean_and_error(values: list[float]) -> tuple[float, float]:
    """Mean and standard error of at least two paired observations."""
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(variance / n)


def _shrink_difference(
    mean: float, error: float, n: int, prior: float, prior_n: float,
) -> tuple[float, float]:
    """Shrink a challenger's advantage over candidate zero towards the play prior."""
    total = n + prior_n
    return (n * mean + prior_n * prior) / total, error * (n / total)


def _endgame_consensus(
    rows: list[list[float]], priors: list[float], prior_weight: float, remaining_ms: float,
) -> bool:
    """Stop at 24 solved worlds on consensus, or at 48 unless a close call merits more."""
    n = len(rows)
    if n < 24:
        return False
    close = uncertain = False
    for i in range(1, len(priors)):
        mean, error = _mean_and_error([row[i] - row[0] for row in rows])
        if mean + 1.5 * error > 0:
            close = True
        adjusted, se = _shrink_difference(mean, error, n, priors[i] - priors[0], prior_weight * n)
        if -0.25 * se < adjusted < 2.2 * se:
            uncertain = True
    return not close or (n >= 48 and (not uncertain or remaining_ms < 220))


def _endgame_row(
    result: Any, state: GameState, keys: list[tuple[int, ...]],
) -> list[float] | None:
    """Only compare actions on worlds where every candidate was solved."""
    if not result.solved or not result.action_scores:
        return None
    scores = {
        tuple(sorted(item.action)): item.landlord_score
        for item in result.action_scores if item.solved
    }
    row = []
    for key in keys:
        if key not in scores:
            return None
        row.append(_endgame_landlord_score_to_player_score(float(scores[key]), state))
    return row


def _forced_play(
    state: GameState, registry: ModelRegistry, actions: list[list[int]], root_blend: bool, t0: float,
) -> dict[str, Any]:
    only_act = sorted(actions[0])
    act_obj = _format_action_obj(only_act)
    if len(only_act) == len(state.hand):
        forced_base = 0.25
        forced_wp: float | None = 1.0
        forced_src = "forced_win"
    else:
        try:
            forced_base = float(registry.score_actions_resnet(state, actions)[0][1])
            forced_wp = estimate_win_rate_from_resnet(forced_base)
            forced_src = "resnet_est"
        except Exception:
            forced_base = 0.0
            forced_wp = None
            forced_src = "forced_single_legal"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "best_action": act_obj,
        "strategy_used": "forced_single_legal",
        "win_rate": forced_wp,
        "win_rate_source": forced_src,
        "candidates": [
            {
                "cards": act_obj["cards"],
                "compact": act_obj["compact"],
                "combo_type": act_obj["combo_type"],
                "base_score": round(forced_base, 4),
                "resnet_score": round(forced_base, 4) if forced_src == "resnet_est" else None,
                "search_adp": round(forced_base, 4),
                "search_wp": forced_wp if forced_src == "forced_win" else None,
                "est_wp": forced_wp,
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


_ScoredMoves = list[tuple[list[int], float]]


@dataclass
class _PlaySearch:
    """One decision. Exact search and fallback rollouts share a deadline, RNG and root."""

    state: GameState
    registry: ModelRegistry
    scored: _ScoredMoves
    resnet_scores: dict[tuple[int, ...], float]
    root_stats: dict[str, Any]
    started: float
    deadline: float
    rng: random.Random
    workers: int
    rollout_policy: str
    nodes_searched: int = 0
    belief: dict[str, Any] = field(default_factory=dict)
    belief_config: BeliefConfig | None = None

    def candidate(
        self, cards: list[int], prior: float, adp: float, wp: float | None,
        *, rollouts: int = 0, solved: int = 0,
    ) -> dict[str, Any]:
        action = _format_action_obj(cards)
        return {
            "cards": action["cards"],
            "compact": action["compact"],
            "combo_type": action["combo_type"],
            "base_score": round(prior, 4),
            "resnet_score": self.resnet_scores[tuple(action["cards"])],
            "search_adp": round(adp, 4),
            "search_wp": round(wp, 4) if wp is not None else None,
            "rollouts": rollouts,
            "exact_solved": solved,
        }

    def result(
        self, candidates: list[dict[str, Any]], strategy: str, *, worlds: int = 0,
        simulations: int = 0, estimate_source: str | None = None,
        finished: float | None = None,
    ) -> dict[str, Any]:
        best = candidates[0]
        if finished is None:
            finished = time.perf_counter()
        elapsed_ms = (finished - self.started) * 1000.0
        return {
            "best_action": _format_action_obj(best["cards"]),
            "strategy_used": strategy,
            "win_rate": best["est_wp"] if estimate_source else best["search_wp"],
            "win_rate_source": estimate_source or strategy,
            "candidates": candidates,
            "stats": {
                **self.root_stats,
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": simulations,
                "worlds_evaluated": worlds,
                "nodes_searched": self.nodes_searched,
                "belief": self.belief,
            },
        }

    def prior_result(
        self, moves: _ScoredMoves, scale: float, *, expired: bool = False,
    ) -> dict[str, Any]:
        # Fast decisions stop timing before formatting. Expired searches include formatting.
        finished = None if expired else time.perf_counter()
        candidates = []
        for cards, score in moves:
            item = self.candidate(cards, score, score * scale, None)
            wins = len(cards) == len(self.state.hand)
            item["est_wp"] = 1.0 if wins else estimate_win_rate_from_resnet(score)
            candidates.append(item)
        # A search that ran out of time historically labels even a winning move as an estimate.
        forced = not expired and len(moves[0][0]) == len(self.state.hand)
        source = "forced_win" if forced else "resnet_est"
        return self.result(candidates, "base_resnet", estimate_source=source, finished=finished)

    def solve_worlds(
        self, solve_perfect_endgame: Callable[..., Any], actions: list[list[int]],
        priors: list[float], prior_weight: float, max_worlds: int, exact_only: bool,
    ) -> list[list[float]]:
        state = self.state
        worlds, self.belief = sample_determinizations(state, max_worlds, rng=self.rng, config=self.belief_config, stratified=True)
        keys = [tuple(action) for action in actions]
        rows: list[list[float]] = []
        attempted = 0

        def _solve_one_world(w: dict[str, list[int]], limit_ms: int) -> Any:
            return solve_perfect_endgame(
                hands=w,
                current_pos=state.position,
                last_move=state.last_move,
                last_move_pos=state.last_move_pos,
                bomb_count=state.bomb_count,
                landlord_moves=state.landlord_moves_count,
                peasant_moves=state.peasant_moves_count,
                base_score=state.base_score,
                max_multiplier=state.max_multiplier or 0,
                candidate_actions=actions,
                max_nodes=2_000_000,
                time_limit_ms=limit_ms,
            )

        wave_size = max(self.workers * 2, 4)
        world_cursor = 0

        with ThreadPoolExecutor(max_workers=self.workers) as tpool:
            while world_cursor < len(worlds):
                rem_ms = (self.deadline - time.perf_counter()) * 1000.0
                if rem_ms <= 25.0:
                    break
                # Keep probe fast on wave 1 so if the tree is too deep we preserve budget for PIMC.
                if world_cursor == 0:
                    per_world_ms = int(min(max(rem_ms * 0.18, 60.0), 260.0))
                else:
                    per_world_ms = int(min(max(rem_ms * 0.30, 60.0), 380.0))

                wave = worlds[world_cursor : world_cursor + wave_size]
                world_cursor += len(wave)

                futs = [tpool.submit(_solve_one_world, w, per_world_ms) for w in wave]
                wave_solved = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    attempted += 1
                    self.nodes_searched += int(res.nodes_searched)
                    row = _endgame_row(res, state, keys)
                    if row is not None:
                        rows.append(row)
                        wave_solved += 1

                if exact_only:
                    continue
                # A slow first wave risks survivorship bias. Leave time for rollouts.
                if world_cursor <= wave_size and wave_solved < math.ceil(0.75 * len(wave)):
                    break
                if _endgame_consensus(rows, priors, prior_weight, rem_ms):
                    break

        minimum = 1 if exact_only else min(6, max(4, attempted // 2))
        rate = 0.25 if exact_only else 0.80
        if len(rows) < minimum or len(rows) < rate * attempted:
            return []
        return rows

    def endgame(
        self, solver: Callable[..., Any], top_k: int, scale: float, max_worlds: int, exact_only: bool,
    ) -> dict[str, Any] | None:
        selected = _select_top_k_candidates(
            self.scored, len(self.state.hand), top_k, gap_cutoff=0.10, special_margin=0.06, min_keep=2,
        )
        actions = [a for a, _ in selected]
        priors = [score * scale for _, score in selected]
        farmer = self.state.position != "landlord"
        weight = 0.125 if farmer else 0.0625
        rows = self.solve_worlds(solver, actions, priors, weight, max_worlds, exact_only)
        if not rows:
            return None

        n = len(rows)
        ranked = []
        for i, (cards, score) in enumerate(selected):
            adp = sum(row[i] for row in rows) / n
            wp = sum(row[i] > 0 for row in rows) / n
            if exact_only or n == 1:
                rank = adp + 1e-4 * score
            elif i == 0:
                rank = 0.0
            else:
                mean, error = _mean_and_error([row[i] - row[0] for row in rows])
                adjusted, se = _shrink_difference(mean, error, n, priors[i] - priors[0], weight * n)
                rank = adjusted - (0.75 if farmer else 0.35) * se
            ranked.append((rank, self.candidate(cards, score, adp, wp, solved=n)))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        candidates = [item for _, item in ranked]
        if not exact_only and _is_real_registry(self.registry) and len(candidates) >= 2:
            self.verify_override(candidates, actions[0])
        return self.result(candidates, "endgame_exact", worlds=n)

    def verify_override(self, candidates: list[dict[str, Any]], incumbent: list[int]) -> None:
        """Check close exact decisions under imperfect information, preserving other ranks."""
        best = candidates[0]
        if self.state.position != "landlord":
            # Perfect information can overstate the farmers' ability to coordinate.
            if best["cards"] == incumbent:
                return
            mean, error = self.verify_pair(incumbent, best["cards"], 0.22)
            if mean < -error:
                index = next(i for i, item in enumerate(candidates) if item["cards"] == incumbent)
                candidates.insert(0, candidates.pop(index))
        elif best["cards"] == incumbent:
            # Confirm a landlord challenger blocked by the confidence penalty.
            index = max(range(1, len(candidates)), key=lambda i: candidates[i]["search_adp"])
            challenger = candidates[index]
            if challenger["search_adp"] > best["search_adp"] + 0.05:
                mean, error = self.verify_pair(incumbent, challenger["cards"], 0.20)
                if mean > 0.5 * error:
                    candidates.insert(0, candidates.pop(index))

    def verify_pair(
        self, incumbent: list[int], alternative: list[int], seconds: float,
    ) -> tuple[float, float]:
        """Return the paired advantage and error. Insufficient evidence leaves the order intact."""
        if self.deadline - time.perf_counter() <= 0.04:
            return 0.0, 1.0
        self.registry.load_resnet()
        if self.registry.has_student():
            self.registry.load_student()
        else:
            self.registry.load_adp()
        end = min(self.deadline - 0.02, time.perf_counter() + seconds)
        if end <= time.perf_counter() + 0.02:
            return 0.0, 1.0

        payload = _play_payload(self.state, solve_leaves=False)
        differences: list[float] = []
        worlds, _ = sample_determinizations(self.state, 48, rng=self.rng, config=self.belief_config)
        cursor = 0
        while time.perf_counter() < end and len(differences) < 160:
            if cursor + 16 > len(worlds):
                worlds, _ = sample_determinizations(self.state, 48, rng=self.rng, config=self.belief_config)
                cursor = 0
            batch = _eval_play_world_batch(
                payload, worlds[cursor:cursor + 16], [incumbent, alternative],
                self.rollout_policy, registry=self.registry,
            )
            cursor += 16
            differences.extend(pair[1][0] - pair[0][0] for pair in batch)
        if len(differences) < 16:
            return 0.0, 1.0
        return _mean_and_error(differences)

    def pimc(self, selected: _ScoredMoves, scale: float, position_unit: float) -> dict[str, Any]:
        moves = [_RolloutMove(cards, score) for cards, score in selected]
        self.run_rollouts(moves, scale)
        worlds = moves[0].count
        if not worlds:
            return self.prior_result(selected, scale, expired=True)

        prior_n = 22.0 if self.state.position == "landlord" else 20.0
        error_floor = 0.045 * float(self.state.base_score) * position_unit
        ranked = sorted(
            moves, reverse=True,
            key=lambda move: move.rank(moves[0], scale, prior_n, error_floor),
        )
        candidates = [
            self.candidate(
                move.cards, move.prior, move.score / max(1, move.count),
                move.wins / max(1, move.count), rollouts=move.count,
            )
            for move in ranked
        ]
        return self.result(
            candidates, "pimc_rollout", worlds=worlds, simulations=sum(m.count for m in moves),
        )

    def run_rollouts(self, moves: list[_RolloutMove], scale: float) -> None:
        """Keep each in-flight batch paired with the moves active when it was submitted."""
        state, registry = self.state, self.registry
        workers, rollout_policy = self.workers, self.rollout_policy
        landlord = state.position == "landlord"
        payload = _play_payload(state, solve_leaves=landlord)
        pool = _get_or_create_pool(
            workers, registry,
            allow_cold_start=self.deadline - time.perf_counter() >= _COLD_POOL_MIN_BUDGET_SEC,
        )
        deadline = self.deadline if pool is None else self.deadline - _POOL_DEADLINE_MARGIN_SEC
        batch_size = max(workers * 8, 32)
        worlds, self.belief = sample_determinizations(state, batch_size, rng=self.rng, config=self.belief_config)
        cursor = 0
        active = moves
        sim_rate: float | None = None

        def next_worlds() -> list[dict[str, list[int]]]:
            nonlocal cursor, worlds
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return []
            if sim_rate is not None:
                size = _task_size(sim_rate / len(active), remaining)
            elif pool is not None:
                size = 2
            elif landlord and _is_real_registry(registry):
                size = max(1, min(6, 24 // len(active)))
            else:
                size = 1
            if cursor + size > len(worlds):
                worlds, _ = sample_determinizations(state, max(batch_size, size * 2), rng=self.rng, config=self.belief_config)
                cursor = 0
            cursor += size
            return worlds[cursor - size:cursor]

        def record(batch: list[list[tuple[float, float]]], submitted: list[_RolloutMove]) -> None:
            nonlocal active
            for row in batch:
                base_score, base_win = row[0]
                for i, move in enumerate(submitted):
                    score, win = row[i]
                    move.score += score
                    move.wins += win
                    move.count += 1
                    if i:
                        move.differences.append(score - base_score)
                        move.win_differences.append(win - base_win)
            active = _prune_rollouts(active, scale)

        if pool is None:
            _preload_rollouts(registry)
            while chunk := next_worlds():
                actions = [move.cards for move in active]
                started = time.perf_counter()
                batch = _eval_play_world_batch(payload, chunk, actions, rollout_policy, registry=registry)
                sim_rate = len(chunk) * len(active) / max(time.perf_counter() - started, 1e-6)
                record(batch, active)
            return

        in_flight: dict[Any, tuple[int, float, list[_RolloutMove]]] = {}

        def submit() -> None:
            if chunk := next_worlds():
                actions = [move.cards for move in active]
                future = pool.submit(_eval_play_world_batch, payload, chunk, actions, rollout_policy)
                in_flight[future] = (len(chunk) * len(active), time.perf_counter(), active)

        for _ in range(workers):
            submit()
        while in_flight:
            future = next(as_completed(list(in_flight)))
            simulations, started, submitted = in_flight.pop(future)
            batch = future.result()
            sim_rate = simulations / max(time.perf_counter() - started, 1e-6)
            record(batch, submitted)
            submit()


@dataclass
class _RolloutMove:
    """Totals for one move, with paired differences only on its own sampled worlds."""

    cards: list[int]
    prior: float
    count: int = 0
    score: float = 0.0
    wins: float = 0.0
    differences: list[float] = field(default_factory=list)
    win_differences: list[float] = field(default_factory=list)

    def mean_difference(self) -> float:
        return sum(self.differences) / max(1, self.count)

    def rank(
        self, incumbent: _RolloutMove, scale: float, prior_n: float, error_floor: float,
    ) -> float:
        if self is incumbent:
            return 0.0
        n = self.count
        mean = self.mean_difference()
        win_gain = sum(self.win_differences) / max(1, n)
        prior_gain = self.prior * scale - incumbent.prior * scale
        if n < 24 or mean <= 0.0 or win_gain < -1e-9:
            return -1.0 + prior_gain

        # Keep a floor on uncertainty even with many samples from a biased rollout policy.
        variance = sum((d - mean) ** 2 for d in self.differences) / (n - 1)
        error = math.sqrt(variance / n + error_floor * error_floor)
        adjusted, se = _shrink_difference(mean, error, n, prior_gain, prior_n)
        new_bomb = is_bomb_or_rocket(self.cards) and not is_bomb_or_rocket(incumbent.cards)
        lower_bound = adjusted - (2.30 if new_bomb else 1.95) * se
        return lower_bound if lower_bound > 0.0 else lower_bound - 1e-3


def _prune_rollouts(active: list[_RolloutMove], scale: float) -> list[_RolloutMove]:
    """Progressively narrow the field, retaining the incumbent and at least one rival."""
    incumbent = active[0]
    if len(active) <= 2 or incumbent.count < 16:
        return active
    challengers = active[1:]
    best_mean = max([0.0] + [m.mean_difference() for m in challengers if m.count >= 48])
    kept = [incumbent]
    for move in challengers:
        if move.count < 16:
            kept.append(move)
            continue
        mean, se = _mean_and_error(move.differences)
        prior_gain = (move.prior - incumbent.prior) * scale
        if move.count < 24:
            keep = not (mean + 3.0 * se < 0.0 and prior_gain < -0.15)
        else:
            keep = mean + 2.5 * se >= 0.0
            if move.count >= 48:
                keep = keep and mean + 1.8 * se >= best_mean
        if keep:
            kept.append(move)
    if len(kept) == 1:
        kept.append(max(challengers, key=_RolloutMove.mean_difference))
    return kept


# ---------------------------------------------------------------------------
# Main API 1: search_play
# ---------------------------------------------------------------------------


def search_play(
    state: GameState,
    registry: ModelRegistry,
    budget_sec: float = 10.0,
    top_k: int = 6,
    workers: int = 4,
    mode: str = "auto",
    rollout_policy: str = "adp",
    seed: int | None = None,
    *,
    belief_config: BeliefConfig | None = None,
) -> dict[str, Any]:
    """Test-time search for the best card-playing action in `state`.

    Modes:
    - `"fast"` (or `budget_sec <= 0.05`): play root scores without search.
    - `"auto"`: try exact endgame solving when eligible, then fall back to rollouts.
    - `"search"` / `"pimc"`: prune by the play prior and run PIMC rollouts directly.
    - `"endgame"`: prioritize C++ Exact Endgame Solver.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    workers = max(1, int(workers))
    budget_sec = validate_budget(budget_sec)
    deadline = t0 + budget_sec

    actions = legal_actions(state.hand, state.last_move)
    if not actions:
        raise ValueError(
            f"No legal actions available for position={state.position}, "
            f"hand={state.hand}, last_move={state.last_move}"
        )

    root_blend = getattr(registry, "root_student", None) is not None
    if len(actions) == 1:
        return _forced_play(state, registry, actions, root_blend, t0)

    raw_scored = registry.score_actions_resnet(state, actions)
    resnet_scores = {tuple(sorted(a)): round(float(q), 4) for a, q in raw_scored}
    root_stats = {
        "root_blend": root_blend,
        # Preserve the unrounded argmax even when it falls outside top-K.
        "resnet_best_action": sorted(max(raw_scored, key=lambda pair: pair[1])[0]),
    }
    prior = blend_root_scores(state, registry, raw_scored)
    scored = sorted(
        [(sorted(a), float(s)) for a, s in prior],
        key=lambda x: x[1],
        reverse=True,
    )
    search = _PlaySearch(
        state=state, registry=registry, scored=scored, resnet_scores=resnet_scores,
        root_stats=root_stats, started=t0, deadline=deadline, rng=rng, workers=workers,
        rollout_policy=rollout_policy, belief_config=belief_config,
    )
    if mode == "fast" or budget_sec <= 0.05:
        # Fast responses report search_adp in the original network units.
        return search.prior_result(scored[:max(top_k, 1)], scale=1.0)

    unit = _position_unit(state)
    scale = 8.0 * float(state.base_score) * unit
    limit = max(1, int(top_k))
    if mode in ("auto", "endgame"):
        functions = _load_endgame_fns()
        if functions and functions[0](state.cards_left) and time.perf_counter() < deadline - 0.02:
            result = search.endgame(
                functions[1], limit, scale, max_worlds=96 if budget_sec >= 0.8 else 48,
                exact_only=mode == "endgame",
            )
            if result is not None:
                return result

    # Focus landlord rollouts on four moves. Farmers keep a wider field.
    farmer = state.position != "landlord"
    selected = _select_top_k_candidates(
        scored, len(state.hand), limit if farmer else min(limit, 4),
        gap_cutoff=0.075 if farmer else 0.055, special_margin=0.035,
        min_keep=2 if mode == "search" else 1,
    )
    if len(selected) == 1:
        return search.prior_result(scored[:max(top_k, 1)], scale)
    return search.pimc(selected, scale, unit)


# ---------------------------------------------------------------------------
# Bidding Helpers & Main API 2: search_bid
# ---------------------------------------------------------------------------

_SEAT_ALIASES: dict[Any, int] = {
    "first": 0,
    "second": 1,
    "third": 2,
    "seat_0": 0,
    "seat_1": 1,
    "seat_2": 2,
    "p0": 0,
    "p1": 1,
    "p2": 2,
    "0": 0,
    "1": 1,
    "2": 2,
    0: 0,
    1: 1,
    2: 2,
}


def _bid_seat(position: Any, default: int) -> int:
    if position is None:
        return default
    key = position.strip().lower() if isinstance(position, str) else position
    if key not in _SEAT_ALIASES:
        raise ValueError(f"Unknown bidding seat {position!r}")
    return _SEAT_ALIASES[key]


def _parse_bid_history(
    bid_history: list[dict[str, Any]], rule_mode: str
) -> list[tuple[int, Any]]:
    """Parse raw `bid_history` dicts into canonical `(seat_idx, action)` tuples."""
    parsed: list[tuple[int, Any]] = []
    for idx, entry in enumerate(bid_history):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid bid history entry {idx}")
        raw_seat = entry.get("seat", entry.get("pos", entry.get("position", idx % 3)))
        seat = _bid_seat(raw_seat, idx % 3)
        raw_act = entry.get("action", entry.get("bid", 0 if rule_mode == "score" else "pass"))
        if rule_mode == "score":
            if isinstance(raw_act, str):
                s = raw_act.strip().lower()
                act: Any = 0 if s in ("pass", "0", "") else int(s)
            else:
                act = int(raw_act)
            if act not in range(4):
                raise ValueError(f"Invalid score bid {raw_act!r}")
        else:
            s = str(raw_act).strip().lower()
            if s in ("call", "1", "叫", "叫地主"):
                act = "call"
            elif s in ("rob", "2", "3", "抢", "抢地主"):
                act = "rob"
            elif s in ("pass", "0", "", "不叫", "不抢", "过"):
                act = "pass"
            else:
                raise ValueError(f"Invalid classic bid {raw_act!r}")
        parsed.append((seat, act))
    return parsed


def _legal_bid_actions(
    parsed_history: list[tuple[int, Any]], rule_mode: str
) -> tuple[list[Any], dict[str, Any]]:
    """Return `(legal_actions, ctx)` for the current bidding turn."""
    if rule_mode == "score":
        max_bid = 0
        for _, a in parsed_history:
            if isinstance(a, int) and a > max_bid:
                max_bid = a
        legal: list[Any] = [0] + [b for b in (1, 2, 3) if b > max_bid]
        return legal, {"max_bid": max_bid}

    # Classic mode (欢乐斗地主叫/抢地主)
    has_caller = any(a == "call" for _, a in parsed_history)
    rob_count = sum(1 for _, a in parsed_history if a == "rob")
    if not has_caller:
        return ["pass", "call"], {"phase": "call", "rob_count": 0}
    return ["pass", "rob"], {"phase": "rob", "rob_count": rob_count}


def _sl_score_bid_decision(sl_score: float, max_bid: int) -> int:
    """AlphaDou SLModel calibrated thresholds for 0/1/2/3 score bidding."""
    if sl_score > 0.10:
        desired = 3
    elif sl_score > 0.0:
        desired = 2
    elif sl_score > -0.10:
        desired = 1
    else:
        desired = 0
    return desired if desired > max_bid else 0


def _sl_classic_bid_decision(sl_score: float, phase: str, rob_count: int) -> str:
    """SLModel heuristic policy for Classic Mode call/rob bidding."""
    if phase == "call":
        return "call" if sl_score > -0.05 else "pass"
    return "rob" if sl_score > (0.08 + 0.08 * rob_count) else "pass"


def _bid17_classic_bid_decision(ll_unit_adp: float, phase: str, rob_count: int) -> str:
    """Classic-Mode Bid17Net calibrated policy for call/rob bidding (calibrated on dev200)."""
    if phase == "call":
        return "call" if ll_unit_adp > -0.30 else "pass"
    return "rob" if ll_unit_adp > (0.15 + 0.25 * rob_count) else "pass"


def _double20_classic_decision(unit_adp: float, win_rate: float) -> tuple[str, int]:
    """Classic-Mode Double20Net tiered decision rule (calibrated on dev200)."""
    if unit_adp >= 0.20 and win_rate >= 0.56:
        return "super_double", 4
    if unit_adp >= 0.15 and win_rate >= 0.53:
        return "double", 2
    return "no_double", 1


def _resolve_bidding_outcome(
    my_seat: int,
    my_action: Any,
    parsed_history: list[tuple[int, Any]],
    rule_mode: str,
    sl_by_seat: dict[int, float],
    classic_by_seat: dict[int, float] | None = None,
) -> tuple[int | None, int]:
    """Simulate bidding to completion after `(my_seat, my_action)`.

    Returns `(landlord_seat, base_score)` where `landlord_seat is None` means redeal (0 score).
    """
    seq = list(parsed_history) + [(my_seat, my_action)]

    if rule_mode == "score":
        max_bid = 0
        winner: int | None = None
        acted: set[int] = set()
        for seat, act in seq:
            acted.add(seat)
            b = int(act)
            if b > max_bid:
                max_bid = b
                winner = seat
                if max_bid >= 3:
                    return winner, 3

        for seat in (0, 1, 2):
            if seat in acted:
                continue
            b = _sl_score_bid_decision(sl_by_seat[seat], max_bid)
            acted.add(seat)
            if b > max_bid:
                max_bid = b
                winner = seat
                if max_bid >= 3:
                    return winner, 3

        return (winner, max_bid) if winner is not None and max_bid > 0 else (None, 0)

    # Classic mode (叫/抢地主) exact state machine:
    caller_seat: int | None = None
    last_bidder: int | None = None
    rob_count = 0
    passed_before_call: set[int] = set()
    rob_acted: set[int] = set()
    caller_robbed_back = False

    for seat, act in seq:
        if caller_seat is None:
            if act == "call":
                caller_seat = seat
                last_bidder = seat
            else:
                passed_before_call.add(seat)
        else:
            if seat == caller_seat:
                caller_robbed_back = True
                if act == "rob":
                    rob_count += 1
                    last_bidder = seat
            else:
                rob_acted.add(seat)
                if act == "rob":
                    rob_count += 1
                    last_bidder = seat

    # Finish Phase 1 (Call) if nobody called yet.
    def _opp_classic(seat_id: int, phase: str, r_cnt: int) -> str:
        if classic_by_seat is not None:
            return _bid17_classic_bid_decision(classic_by_seat[seat_id], phase, r_cnt)
        return _sl_classic_bid_decision(sl_by_seat[seat_id], phase, r_cnt)

    if caller_seat is None:
        for seat in (0, 1, 2):
            if seat in passed_before_call:
                continue
            act = _opp_classic(seat, "call", 0)
            if act == "call":
                caller_seat = seat
                last_bidder = seat
                break
            else:
                passed_before_call.add(seat)
        if caller_seat is None:
            return None, 0

    # Finish Phase 2 (Rob): remaining seats after caller_seat that didn't pass before call.
    for seat in (0, 1, 2):
        if seat == caller_seat or seat in passed_before_call or seat in rob_acted:
            continue
        act = _opp_classic(seat, "rob", rob_count)
        rob_acted.add(seat)
        if act == "rob":
            rob_count += 1
            last_bidder = seat

    # Final rob-back chance for caller_seat if at least one player robbed.
    if rob_count > 0 and not caller_robbed_back:
        act = _opp_classic(caller_seat, "rob", rob_count)
        if act == "rob":
            rob_count += 1
            last_bidder = caller_seat

    return last_bidder, (2 ** rob_count)


def _seat_to_role(seat: int, landlord_seat: int) -> str:
    if seat == landlord_seat:
        return "landlord"
    if seat == (landlord_seat + 1) % 3:
        return "landlord_down"
    return "landlord_up"


def _eval_bid_world_batch(
    my_seat: int,
    my_sl: float,
    parsed_history: list[tuple[int, Any]],
    rule_mode: str,
    legal_actions_list: list[Any],
    worlds: list[dict[str, Any]],
    registry: ModelRegistry | None = None,
) -> tuple[list[list[tuple[float, float, float]]], int]:
    """Evaluate all legal bidding actions on each world in `worlds` (CRN + landlord rollout cache).

    Returns `(per_world_metrics, total_cardplay_rollouts)` where each world entry has
    `[(adp, win, is_landlord), ...]` aligned with `legal_actions_list`.
    """
    reg = registry if registry is not None else _WORKER_REGISTRY
    assert reg is not None, "Worker registry not initialized"

    other_seats = [s for s in (0, 1, 2) if s != my_seat]
    default_mult = {"landlord": 1, "landlord_down": 1, "landlord_up": 1}

    # Resolve the bidding for every world and action first, so each distinct landlord seat
    # is simulated only once per world.
    resolutions: list[list[tuple[int | None, int]]] = []
    game_index: dict[tuple[int, int], int] = {}  # (world, landlord seat) -> game
    games: list[dict[str, list[int]]] = []
    bottoms: list[list[int]] = []
    for w_idx, w in enumerate(worlds):
        hands17: dict[int, list[int]] = w["hands17"]
        sl_by_seat = {my_seat: my_sl}
        for s in other_seats:
            sl_by_seat[s] = float(reg.score_bid_sl(hands17[s]))
        resolved = [
            _resolve_bidding_outcome(
                my_seat, act, parsed_history, rule_mode, sl_by_seat, None
            )
            for act in legal_actions_list
        ]
        resolutions.append(resolved)
        for l_seat, b_score in resolved:
            if l_seat is None or b_score <= 0 or (w_idx, l_seat) in game_index:
                continue
            game_index[w_idx, l_seat] = len(games)
            games.append({
                "landlord": sorted(hands17[l_seat] + w["bottom"]),
                "landlord_down": list(hands17[(l_seat + 1) % 3]),
                "landlord_up": list(hands17[(l_seat + 2) % 3]),
            })
            bottoms.append(w["bottom"])

    outcomes = _simulate_games(
        worlds=games,
        three_landlord_cards=bottoms,
        first_actions=None,
        registry=reg,
        start_pos="landlord",
        played_cards={p: [] for p in POSITIONS},
        action_seq=[],
        last_move=[],
        last_move_pos=None,
        bomb_count=0,
        landlord_moves_count=0,
        peasant_moves_count=0,
        rollout_policy="adp",
    )

    per_world_out: list[list[tuple[float, float, float]]] = []
    for w_idx, resolved in enumerate(resolutions):
        world_metrics: list[tuple[float, float, float]] = []
        for l_seat, b_score in resolved:
            if l_seat is None or b_score <= 0:
                world_metrics.append((0.0, 0.0, 0.0))
                continue
            my_role = _seat_to_role(my_seat, l_seat)
            outcome = outcomes[game_index[w_idx, l_seat]]
            sc = _score_outcome_for_pos(outcome, my_role, b_score, default_mult, None)
            win_val = 1.0 if sc > 0.0 else 0.0
            world_metrics.append((sc, win_val, 1.0 if my_seat == l_seat else 0.0))
        per_world_out.append(world_metrics)

    return per_world_out, len(games)


def _bid_history_log_likelihood(
    parsed_history: list[tuple[int, Any]],
    my_seat: int,
    classic_by_seat: dict[int, float],
    temp: float = 0.25,
) -> float:
    """Compute exact Bayesian log P(opponent Classic bid actions | Bid17Net scores)."""
    ll = 0.0
    has_caller = False
    rob_count = 0
    for seat, act in parsed_history:
        if seat != my_seat:
            s = classic_by_seat[seat]
            if not has_caller:
                x = (s - (-0.30)) / temp
                p_call = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))
                p = p_call if act == "call" else (1.0 - p_call)
            else:
                x = (s - (0.15 + 0.25 * rob_count)) / temp
                p_rob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))
                p = p_rob if act == "rob" else (1.0 - p_rob)
            ll += math.log(max(1e-4, p))
        if act == "call":
            has_caller = True
        elif act == "rob":
            rob_count += 1
    return ll


def _search_bid_classic_bayesian(
    my_hand: list[int],
    my_seat: int,
    my_sl: float,
    parsed_history: list[tuple[int, Any]],
    legal_acts: list[Any],
    registry: ModelRegistry,
    deadline: float,
    t0: float,
    rng: random.Random,
    target_worlds: int = 512,
    temp: float = 0.25,
) -> dict[str, Any]:
    """Bayesian Bid17Net likelihood-weighted Classic MC bidding using batched 3-player Double20Net."""
    import numpy as _np
    import torch as _torch
    from doudizhu_ai.bid_double_net import (
        _to_counts,
        encode_bid17_counts,
        predict_double20_batch,
    )

    other_seats = [s for s in (0, 1, 2) if s != my_seat]
    my_ll = float(registry.score_bid17_classic(my_hand)["ll_unit_adp"])
    b17_model = registry.load_bid17()
    d20_model = registry.load_double20()

    num_acts = len(legal_acts)
    chunk_size = 128
    all_log_w: list[float] = []
    all_metrics: list[list[tuple[float, float, float]]] = []
    worlds_evaluated = 0
    simulations_run = 0

    while worlds_evaluated < target_worlds:
        if worlds_evaluated > 0 and time.perf_counter() >= deadline:
            break
        n_batch = min(chunk_size, target_worlds - worlds_evaluated)
        # Sample uniform random opponent hands & bottom so importance weights are exact posterior weights.
        worlds = sample_bidding_worlds(my_hand, my_seat, [], n_batch, rng=rng)
        if not worlds:
            break

        opp_hands = _np.empty((len(worlds) * 2, 15), dtype=_np.int16)
        for wi, w in enumerate(worlds):
            opp_hands[2 * wi] = _to_counts(w["hands17"][other_seats[0]])
            opp_hands[2 * wi + 1] = _to_counts(w["hands17"][other_seats[1]])
        r17, g17 = encode_bid17_counts(opp_hands)
        with _torch.inference_mode():
            opp_ll = b17_model(_torch.from_numpy(r17), _torch.from_numpy(g17))[:, 0].numpy()

        resolutions: list[list[tuple[int | None, int]]] = []
        game_index: dict[tuple[int, int], int] = {}
        games: list[dict[str, list[int]]] = []
        bottoms: list[list[int]] = []
        batch_log_w: list[float] = []

        for wi, w in enumerate(worlds):
            c_by = {
                my_seat: my_ll,
                other_seats[0]: float(opp_ll[2 * wi]),
                other_seats[1]: float(opp_ll[2 * wi + 1]),
            }
            batch_log_w.append(_bid_history_log_likelihood(parsed_history, my_seat, c_by, temp=temp))
            resolved = [
                _resolve_bidding_outcome(my_seat, act, parsed_history, "classic", c_by, c_by)
                for act in legal_acts
            ]
            resolutions.append(resolved)
            for l_seat, b_score in resolved:
                if l_seat is None or b_score <= 0 or (wi, l_seat) in game_index:
                    continue
                game_index[wi, l_seat] = len(games)
                games.append({
                    "landlord": sorted(w["hands17"][l_seat] + w["bottom"]),
                    "landlord_down": list(w["hands17"][(l_seat + 1) % 3]),
                    "landlord_up": list(w["hands17"][(l_seat + 2) % 3]),
                })
                bottoms.append(w["bottom"])

        d20_cache: dict[tuple[int, int], tuple[float, float]] = {}
        if games:
            n_g = len(games)
            h_arr = _np.empty((3 * n_g, 15), dtype=_np.int16)
            b_arr = _np.empty((3 * n_g, 15), dtype=_np.int16)
            r_arr = _np.empty(3 * n_g, dtype=_np.int64)
            for gi, g in enumerate(games):
                bc = _to_counts(bottoms[gi])
                base = 3 * gi
                h_arr[base] = _to_counts(g["landlord"])
                h_arr[base + 1] = _to_counts(g["landlord_down"])
                h_arr[base + 2] = _to_counts(g["landlord_up"])
                b_arr[base : base + 3] = bc
                r_arr[base], r_arr[base + 1], r_arr[base + 2] = 0, 1, 2
            evs, wps, _ = predict_double20_batch(d20_model, h_arr, b_arr, r_arr)
            for (wi, l_seat), gi in game_index.items():
                base = 3 * gi
                est_ll_u = (
                    0.722 * float(evs[base])
                    - 0.545 * (float(evs[base + 1]) + float(evs[base + 2]))
                    + 0.234
                )
                est_ll_wp = (
                    0.50 * float(wps[base])
                    + 0.25 * (1.0 - float(wps[base + 1]))
                    + 0.25 * (1.0 - float(wps[base + 2]))
                )
                d20_cache[wi, l_seat] = (est_ll_u, est_ll_wp)

        for wi, resolved in enumerate(resolutions):
            wm: list[tuple[float, float, float]] = []
            for l_seat, b_score in resolved:
                if l_seat is None or b_score <= 0:
                    wm.append((0.0, 0.0, 0.0))
                    continue
                est_ll_u, est_ll_wp = d20_cache[wi, l_seat]
                my_role = _seat_to_role(my_seat, l_seat)
                if my_role == "landlord":
                    sc = 2.0 * est_ll_u * float(b_score)
                    wr = est_ll_wp
                else:
                    sc = -est_ll_u * float(b_score)
                    wr = 1.0 - est_ll_wp
                wm.append((sc, wr, 1.0 if my_seat == l_seat else 0.0))
            all_metrics.append(wm)

        all_log_w.extend(batch_log_w)
        worlds_evaluated += len(worlds)
        simulations_run += len(games)

    if not all_log_w:
        chosen = legal_acts[0]
        return {
            "best_action": chosen,
            "strategy_used": "mc_bid_rollout",
            "win_rate": 0.5,
            "win_rate_source": "mc_bid_rollout",
            "sl_score": round(my_sl, 4),
            "candidates": [
                {"action": act, "expected_adp": 0.0, "win_rate": 0.5, "landlord_rate": 0.0, "rollouts": 0}
                for act in legal_acts
            ],
            "stats": {
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "rule_mode": "classic",
            },
        }

    lw = _np.array(all_log_w, dtype=_np.float64)
    lw -= float(_np.max(lw))
    w_norm = _np.exp(lw)
    w_norm /= float(_np.sum(w_norm))

    sum_adp = [0.0] * num_acts
    sum_win = [0.0] * num_acts
    sum_ll = [0.0] * num_acts
    for wt, wm in zip(w_norm, all_metrics):
        wf = float(wt)
        for i, (sc, wr, is_l) in enumerate(wm):
            sum_adp[i] += wf * sc
            sum_win[i] += wf * wr
            sum_ll[i] += wf * is_l

    cands_out = [
        {
            "action": act,
            "expected_adp": round(sum_adp[i], 4),
            "win_rate": round(sum_win[i], 4),
            "landlord_rate": round(sum_ll[i], 4),
            "rollouts": worlds_evaluated,
        }
        for i, act in enumerate(legal_acts)
    ]
    cands_out.sort(key=lambda x: x["expected_adp"], reverse=True)
    best_act = cands_out[0]["action"]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "best_action": best_act,
        "strategy_used": "mc_bid_rollout",
        "win_rate": cands_out[0]["win_rate"],
        "win_rate_source": "mc_bid_rollout",
        "sl_score": round(my_sl, 4),
        "candidates": cands_out,
        "stats": {
            "elapsed_ms": round(elapsed_ms, 2),
            "simulations_run": simulations_run,
            "worlds_evaluated": worlds_evaluated,
            "rule_mode": "classic",
        },
    }


def search_bid(
    hand17: list[int],
    position: str,
    bid_history: list[dict[str, Any]],
    rule_mode: str,
    registry: ModelRegistry,
    budget_sec: float = 5.0,
    workers: int = 4,
    seed: int | None = None,
) -> dict[str, Any]:
    """Monte Carlo bidding search for Classic Mode (`call`/`rob`/`pass`) or Score Mode (`0`/`1`/`2`/`3`)."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    workers = max(1, int(workers))
    budget_sec = validate_budget(budget_sec)
    deadline = t0 + budget_sec

    rule_norm = rule_mode.strip().lower()
    if rule_norm not in ("classic", "score"):
        raise ValueError(f"Unsupported rule_mode={rule_mode!r}; expected 'classic' or 'score'.")

    my_hand = sorted(hand17)
    my_seat = _bid_seat(position, len(bid_history) % 3)
    parsed_history = _parse_bid_history(bid_history, rule_norm)
    legal_acts, bid_ctx = _legal_bid_actions(parsed_history, rule_norm)

    my_sl = float(registry.score_bid_sl(my_hand))
    use_classic_net = (
        rule_norm == "classic"
        and hasattr(registry, "has_bid_double")
        and registry.has_bid_double()
    )

    # Fast path: Classic-Mode Bid17Net (when enabled) or SLModel heuristic.
    if budget_sec <= 0.05 or len(legal_acts) == 1:
        if use_classic_net:
            b17 = registry.score_bid17_classic(my_hand)
            ll_adp = float(b17["ll_unit_adp"])
            fm_adp = float(b17["fm_unit_adp"])
            ll_wp = float(b17["ll_wp"])
            if len(legal_acts) == 1:
                chosen = legal_acts[0]
            else:
                chosen = _bid17_classic_bid_decision(
                    ll_adp, bid_ctx["phase"], bid_ctx["rob_count"]
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cands_out = [
                {
                    "action": act,
                    "expected_adp": round(
                        (2.0 * ll_adp) if act in ("call", "rob") else fm_adp, 4
                    ),
                    "win_rate": round(ll_wp if act in ("call", "rob") else float(b17["fm_wp"]), 4),
                    "landlord_rate": None,
                    "rollouts": 0,
                }
                for act in legal_acts
            ]
            cands_out.sort(key=lambda x: (x["action"] == chosen, x["expected_adp"]), reverse=True)
            return {
                "best_action": chosen,
                "strategy_used": "bid17_net_fast",
                "win_rate": round(ll_wp, 4),
                "win_rate_source": "bid17_net_est",
                "sl_score": round(my_sl, 4),
                "candidates": cands_out,
                "stats": {
                    "elapsed_ms": round(elapsed_ms, 2),
                    "simulations_run": 0,
                    "worlds_evaluated": 0,
                    "rule_mode": rule_norm,
                    "bid17_ll_adp": round(ll_adp, 4),
                    "bid17_fm_adp": round(fm_adp, 4),
                },
            }

        if len(legal_acts) == 1:
            chosen = legal_acts[0]
        elif rule_norm == "score":
            chosen = _sl_score_bid_decision(my_sl, bid_ctx["max_bid"])
        else:
            chosen = _sl_classic_bid_decision(my_sl, bid_ctx["phase"], bid_ctx["rob_count"])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cands_out = [
            {
                "action": act,
                "expected_adp": round(my_sl if act == chosen else -abs(my_sl), 4),
                "win_rate": None,
                "landlord_rate": None,
                "rollouts": 0,
            }
            for act in legal_acts
        ]
        cands_out.sort(key=lambda x: (x["action"] == chosen, x["expected_adp"]), reverse=True)
        return {
            "best_action": chosen,
            "strategy_used": "sl_fast",
            "win_rate": estimate_win_rate_from_sl(my_sl),
            "win_rate_source": "sl_est",
            "sl_score": round(my_sl, 4),
            "candidates": cands_out,
            "stats": {
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "rule_mode": rule_norm,
            },
        }

    if use_classic_net:
        return _search_bid_classic_bayesian(
            my_hand=my_hand,
            my_seat=my_seat,
            my_sl=my_sl,
            parsed_history=parsed_history,
            legal_acts=legal_acts,
            registry=registry,
            deadline=deadline,
            t0=t0,
            rng=rng,
        )

    num_acts = len(legal_acts)
    sum_adp = [0.0] * num_acts
    sum_win = [0.0] * num_acts
    sum_landlord = [0.0] * num_acts
    worlds_evaluated = 0
    simulations_run = 0

    rem_sec = deadline - time.perf_counter()
    pool = _get_or_create_pool(
        workers, registry, allow_cold_start=(rem_sec >= _COLD_POOL_MIN_BUDGET_SEC)
    )

    world_batch_size = max(workers * 8, 32)
    world_queue = sample_bidding_worlds(my_hand, my_seat, bid_history, world_batch_size, rng=rng)
    world_idx = 0

    def _next_bid_worlds(k: int) -> list[dict[str, Any]]:
        nonlocal world_queue, world_idx
        if world_idx + k > len(world_queue):
            world_queue = sample_bidding_worlds(
                my_hand, my_seat, bid_history, max(world_batch_size, k * 2), rng=rng
            )
            world_idx = 0
        chunk = world_queue[world_idx : world_idx + k]
        world_idx += k
        return chunk

    for per_world_metrics, n_rollouts in _run_until_deadline(
        fn=_eval_bid_world_batch,
        make_args=lambda chunk: (my_seat, my_sl, parsed_history, rule_norm, legal_acts, chunk),
        next_worlds=_next_bid_worlds,
        pool=pool,
        workers=workers,
        deadline=deadline,
        registry=registry,
    ):
        simulations_run += n_rollouts
        for wm in per_world_metrics:
            worlds_evaluated += 1
            for i, (sc, win, is_l) in enumerate(wm):
                sum_adp[i] += sc
                sum_win[i] += win
                sum_landlord[i] += is_l

    cands_out = []
    for i, act in enumerate(legal_acts):
        ev = sum_adp[i] / max(1, worlds_evaluated)
        wr = sum_win[i] / max(1, worlds_evaluated)
        lr = sum_landlord[i] / max(1, worlds_evaluated)
        cands_out.append(
            {
                "action": act,
                "expected_adp": round(ev, 4),
                "win_rate": round(wr, 4),
                "landlord_rate": round(lr, 4),
                "rollouts": worlds_evaluated,
            }
        )

    cands_out.sort(key=lambda x: x["expected_adp"], reverse=True)
    best_act = cands_out[0]["action"]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "best_action": best_act,
        "strategy_used": "mc_bid_rollout",
        "win_rate": cands_out[0]["win_rate"],
        "win_rate_source": "mc_bid_rollout",
        "sl_score": round(my_sl, 4),
        "candidates": cands_out,
        "stats": {
            "elapsed_ms": round(elapsed_ms, 2),
            "simulations_run": simulations_run,
            "worlds_evaluated": worlds_evaluated,
            "rule_mode": rule_norm,
        },
    }


# ---------------------------------------------------------------------------
# Main API 3: search_double
# ---------------------------------------------------------------------------

_DOUBLE_OPTIONS: tuple[tuple[str, int], ...] = (
    ("no_double", 1),
    ("double", 2),
    ("super_double", 4),
)


def search_double(
    state: GameState,
    registry: ModelRegistry,
    budget_sec: float = 5.0,
    workers: int = 4,
    seed: int | None = None,
) -> dict[str, Any]:
    """Monte Carlo doubling search evaluating `no_double` (1x), `double` (2x), `super_double` (4x)."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    workers = max(1, int(workers))
    budget_sec = validate_budget(budget_sec)
    deadline = t0 + budget_sec

    my_pos = state.position
    # Post-bidding doubling happens before the first card is played (so Landlord leads play).
    # If invoked mid-game, play resumes from state.position.
    rollout_start_pos = "landlord" if not state.action_seq else state.position

    # Check if Classic-Mode Double20Net is applicable (pre-play with 3 revealed bottom cards).
    expected_hand_len = 20 if my_pos == "landlord" else 17
    d20_pred: dict[str, float] | None = None
    if (
        not state.action_seq
        and len(state.three_landlord_cards) == 3
        and len(state.hand) == expected_hand_len
        and hasattr(registry, "has_bid_double")
        and registry.has_bid_double()
    ):
        d20_pred = registry.score_double20_classic(
            state.hand, state.three_landlord_cards, my_pos
        )

    # Fast path: Double20Net (when applicable) or fallback heuristic without rollouts.
    if budget_sec <= 0.05:
        if d20_pred is not None:
            unit_adp = float(d20_pred["unit_adp"])
            wr = float(d20_pred["win_rate"])
            table_adp = float(d20_pred["table_adp"])
            chosen_name, chosen_mult = _double20_classic_decision(unit_adp, wr)
            scale_base = float(state.base_score) * table_adp
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cands_out = [
                {
                    "action": name,
                    "multiplier": mult,
                    "expected_adp": round(scale_base * mult, 4),
                    "win_rate": round(wr, 4),
                    "rollouts": 0,
                }
                for name, mult in _DOUBLE_OPTIONS
            ]
            cands_out.sort(key=lambda x: (x["action"] == chosen_name, x["expected_adp"]), reverse=True)
            return {
                "best_action": chosen_name,
                "multiplier": chosen_mult,
                "strategy_used": "double20_net_fast",
                "win_rate": round(wr, 4),
                "win_rate_source": "double20_net_est",
                "candidates": cands_out,
                "stats": {
                    "elapsed_ms": round(elapsed_ms, 2),
                    "simulations_run": 0,
                    "worlds_evaluated": 0,
                    "base_ev": round(scale_base, 4),
                    "base_se": None,
                    "win_rate": round(wr, 4),
                    "double20_unit_adp": round(unit_adp, 4),
                    "double20_log2_mult": round(float(d20_pred["log2_mult"]), 4),
                    "belief": {},
                },
            }

        if my_pos == "landlord" and not state.action_seq:
            scored = registry.score_actions_resnet(state)
            proxy_ev = max(s for _, s in scored) if scored else 0.0
        elif len(state.hand) == 17:
            # For farmer, SL score > 0.15 suggests strong hand.
            proxy_ev = float(registry.score_bid_sl(state.hand)) * 3.0
        else:
            proxy_ev = 0.0

        if proxy_ev >= 0.8:
            chosen_name, chosen_mult = "super_double", 4
        elif proxy_ev >= 0.25:
            chosen_name, chosen_mult = "double", 2
        else:
            chosen_name, chosen_mult = "no_double", 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cands_out = [
            {
                "action": name,
                "multiplier": mult,
                "expected_adp": round(proxy_ev * mult, 4),
                "win_rate": None,
                "rollouts": 0,
            }
            for name, mult in _DOUBLE_OPTIONS
        ]
        cands_out.sort(key=lambda x: (x["action"] == chosen_name, x["expected_adp"]), reverse=True)
        return {
            "best_action": chosen_name,
            "multiplier": chosen_mult,
            "strategy_used": "fast_heuristic",
            "win_rate": estimate_win_rate_from_resnet(proxy_ev),
            "win_rate_source": "resnet_est",
            "candidates": cands_out,
            "stats": {
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "base_ev": round(proxy_ev, 4),
                "base_se": None,
                "win_rate": estimate_win_rate_from_resnet(proxy_ev),
                "belief": {},
            },
        }

    state_payload = {
        "position": my_pos,
        "rollout_start_pos": rollout_start_pos,
        "three_landlord_cards": list(state.three_landlord_cards),
        "played_cards": {p: list(state.played_cards.get(p, [])) for p in POSITIONS},
        "action_seq": [(p, list(a)) for p, a in state.action_seq],
        "last_move": list(state.last_move),
        "last_move_pos": state.last_move_pos,
        "bomb_count": state.bomb_count,
        "landlord_moves_count": state.landlord_moves_count,
        "peasant_moves_count": state.peasant_moves_count,
    }

    rem_sec = deadline - time.perf_counter()
    pool = _get_or_create_pool(
        workers, registry, allow_cold_start=(rem_sec >= _COLD_POOL_MIN_BUDGET_SEC)
    )

    world_batch_size = max(workers * 12, 48)
    world_queue, belief_info = sample_determinizations(state, world_batch_size, rng=rng)
    world_idx = 0

    def _next_worlds(k: int) -> list[dict[str, list[int]]]:
        nonlocal world_queue, world_idx
        if world_idx + k > len(world_queue):
            world_queue, _ = sample_determinizations(state, max(world_batch_size, k * 2), rng=rng)
            world_idx = 0
        chunk = world_queue[world_idx : world_idx + k]
        world_idx += k
        return chunk

    all_outcomes: list[tuple[str, int, int, int]] = []

    for batch_outcomes in _run_until_deadline(
        fn=_eval_double_world_batch,
        make_args=lambda chunk: (state_payload, chunk),
        next_worlds=_next_worlds,
        pool=pool,
        workers=workers,
        deadline=deadline,
        registry=registry,
    ):
        all_outcomes.extend(batch_outcomes)

    n_worlds = len(all_outcomes)
    if n_worlds == 0:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "best_action": "no_double",
            "multiplier": 1,
            "strategy_used": "mc_double_rollout",
            "candidates": [
                {"action": name, "multiplier": mult, "expected_adp": 0.0, "win_rate": 0.0, "rollouts": 0}
                for name, mult in _DOUBLE_OPTIONS
            ],
            "stats": {
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "base_ev": 0.0,
                "base_se": 0.0,
                "win_rate": 0.0,
                "belief": belief_info,
            },
        }

    # Score every outcome under 1x, 2x, and 4x multipliers for my_pos.
    ev_by_opt: dict[str, float] = {}
    base_payoffs: list[float] = []
    wins = 0

    for name, mult in _DOUBLE_OPTIONS:
        mult_map = dict(state.multipliers)
        mult_map[my_pos] = mult
        total = 0.0
        for outcome in all_outcomes:
            sc = _score_outcome_for_pos(
                outcome, my_pos, state.base_score, mult_map, state.max_multiplier
            )
            total += sc
            if mult == 1:
                base_payoffs.append(sc)
                if sc > 0.0:
                    wins += 1
        ev_by_opt[name] = total / n_worlds

    base_mean = sum(base_payoffs) / n_worlds
    if n_worlds > 1:
        base_var = sum((x - base_mean) ** 2 for x in base_payoffs) / (n_worlds - 1)
        base_se = math.sqrt(base_var / n_worlds)
    else:
        base_se = abs(base_mean)
    win_rate = wins / n_worlds

    # Risk-adjusted LCB thresholds to avoid high-variance marginal doubles.
    # When Double20Net is available (trained on 464k ResNet self-play games), apply Bayesian
    # shrinkage on top of finite-sample ADP MC rollouts to remove rollout bias & variance.
    def _effective_mult(my_mult: int) -> float:
        def _cap(v: int) -> int:
            return min(v, state.max_multiplier) if state.max_multiplier is not None else v

        if my_pos == "landlord":
            md = int(state.multipliers.get("landlord_down", 1))
            mu = int(state.multipliers.get("landlord_up", 1))
            return float(_cap(my_mult * md) + _cap(my_mult * mu))
        ml = int(state.multipliers.get("landlord", 1))
        return float(_cap(my_mult * ml))

    eff_base_mult = _effective_mult(1)
    scale = max(1.0, float(state.base_score) * eff_base_mult)
    eff_base_mean = base_mean
    eff_base_se = base_se
    eff_win_rate = win_rate

    if d20_pred is not None:
        prior_n = 128.0
        prior_unit_ev = float(d20_pred["unit_adp"]) * float(state.base_score)
        prior_base_ev = prior_unit_ev * eff_base_mult
        prior_wr = float(d20_pred["win_rate"])
        w_mc = float(n_worlds)
        eff_base_mean = (w_mc * base_mean + prior_n * prior_base_ev) / (w_mc + prior_n)
        eff_win_rate = (w_mc * win_rate + prior_n * prior_wr) / (w_mc + prior_n)
        eff_base_se = base_se * (w_mc / (w_mc + prior_n))
        for name, mult in _DOUBLE_OPTIONS:
            prior_opt = prior_unit_ev * _effective_mult(mult)
            ev_by_opt[name] = (w_mc * ev_by_opt[name] + prior_n * prior_opt) / (w_mc + prior_n)
        w4_thr, se4_k, ev4_thr = 0.56, 0.50, 0.20
        w2_thr, se2_k, ev2_thr = 0.53, 0.25, 0.15
    else:
        w4_thr, se4_k, ev4_thr = 0.65, 1.0, 0.35
        w2_thr, se2_k, ev2_thr = 0.55, 0.5, 0.10

    if (
        eff_base_mean > 0.0
        and eff_win_rate >= w4_thr
        and (eff_base_mean - se4_k * eff_base_se) > ev4_thr * scale
        and ev_by_opt["super_double"] > ev_by_opt["double"] + 1e-6
    ):
        chosen_name, chosen_mult = "super_double", 4
    elif (
        eff_base_mean > 0.0
        and eff_win_rate >= w2_thr
        and (eff_base_mean - se2_k * eff_base_se) > ev2_thr * scale
        and ev_by_opt["double"] > ev_by_opt["no_double"] + 1e-6
    ):
        chosen_name, chosen_mult = "double", 2
    else:
        chosen_name, chosen_mult = "no_double", 1

    cands_out = [
        {
            "action": name,
            "multiplier": mult,
            "expected_adp": round(ev_by_opt[name], 4),
            "win_rate": round(eff_win_rate, 4),
            "rollouts": n_worlds,
        }
        for name, mult in _DOUBLE_OPTIONS
    ]
    cands_out.sort(key=lambda x: (x["action"] == chosen_name, x["expected_adp"]), reverse=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "best_action": chosen_name,
        "multiplier": chosen_mult,
        "strategy_used": "mc_double_rollout",
        "win_rate": round(eff_win_rate, 4),
        "win_rate_source": "mc_double_rollout",
        "candidates": cands_out,
        "stats": {
            "elapsed_ms": round(elapsed_ms, 2),
            "simulations_run": n_worlds,
            "worlds_evaluated": n_worlds,
            "base_ev": round(eff_base_mean, 4),
            "base_se": round(eff_base_se, 4),
            "win_rate": round(eff_win_rate, 4),
            "belief": belief_info,
        },
    }
