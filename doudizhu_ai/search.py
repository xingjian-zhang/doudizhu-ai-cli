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
from doudizhu_ai.rollout import simulate_batch
from doudizhu_ai.state import NEXT_POS, GameState, classic_terminal_score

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


def _worker_init(registry_kwargs: dict[str, Any], preload_policy: str) -> None:
    """Initializer executed once inside each spawned worker process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _WORKER_REGISTRY
    from doudizhu_ai.models import ModelRegistry as _MR

    reg = _MR(**registry_kwargs) if registry_kwargs else _MR()
    reg.load_adp()
    reg.load_resnet()
    if reg.has_bid_double():
        reg.load_bid17()
        reg.load_double20()
    if reg.has_student():
        reg.load_student()
    _ = preload_policy
    _WORKER_REGISTRY = reg


def _extract_registry_kwargs(registry: ModelRegistry) -> dict[str, Any]:
    """Extract checkpoint path overrides from a ModelRegistry for worker processes."""
    kwargs: dict[str, Any] = {}
    for attr in ("resnet_dir", "adp_dir", "bid_sl_path", "student_dir"):
        val = getattr(registry, attr, None)
        if val is not None:
            kwargs[attr] = str(val)
    if hasattr(registry, "bid_double_dir"):
        bd = getattr(registry, "bid_double_dir")
        kwargs["bid_double_dir"] = "off" if bd is None else str(bd)
    if hasattr(registry, "resnet_sft_dir"):
        sft = getattr(registry, "resnet_sft_dir")
        kwargs["resnet_sft_dir"] = "off" if sft is None else str(sft)
    return kwargs


def _is_real_registry(registry: Any) -> bool:
    """Return True if registry is a real ModelRegistry (not a unit-test mock)."""
    return isinstance(registry, ModelRegistry) and type(registry) is ModelRegistry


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
    preload_policy: str,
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
            initargs=(reg_kwargs, preload_policy),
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

    if rollout_policy in ("student_top4_resnet", "student_top3_resnet"):
        margin = 0.30 if rollout_policy == "student_top4_resnet" else 0.18
        tk = 4 if rollout_policy == "student_top4_resnet" else 3
        scored_s = registry.score_actions_student(sim_state, actions)
        order = sorted(range(len(scored_s)), key=lambda i: (-scored_s[i][1], i))
        if len(order) == 1 or (scored_s[order[0]][1] - scored_s[order[1]][1]) >= margin:
            return scored_s[order[0]][0]
        top_acts = [scored_s[i][0] for i in order[:tk]]
        scored_r = registry.score_actions_resnet(sim_state, top_acts)
        return max(scored_r, key=lambda x: x[1])[0]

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

    for ply in range(max_plies):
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
                if rollout_policy == "hybrid":
                    step_policy = "resnet" if ply <= 2 else "adp"
                elif rollout_policy == "student_top4_hybrid":
                    step_policy = "student_top4_resnet" if ply <= 2 else "student"
                elif rollout_policy == "student_top4_all":
                    step_policy = "student_top4_resnet"
                elif rollout_policy == "student_top3_hybrid":
                    step_policy = "student_top3_resnet" if ply <= 2 else "student"
                elif rollout_policy == "student_top3_ply4":
                    step_policy = "student_top3_resnet" if ply <= 4 else "student"
                elif rollout_policy == "student_top3_ply6":
                    step_policy = "student_top3_resnet" if ply <= 6 else "student"
                elif rollout_policy == "student_top3_all":
                    step_policy = "student_top3_resnet"
                elif rollout_policy == "hybrid_student":
                    step_policy = "resnet" if ply <= 2 else "student"
                elif rollout_policy == "hybrid_student_1":
                    step_policy = "resnet" if ply <= 1 else "student"
                else:
                    step_policy = rollout_policy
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
            **shared,
        )
        for i, world in enumerate(worlds)
    ]


# Aim for tasks of about this length: long enough to batch well, short enough to stop on time.
_TARGET_TASK_SEC = 0.15
_MAX_WORLDS_PER_TASK = 64
# Pool tasks finish at slightly different times, so aim to be done this much early.
_POOL_DEADLINE_MARGIN_SEC = 0.05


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
        size = int(rate * min(_TARGET_TASK_SEC, 0.9 * remaining))
        if size < 1 and remaining > 0.12:
            size = 1  # the first task includes one-off loading, so its speed is an underestimate
        return min(size, _MAX_WORLDS_PER_TASK)

    if pool is None:
        if _is_real_registry(registry):
            registry.load_adp()
            registry.load_resnet()
            if registry.has_student():
                registry.load_student()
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

    Runs complete playouts to terminal using `DouZero_ResNet` (true 1-step Policy
    Improvement on DouZero_ResNet with zero horizon/dumping bias and zero weak-policy
    drift) under exact Classic Mode scoring (bombs + Spring/Anti-Spring + doubling).
    Explicit `rollout_policy="adp_fast"` uses fast DouZero-ADP rollouts.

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
    elif rollout_policy in (
        "student", "hybrid_student", "hybrid_student_top8", "hybrid_student_1",
        "student_top4_hybrid", "student_top4_all",
        "student_top3_hybrid", "student_top3_ply4", "student_top3_ply6", "student_top3_all",
    ):
        eff_policy = rollout_policy if reg.has_student() else (
            "adp" if rollout_policy == "student" else "hybrid"
        )
    else:
        # Default "adp" rollout:
        #   - Plies 0..2: exact Shared-State FastResnet (Student Top-8 pre-filter ONLY on >8-move leads)
        #   - Plies 3+: Dual-Teacher Classic-ADP Student (+ batched C++ endgame leaf <=16 on Landlord).
        if reg.has_student():
            eff_policy = os.environ.get("DOUDIZHU_ROLLOUT_MODE", "hybrid_student_top8")
        else:
            eff_policy = "hybrid"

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

    - Always keeps Top-1 (ResNet prior #1) and any winning-in-1 move.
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

    # 1. Always preserve any winning-in-1 move regardless of prior score.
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

    if extras:
        max_total = max(top_k + 1, 2)
        combined = selected + extras
        if len(combined) > max_total:
            special_keys = {tuple(a) for a, _ in extras}
            kept: list[tuple[list[int], float]] = []
            for item in selected:
                if len(kept) < max_total - len(extras):
                    kept.append(item)
            for item in extras:
                if tuple(item[0]) in special_keys and len(kept) < max_total:
                    kept.append(item)
            combined = kept
        selected = combined

    return selected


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


def _compute_endgame_unit_scales(state: GameState) -> tuple[float, float, float]:
    """Compute Classic-Mode doubling scale factors relative to unit base_score=1, no bombs/spring."""
    ref_base = classic_terminal_score(
        winner="landlord",
        bomb_count=0,
        landlord_moves=2,
        peasant_moves=1,
        base_score=1,
        multipliers={"landlord": 1, "landlord_down": 1, "landlord_up": 1},
        max_multiplier=None,
    )
    cur = classic_terminal_score(
        winner="landlord",
        bomb_count=0,
        landlord_moves=2,
        peasant_moves=1,
        base_score=1,
        multipliers=state.multipliers,
        max_multiplier=None,
    )
    # C++ endgame solver returns ± base_score * 2**bombs * spring (base unit = 1 per farmer,
    # or 2 for landlord depending on cpp implementation; normalize against ref_base["landlord"] = 2 or 1).
    # Note: In #17 spec, C++ solver returns `(+/-) base_score * (2**bomb_count) * spring_mult`
    # (which is 1.0 for base_score=1, bomb_count=0, no spring).
    # Multiplying by `cur["landlord"]` (= 2 * mL * (mD+mU)/2 = mL*(mD+mU)) gives exact Classic Landlord score,
    # and multiplying by `-cur["landlord_down"]` (= mL*mD) gives exact Classic Farmer score!
    _ = ref_base
    return (
        abs(float(cur["landlord"])),
        abs(float(cur["landlord_down"])),
        abs(float(cur["landlord_up"])),
    )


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
) -> dict[str, Any]:
    """Test-time search for the best card-playing action in `state`.

    Modes:
    - `"fast"` (or `budget_sec <= 0.05`): pure `DouZero_ResNet` forward pass (~5ms).
    - `"auto"`: ResNet Top-K pruning -> C++ Exact Endgame Solver if eligible -> Multi-core PIMC Rollouts.
    - `"search"` / `"pimc"`: ResNet Top-K pruning -> Multi-core PIMC Rollouts (skipping endgame solver).
    - `"endgame"`: prioritize C++ Exact Endgame Solver.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    workers = max(1, int(workers))
    budget_sec = max(0.0, float(budget_sec))
    deadline = t0 + budget_sec

    actions = legal_actions(state.hand, state.last_move)
    if not actions:
        raise ValueError(
            f"No legal actions available for position={state.position}, "
            f"hand={state.hand}, last_move={state.last_move}"
        )

    # Fast path 1: forced single legal action.
    if len(actions) == 1:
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
                    "search_adp": round(forced_base, 4),
                    "search_wp": forced_wp if forced_src == "forced_win" else None,
                    "est_wp": forced_wp,
                    "rollouts": 0,
                    "exact_solved": 0,
                }
            ],
            "stats": {
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "nodes_searched": 0,
                "belief": {},
            },
        }

    # Step 1: DouZero_ResNet prior evaluation & Top-K candidate pruning.
    raw_scored = registry.score_actions_resnet(state, actions)
    scored = sorted(
        [(sorted(a), float(s)) for a, s in raw_scored],
        key=lambda x: x[1],
        reverse=True,
    )

    # Fast path 2: fast mode or near-zero budget.
    if mode == "fast" or budget_sec <= 0.05:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_cards = scored[0][0]
        cands_out = []
        for a, s in scored[: max(top_k, 1)]:
            ao = _format_action_obj(a)
            est_wp = 1.0 if len(a) == len(state.hand) else estimate_win_rate_from_resnet(s)
            cands_out.append(
                {
                    "cards": ao["cards"],
                    "compact": ao["compact"],
                    "combo_type": ao["combo_type"],
                    "base_score": round(s, 4),
                    "search_adp": round(s, 4),
                    "search_wp": None,
                    "est_wp": est_wp,
                    "rollouts": 0,
                    "exact_solved": 0,
                }
            )
        best_est_wp = cands_out[0]["est_wp"]
        return {
            "best_action": _format_action_obj(best_cards),
            "strategy_used": "base_resnet",
            "win_rate": best_est_wp,
            "win_rate_source": "forced_win" if len(best_cards) == len(state.hand) else "resnet_est",
            "candidates": cands_out,
            "stats": {
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "nodes_searched": 0,
                "belief": {},
            },
        }

    unit_scales = _compute_endgame_unit_scales(state)
    pos_unit = (
        unit_scales[0]
        if state.position == "landlord"
        else (unit_scales[1] if state.position == "landlord_down" else unit_scales[2])
    )
    # Calibrated conversion from DouZero_ResNet Q (+/-0.125 = 0-bomb win/loss) to Classic ADP.
    resnet_to_adp = 8.0 * float(state.base_score) * pos_unit

    nodes_searched = 0
    belief_info: dict[str, Any] = {}

    # Step 2: C++17 Exact Endgame Alpha-Beta Solver (multi-threaded via ctypes GIL release).
    endgame_fns = _load_endgame_fns() if mode in ("auto", "endgame") else None
    try_endgame = endgame_fns is not None and endgame_fns[0](state.cards_left)
    if try_endgame and time.perf_counter() < deadline - 0.02:
        _, solve_perfect_endgame = endgame_fns
        eg_selected = _select_top_k_candidates(
            scored,
            len(state.hand),
            max(1, int(top_k)),
            gap_cutoff=0.10,
            special_margin=0.06,
            min_keep=2,
        )
        eg_cand_actions = [a for a, _ in eg_selected]
        eg_cand_base = [s for _, s in eg_selected]
        eg_key_to_idx = {tuple(a): i for i, a in enumerate(eg_cand_actions)}
        eg_num_cands = len(eg_cand_actions)

        # Sample stratified endgame world batch (zero-bias 2-level RJ/BJ stratification
        # on the single endgame batch: 24w consensus early-stop, 48w normal cap, up to 96w on razor-close splits).
        max_endgame_worlds = 96 if budget_sec >= 0.8 else 48
        prev_strat = os.environ.get("DOUDIZHU_BELIEF_STRATIFIED")
        os.environ["DOUDIZHU_BELIEF_STRATIFIED"] = "1"
        try:
            eg_worlds, belief_info = sample_determinizations(state, max_endgame_worlds, rng=rng)
        finally:
            if prev_strat is None:
                os.environ.pop("DOUDIZHU_BELIEF_STRATIFIED", None)
            else:
                os.environ["DOUDIZHU_BELIEF_STRATIFIED"] = prev_strat

        eg_sum_score = [0.0] * eg_num_cands
        eg_sum_win = [0.0] * eg_num_cands
        eg_count = [0] * eg_num_cands
        eg_world_scores: list[list[float]] = []
        eg_solved_worlds = 0
        eg_attempted_worlds = 0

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
                candidate_actions=eg_cand_actions,
                max_nodes=2_000_000,
                time_limit_ms=limit_ms,
            )

        wave_size = max(workers * 2, 4)
        world_cursor = 0

        with ThreadPoolExecutor(max_workers=workers) as tpool:
            while world_cursor < len(eg_worlds):
                rem_ms = (deadline - time.perf_counter()) * 1000.0
                if rem_ms <= 25.0:
                    break
                # Keep probe fast on wave 1 so if the tree is too deep we preserve budget for PIMC.
                if world_cursor == 0:
                    per_world_ms = int(min(max(rem_ms * 0.18, 60.0), 260.0))
                else:
                    per_world_ms = int(min(max(rem_ms * 0.30, 60.0), 380.0))

                wave = eg_worlds[world_cursor : world_cursor + wave_size]
                world_cursor += len(wave)

                futs = [tpool.submit(_solve_one_world, w, per_world_ms) for w in wave]
                wave_solved = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    eg_attempted_worlds += 1
                    nodes_searched += int(res.nodes_searched)
                    if res.solved and res.action_scores:
                        # Map exact scores for all candidates in this world (unbiased aggregation).
                        mapped: dict[int, float] = {}
                        for asc in res.action_scores:
                            if not asc.solved:
                                continue
                            idx = eg_key_to_idx.get(tuple(sorted(asc.action)))
                            if idx is not None:
                                mapped[idx] = _endgame_landlord_score_to_player_score(
                                    float(asc.landlord_score), state
                                )
                        if len(mapped) == eg_num_cands:
                            eg_solved_worlds += 1
                            wave_solved += 1
                            row = [0.0] * eg_num_cands
                            for idx, p_score in mapped.items():
                                eg_sum_score[idx] += p_score
                                eg_sum_win[idx] += 1.0 if p_score > 0.0 else 0.0
                                eg_count[idx] += 1
                                row[idx] = p_score
                            eg_world_scores.append(row)

                # Bail out early if wave 1 has too many timeouts (prevents survivorship bias).
                if world_cursor <= wave_size and mode != "endgame":
                    if wave_solved < max(1, int(math.ceil(0.75 * len(wave)))):
                        break
                # Consensus early-stop at 24w (no challenger) or 48w (unless razor-close uncertain override).
                if eg_solved_worlds >= 24 and mode != "endgame":
                    any_close = False
                    any_razor = False
                    eg_p_tmp = (
                        (0.125 * eg_solved_worlds)
                        if state.position != "landlord"
                        else (0.0625 * eg_solved_worlds)
                    )
                    eg_pr_tmp = [s * resnet_to_adp for s in eg_cand_base]
                    for ci in range(1, eg_num_cands):
                        ds_c = [r[ci] - r[0] for r in eg_world_scores]
                        md_c = sum(ds_c) / eg_solved_worlds
                        vd_c = sum((x - md_c) ** 2 for x in ds_c) / max(1, eg_solved_worlds - 1)
                        sd_c = math.sqrt(vd_c / eg_solved_worlds)
                        if md_c + 1.5 * sd_c > 0.0:
                            any_close = True
                        pr_d = eg_pr_tmp[ci] - eg_pr_tmp[0]
                        pm_d = (eg_solved_worlds * md_c + eg_p_tmp * pr_d) / (
                            eg_solved_worlds + eg_p_tmp
                        )
                        ps_d = sd_c * (eg_solved_worlds / (eg_solved_worlds + eg_p_tmp))
                        if pm_d > -0.25 * ps_d and pm_d < 2.2 * ps_d:
                            any_razor = True
                    if not any_close:
                        break
                    if eg_solved_worlds >= 48 and (not any_razor or rem_ms < 220.0):
                        break

        min_required = 1 if mode == "endgame" else min(6, max(4, eg_attempted_worlds // 2))
        min_solve_rate = 0.25 if mode == "endgame" else 0.80
        if eg_solved_worlds >= min_required and eg_solved_worlds >= min_solve_rate * max(
            1, eg_attempted_worlds
        ):
            # Guard against PIMC strategy fusion (clairvoyant farmer telepathy on noisy
            # bomb swings) with light Bayesian shrinkage toward calibrated ResNet prior.
            eg_prior_adps = [s * resnet_to_adp for s in eg_cand_base]
            eg_w = len(eg_world_scores)
            eg_prior_n = (0.125 * eg_w) if state.position != "landlord" else (0.0625 * eg_w)
            eg_z = 0.75 if state.position != "landlord" else 0.35

            ranked_items = []
            for i in range(eg_num_cands):
                cnt = eg_count[i]
                adp = eg_sum_score[i] / cnt if cnt > 0 else eg_cand_base[i]
                wp = eg_sum_win[i] / cnt if cnt > 0 else None
                if eg_w <= 1 or mode == "endgame":
                    rank_key = adp + 1e-4 * eg_cand_base[i]
                elif i == 0:
                    rank_key = 0.0
                else:
                    diffs = [r[i] - r[0] for r in eg_world_scores]
                    mean_d = sum(diffs) / eg_w
                    var_d = sum((d - mean_d) ** 2 for d in diffs) / (eg_w - 1)
                    se_d = math.sqrt(var_d / eg_w)
                    prior_d = eg_prior_adps[i] - eg_prior_adps[0]
                    post_mean_d = (eg_w * mean_d + eg_prior_n * prior_d) / (eg_w + eg_prior_n)
                    post_se_d = se_d * (eg_w / (eg_w + eg_prior_n))
                    rank_key = post_mean_d - eg_z * post_se_d
                ao = _format_action_obj(eg_cand_actions[i])
                ranked_items.append(
                    (
                        rank_key,
                        {
                            "cards": ao["cards"],
                            "compact": ao["compact"],
                            "combo_type": ao["combo_type"],
                            "base_score": round(eg_cand_base[i], 4),
                            "search_adp": round(adp, 4),
                            "search_wp": round(wp, 4) if wp is not None else None,
                            "rollouts": 0,
                            "exact_solved": cnt,
                        },
                    )
                )

            ranked_items.sort(key=lambda x: x[0], reverse=True)

            # Hybrid Exact+PIMC Endgame Verification (uses ~200ms of unused endgame budget on
            # the ~4% of close/override endgame turns):
            #   - Farmers (2v1): veto double-dummy telepathy overrides that lose by >1.0 sigma
            #     under imperfect-information PIMC rollouts.
            #   - Landlord (1v2): confirm marginal exact minimax challengers (+0.05 ADP) blocked
            #     by eg_z when imperfect-information PIMC independently agrees (>+0.5 sigma).
            if mode != "endgame" and _is_real_registry(registry) and len(ranked_items) >= 2:
                def _verify_endgame_pair_pimc(alt_cards: list[int], ver_sec: float) -> tuple[float, float, int]:
                    ver_end = min(deadline - 0.02, time.perf_counter() + ver_sec)
                    if ver_end <= time.perf_counter() + 0.02:
                        return 0.0, 1.0, 0
                    registry.load_adp()
                    registry.load_resnet()
                    if registry.has_student():
                        registry.load_student()
                    ver_payload = {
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
                        "resnet_to_adp": resnet_to_adp,
                        "endgame_leaf_max_cards": 0,
                        "endgame_leaf_min_hand": 0,
                    }
                    pair_acts = [eg_cand_actions[0], alt_cards]
                    ver_ds: list[float] = []
                    ver_wq, _ = sample_determinizations(state, 48, rng=rng)
                    ver_wi = 0
                    while time.perf_counter() < ver_end and len(ver_ds) < 160:
                        if ver_wi + 16 > len(ver_wq):
                            ver_wq, _ = sample_determinizations(state, 48, rng=rng)
                            ver_wi = 0
                        ver_ev = _eval_play_world_batch(
                            ver_payload, ver_wq[ver_wi : ver_wi + 16], pair_acts, rollout_policy, registry=registry
                        )
                        ver_wi += 16
                        for we in ver_ev:
                            ver_ds.append(we[1][0] - we[0][0])
                    if len(ver_ds) < 16:
                        return 0.0, 1.0, len(ver_ds)
                    vm = sum(ver_ds) / len(ver_ds)
                    vv = sum((x - vm) ** 2 for x in ver_ds) / max(1, len(ver_ds) - 1)
                    return vm, math.sqrt(vv / len(ver_ds)), len(ver_ds)

                if state.position != "landlord" and ranked_items[0][1]["cards"] != eg_cand_actions[0]:
                    pm, pse, pn = _verify_endgame_pair_pimc(ranked_items[0][1]["cards"], 0.22)
                    if pn >= 16 and pm < -1.0 * pse:
                        for ri, (_, it) in enumerate(ranked_items):
                            if it["cards"] == eg_cand_actions[0]:
                                ranked_items.insert(0, ranked_items.pop(ri))
                                break
                elif state.position == "landlord" and ranked_items[0][1]["cards"] == eg_cand_actions[0]:
                    best_alt = max(
                        (it for _, it in ranked_items if it["cards"] != eg_cand_actions[0]),
                        key=lambda it: it["search_adp"],
                    )
                    if best_alt["search_adp"] > ranked_items[0][1]["search_adp"] + 0.05:
                        pm, pse, pn = _verify_endgame_pair_pimc(best_alt["cards"], 0.20)
                        if pn >= 16 and pm > 0.5 * pse:
                            for ri, (_, it) in enumerate(ranked_items):
                                if it["cards"] == best_alt["cards"]:
                                    ranked_items.insert(0, ranked_items.pop(ri))
                                    break

            cands_out = [item for _, item in ranked_items]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "best_action": _format_action_obj(cands_out[0]["cards"]),
                "strategy_used": "endgame_exact",
                "win_rate": cands_out[0]["search_wp"],
                "win_rate_source": "endgame_exact",
                "candidates": cands_out,
                "stats": {
                    "elapsed_ms": round(elapsed_ms, 2),
                    "simulations_run": 0,
                    "worlds_evaluated": eg_solved_worlds,
                    "nodes_searched": nodes_searched,
                    "belief": belief_info,
                },
            }

    # Step 3: Seat-Asymmetric Belief-Sampled PIMC Rollouts with Common Random Numbers (CRN).
    # Landlord (1v2, zero teammate telepathy) focuses CRN budget on top-4 moves and resolves
    # late rollout tails (<=16 cards, min_hand <=5) via the exact C++ endgame solver.
    # Farmers (2v1) keep pure neural rollouts (no double-dummy leaf telepathy) with a tighter guard.
    is_farmer = state.position != "landlord"
    pimc_top_k = max(1, int(top_k)) if is_farmer else min(max(1, int(top_k)), 4)
    pimc_gap_cutoff = 0.075 if is_farmer else 0.055
    selected = _select_top_k_candidates(
        scored,
        len(state.hand),
        pimc_top_k,
        gap_cutoff=pimc_gap_cutoff,
        special_margin=0.035,
        min_keep=1 if mode != "search" else 2,
    )
    cand_actions = [a for a, _ in selected]
    cand_base_scores = [s for _, s in selected]
    num_cands = len(cand_actions)

    # Confident-prior fast path: when DouZero_ResNet has a clear gap over every
    # alternative and we are not in endgame, skip noisy midgame rollouts and return immediately.
    if num_cands == 1:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cands_out = []
        for a, s in scored[: max(top_k, 1)]:
            ao = _format_action_obj(a)
            est_wp = 1.0 if len(a) == len(state.hand) else estimate_win_rate_from_resnet(s)
            cands_out.append(
                {
                    "cards": ao["cards"],
                    "compact": ao["compact"],
                    "combo_type": ao["combo_type"],
                    "base_score": round(s, 4),
                    "search_adp": round(s * resnet_to_adp, 4),
                    "search_wp": None,
                    "est_wp": est_wp,
                    "rollouts": 0,
                    "exact_solved": 0,
                }
            )
        return {
            "best_action": _format_action_obj(cand_actions[0]),
            "strategy_used": "base_resnet",
            "win_rate": cands_out[0]["est_wp"],
            "win_rate_source": "forced_win" if len(cand_actions[0]) == len(state.hand) else "resnet_est",
            "candidates": cands_out,
            "stats": {
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "nodes_searched": nodes_searched,
                "belief": belief_info,
            },
        }

    state_payload = {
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
        "resnet_to_adp": resnet_to_adp,
        "endgame_leaf_max_cards": 0 if is_farmer else 16,
        "endgame_leaf_min_hand": 0 if is_farmer else 5,
    }

    sum_score = [0.0] * num_cands
    sum_win = [0.0] * num_cands
    rollout_counts = [0] * num_cands
    diffs_vs_0: list[list[float]] = [[] for _ in range(num_cands)]
    wp_diffs_vs_0: list[list[float]] = [[] for _ in range(num_cands)]
    wp0_history: list[float] = []
    worlds_evaluated = 0
    simulations_run = 0

    rem_sec = deadline - time.perf_counter()
    allow_cold_pool = rem_sec >= _COLD_POOL_MIN_BUDGET_SEC
    pool = _get_or_create_pool(workers, registry, rollout_policy, allow_cold_start=allow_cold_pool)

    # Pre-sample a chunk of worlds from belief.py and refill if budget allows more.
    world_batch_size = max(workers * 8, 32)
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

    active: list[int] = list(range(num_cands))

    def _maybe_prune_hopeless() -> None:
        """3-stage progressive CRN elimination focusing remaining worlds on Top-2 finalists."""
        nonlocal active
        if len(active) <= 2 or worlds_evaluated < 16:
            return
        # Stage 1 (n>=16): drop moves >3.0 sigma below #0 whose ResNet prior is also clearly worse.
        # Stage 2 (n>=24): standard 2.5 sigma below #0.
        # Stage 3 (n>=48): drop moves >1.8 sigma below best active challenger (focus on Top-2).
        best_mean = 0.0
        if worlds_evaluated >= 48:
            for ci in active[1:]:
                ds_c = diffs_vs_0[ci]
                if len(ds_c) >= 48:
                    mc = sum(ds_c) / len(ds_c)
                    if mc > best_mean:
                        best_mean = mc
        new_active = [0]
        for ci in active[1:]:
            ds = diffs_vs_0[ci]
            n_d = len(ds)
            if n_d < 16:
                new_active.append(ci)
                continue
            m = sum(ds) / n_d
            v = sum((x - m) ** 2 for x in ds) / max(1, n_d - 1)
            se = math.sqrt(v / n_d)
            prior_d = (cand_base_scores[ci] - cand_base_scores[0]) * resnet_to_adp
            if n_d < 24:
                if not (m + 3.0 * se < 0.0 and prior_d < -0.15):
                    new_active.append(ci)
            elif n_d < 48:
                if m + 2.5 * se >= 0.0:
                    new_active.append(ci)
            else:
                if m + 2.5 * se >= 0.0 and (m + 1.8 * se >= best_mean):
                    new_active.append(ci)
        if len(new_active) == 1:
            best_ci = max(active[1:], key=lambda ci: sum(diffs_vs_0[ci]) / max(1, len(diffs_vs_0[ci])))
            new_active.append(best_ci)
        active = new_active

    def _record_pimc_batch(
        batch_evals: list[list[tuple[float, float]]], cur_active: list[int]
    ) -> None:
        nonlocal worlds_evaluated, simulations_run
        k_act = len(cur_active)
        for w_evals in batch_evals:
            worlds_evaluated += 1
            simulations_run += k_act
            sc0, wp0 = w_evals[0]
            sum_score[0] += sc0
            sum_win[0] += wp0
            rollout_counts[0] += 1
            wp0_history.append(wp0)
            for j in range(1, k_act):
                ci = cur_active[j]
                sc_j, wp_j = w_evals[j]
                sum_score[ci] += sc_j
                sum_win[ci] += wp_j
                rollout_counts[ci] += 1
                diffs_vs_0[ci].append(sc_j - sc0)
                wp_diffs_vs_0[ci].append(wp_j - wp0)

    if pool is None:
        if _is_real_registry(registry):
            registry.load_adp()
            registry.load_resnet()
            if registry.has_student():
                registry.load_student()
        sim_rate: float | None = None
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                break
            cur_active = list(active)
            if sim_rate is None:
                size = (
                    max(1, min(6, 24 // max(1, len(cur_active))))
                    if (_is_real_registry(registry) and not is_farmer)
                    else 1
                )
            else:
                w_rate = sim_rate / max(1, len(cur_active))
                size = int(w_rate * min(_TARGET_TASK_SEC, 0.90 * rem))
                if size < 1:
                    if rem > 0.12:
                        size = 1
                    else:
                        break
                size = min(size, _MAX_WORLDS_PER_TASK)
            act_moves = [cand_actions[i] for i in cur_active]
            chunk = _next_worlds(size)
            started = time.perf_counter()
            batch_evals = _eval_play_world_batch(
                state_payload, chunk, act_moves, rollout_policy, registry=registry
            )
            dt = max(time.perf_counter() - started, 1e-6)
            sim_rate = (size * len(cur_active)) / dt
            _record_pimc_batch(batch_evals, cur_active)
            _maybe_prune_hopeless()
    else:
        pool_deadline = deadline - _POOL_DEADLINE_MARGIN_SEC
        sim_rate_p: float | None = None
        in_flight: dict[Any, tuple[int, float, list[int]]] = {}

        def _submit_pool() -> None:
            rem = pool_deadline - time.perf_counter()
            if rem <= 0.0:
                return
            cur_active = list(active)
            if sim_rate_p is None:
                size = 2
            else:
                w_rate = sim_rate_p / max(1, len(cur_active))
                size = int(w_rate * min(_TARGET_TASK_SEC, 0.90 * rem))
                if size < 1 and rem > 0.12:
                    size = 1
                size = min(size, _MAX_WORLDS_PER_TASK)
            if size <= 0:
                return
            act_moves = [cand_actions[i] for i in cur_active]
            chunk = _next_worlds(size)
            fut = pool.submit(_eval_play_world_batch, state_payload, chunk, act_moves, rollout_policy)
            in_flight[fut] = (size * len(cur_active), time.perf_counter(), cur_active)

        for _ in range(workers):
            _submit_pool()
        while in_flight:
            fut = next(as_completed(list(in_flight)))
            n_sims, started, cur_active = in_flight.pop(fut)
            batch_evals = fut.result()
            sim_rate_p = n_sims / max(time.perf_counter() - started, 1e-6)
            _record_pimc_batch(batch_evals, cur_active)
            _maybe_prune_hopeless()
            _submit_pool()

    if worlds_evaluated == 0:
        cands_out = []
        for i in range(num_cands):
            ao = _format_action_obj(cand_actions[i])
            est_wp = (
                1.0
                if len(cand_actions[i]) == len(state.hand)
                else estimate_win_rate_from_resnet(cand_base_scores[i])
            )
            cands_out.append(
                {
                    "cards": ao["cards"],
                    "compact": ao["compact"],
                    "combo_type": ao["combo_type"],
                    "base_score": round(cand_base_scores[i], 4),
                    "search_adp": round(cand_base_scores[i] * resnet_to_adp, 4),
                    "search_wp": None,
                    "est_wp": est_wp,
                    "rollouts": 0,
                    "exact_solved": 0,
                }
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "best_action": _format_action_obj(cands_out[0]["cards"]),
            "strategy_used": "base_resnet",
            "win_rate": cands_out[0]["est_wp"],
            "win_rate_source": "resnet_est",
            "candidates": cands_out,
            "stats": {
                "elapsed_ms": round(elapsed_ms, 2),
                "simulations_run": 0,
                "worlds_evaluated": 0,
                "nodes_searched": nodes_searched,
                "belief": belief_info,
            },
        }

    # Seat-Calibrated Paired-CRN Statistical Override Guard:
    # Both seats scale prior_n & z proportionally for higher CRN world throughput (~98 w/s):
    # Landlord (1v2, batched C++ eg_leaf16 + top-4 focus): prior_n=22, z=1.95;
    # Farmers (2v1, SharedFastResnet + high-branching Top-8 + CRN elim): prior_n=20, z=1.95.
    raw_adps = [sum_score[i] / max(1, rollout_counts[i]) for i in range(num_cands)]
    raw_wps = [sum_win[i] / max(1, rollout_counts[i]) for i in range(num_cands)]
    prior_adps = [cand_base_scores[i] * resnet_to_adp for i in range(num_cands)]
    prior_n = 20.0 if is_farmer else 22.0
    z_base = 1.95
    cand0_is_bomb = is_bomb_or_rocket(cand_actions[0])

    ranked_items = []
    for i in range(num_cands):
        n_i = rollout_counts[i]
        adp_i = raw_adps[i]
        wp_i = raw_wps[i]

        if i == 0:
            rank_key = 0.0
        else:
            ds = diffs_vs_0[i]
            wds = wp_diffs_vs_0[i]
            n_d = len(ds)
            mean_d = sum(ds) / max(1, n_d)
            wp0_paired = sum(wp0_history[:n_d]) / max(1, n_d)
            wpi_paired = wp0_paired + sum(wds) / max(1, n_d)
            if n_d < 24 or mean_d <= 0.0 or wpi_paired < wp0_paired - 1e-9:
                # Insufficient CRN sample size or fails strict paired ADP/WP dominance guard.
                rank_key = -1.0 + (prior_adps[i] - prior_adps[0])
            else:
                var_d = sum((d - mean_d) ** 2 for d in ds) / max(1, n_d - 1)
                # Epistemic rollout-bias floor: prevents high-throughput rollouts (120+ w/s)
                # from collapsing SE -> 0 and amplifying small student policy drift.
                epistemic_se = 0.045 * float(state.base_score) * pos_unit
                se_d = math.sqrt(var_d / n_d + epistemic_se * epistemic_se)

                prior_d = prior_adps[i] - prior_adps[0]
                post_mean_d = (n_d * mean_d + prior_n * prior_d) / (n_d + prior_n)
                post_se_d = se_d * (n_d / (n_d + prior_n))
                # Require stronger confidence to override a non-bomb with a high-variance bomb.
                z_lcb = (
                    max(z_base + 0.35, 2.20)
                    if (is_bomb_or_rocket(cand_actions[i]) and not cand0_is_bomb)
                    else z_base
                )
                lcb = post_mean_d - z_lcb * post_se_d
                rank_key = lcb if lcb > 0.0 else (-1e-3 + lcb)

        ao = _format_action_obj(cand_actions[i])
        ranked_items.append(
            (
                rank_key,
                {
                    "cards": ao["cards"],
                    "compact": ao["compact"],
                    "combo_type": ao["combo_type"],
                    "base_score": round(cand_base_scores[i], 4),
                    "search_adp": round(adp_i, 4),
                    "search_wp": round(wp_i, 4),
                    "rollouts": n_i,
                    "exact_solved": 0,
                },
            )
        )

    ranked_items.sort(key=lambda x: x[0], reverse=True)
    cands_out = [item for _, item in ranked_items]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "best_action": _format_action_obj(cands_out[0]["cards"]),
        "strategy_used": "pimc_rollout",
        "win_rate": cands_out[0]["search_wp"],
        "win_rate_source": "pimc_rollout",
        "candidates": cands_out,
        "stats": {
            "elapsed_ms": round(elapsed_ms, 2),
            "simulations_run": simulations_run,
            "worlds_evaluated": worlds_evaluated,
            "nodes_searched": nodes_searched,
            "belief": belief_info,
        },
    }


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


def _normalize_seat(position: Any, bid_history: list[dict[str, Any]]) -> int:
    if position in _SEAT_ALIASES:
        return _SEAT_ALIASES[position]
    if isinstance(position, str) and position.strip().lower() in _SEAT_ALIASES:
        return _SEAT_ALIASES[position.strip().lower()]
    return len(bid_history) % 3


def _parse_bid_history(
    bid_history: list[dict[str, Any]], rule_mode: str
) -> list[tuple[int, Any]]:
    """Parse raw `bid_history` dicts into canonical `(seat_idx, action)` tuples."""
    parsed: list[tuple[int, Any]] = []
    for idx, entry in enumerate(bid_history):
        if not isinstance(entry, dict):
            continue
        raw_seat = entry.get("seat", entry.get("pos", entry.get("position", idx % 3)))
        seat = _SEAT_ALIASES.get(
            raw_seat.strip().lower() if isinstance(raw_seat, str) else raw_seat,
            idx % 3,
        )
        raw_act = entry.get("action", entry.get("bid", 0 if rule_mode == "score" else "pass"))
        if rule_mode == "score":
            if isinstance(raw_act, str):
                s = raw_act.strip().lower()
                act: Any = 0 if s in ("pass", "0", "") else int(s)
            else:
                act = int(raw_act)
        else:
            s = str(raw_act).strip().lower()
            if s in ("call", "1", "叫", "叫地主"):
                act = "call"
            elif s in ("rob", "2", "3", "抢", "抢地主"):
                act = "rob"
            else:
                act = "pass"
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
    use_bid_double = (
        rule_mode == "classic"
        and hasattr(reg, "has_bid_double")
        and reg.has_bid_double()
    )
    my_classic_ll = (
        float(reg.score_bid17_classic(worlds[0]["hands17"][my_seat])["ll_unit_adp"])
        if (use_bid_double and worlds)
        else None
    )

    # Resolve the bidding for every world and action first, so each distinct landlord seat
    # is simulated only once per world.
    resolutions: list[list[tuple[int | None, int]]] = []
    game_index: dict[tuple[int, int], int] = {}  # (world, landlord seat) -> game
    games: list[dict[str, list[int]]] = []
    bottoms: list[list[int]] = []
    for w_idx, w in enumerate(worlds):
        hands17: dict[int, list[int]] = w["hands17"]
        sl_by_seat = {my_seat: my_sl}
        classic_by_seat: dict[int, float] | None = None
        if use_bid_double and my_classic_ll is not None:
            classic_by_seat = {my_seat: my_classic_ll}
            for s in other_seats:
                classic_by_seat[s] = float(reg.score_bid17_classic(hands17[s])["ll_unit_adp"])
        else:
            for s in other_seats:
                sl_by_seat[s] = float(reg.score_bid_sl(hands17[s]))
        resolved = [
            _resolve_bidding_outcome(
                my_seat, act, parsed_history, rule_mode, sl_by_seat, classic_by_seat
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

    # For Classic Mode with Bid17Net + Double20Net, evaluate every unique (world, landlord_seat)
    # via the unbiased 3-player zero-sum Double20Net estimator (`R^2 = 0.44` vs exact ResNet
    # Classic playouts, ~30x faster than ADP rollouts), allowing hundreds of worlds per decision.
    use_d20_world_eval = use_bid_double
    if not use_d20_world_eval:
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
    else:
        outcomes = []

    d20_cache: dict[tuple[int, int], tuple[float, float]] = {}
    if use_d20_world_eval and games:
        from doudizhu_ai.bid_double_net import _to_counts, predict_double20_batch
        import numpy as _np

        n_g = len(games)
        hands_arr = _np.empty((3 * n_g, 15), dtype=_np.int16)
        bots_arr = _np.empty((3 * n_g, 15), dtype=_np.int16)
        roles_arr = _np.empty(3 * n_g, dtype=_np.int64)
        for g_idx, g in enumerate(games):
            bc = _to_counts(bottoms[g_idx])
            base = 3 * g_idx
            hands_arr[base] = _to_counts(g["landlord"])
            hands_arr[base + 1] = _to_counts(g["landlord_down"])
            hands_arr[base + 2] = _to_counts(g["landlord_up"])
            bots_arr[base : base + 3] = bc
            roles_arr[base] = 0
            roles_arr[base + 1] = 1
            roles_arr[base + 2] = 2
        evs, wps, _ = predict_double20_batch(reg.load_double20(), hands_arr, bots_arr, roles_arr)
        for (w_idx, l_seat), g_idx in game_index.items():
            base = 3 * g_idx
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
            d20_cache[w_idx, l_seat] = (est_ll_u, est_ll_wp)

    per_world_out: list[list[tuple[float, float, float]]] = []
    for w_idx, resolved in enumerate(resolutions):
        world_metrics: list[tuple[float, float, float]] = []
        for l_seat, b_score in resolved:
            if l_seat is None or b_score <= 0:
                world_metrics.append((0.0, 0.0, 0.0))
                continue
            my_role = _seat_to_role(my_seat, l_seat)
            if use_d20_world_eval:
                est_ll_u, est_ll_wp = d20_cache[w_idx, l_seat]
                if my_role == "landlord":
                    sc = 2.0 * est_ll_u * float(b_score)
                    win_val = est_ll_wp
                else:
                    sc = -est_ll_u * float(b_score)
                    win_val = 1.0 - est_ll_wp
            else:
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
    budget_sec = max(0.0, float(budget_sec))
    deadline = t0 + budget_sec

    rule_norm = rule_mode.strip().lower()
    if rule_norm not in ("classic", "score"):
        raise ValueError(f"Unsupported rule_mode={rule_mode!r}; expected 'classic' or 'score'.")

    my_hand = sorted(hand17)
    my_seat = _normalize_seat(position, bid_history)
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
    double_policy = "student" if registry.has_student() else "adp"
    pool = _get_or_create_pool(
        workers, registry, double_policy, allow_cold_start=(rem_sec >= _COLD_POOL_MIN_BUDGET_SEC)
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
    budget_sec = max(0.0, float(budget_sec))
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
    double_policy = "student" if registry.has_student() else "adp"
    pool = _get_or_create_pool(
        workers, registry, double_policy, allow_cold_start=(rem_sec >= _COLD_POOL_MIN_BUDGET_SEC)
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
    scale = max(1.0, float(state.base_score) * (2.0 if my_pos == "landlord" else 1.0))
    eff_base_mean = base_mean
    eff_base_se = base_se
    eff_win_rate = win_rate

    if d20_pred is not None:
        prior_n = 128.0
        prior_table_ev = float(d20_pred["table_adp"]) * float(state.base_score)
        prior_wr = float(d20_pred["win_rate"])
        w_mc = float(n_worlds)
        eff_base_mean = (w_mc * base_mean + prior_n * prior_table_ev) / (w_mc + prior_n)
        eff_win_rate = (w_mc * win_rate + prior_n * prior_wr) / (w_mc + prior_n)
        eff_base_se = base_se * (w_mc / (w_mc + prior_n))
        for name, mult in _DOUBLE_OPTIONS:
            prior_opt = prior_table_ev * float(mult)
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
