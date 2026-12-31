"""Trajectory recording, opponent hand reveal/reconstruction, and belief summaries.

Persists rich per-game trajectories (`doudizhu_trajectory.v1`) from `interactive`
sessions for offline RL and Belief Transformer fine-tuning.
"""

from __future__ import annotations

import collections
import datetime as _dt
import json
import random
import time as _time
from pathlib import Path
from typing import Any

import numpy as np

from doudizhu_ai.belief import BeliefConfig, _extract_locked_landlord_cards, sample_determinizations
from doudizhu_ai.belief_net import (
    _CODE_TO_RANK,
    _counts_from_cards,
    extract_canonical_state_np,
    get_default_belief_net,
)
from doudizhu_ai.cards import (
    CARD_TO_STR,
    FULL_DECK_COUNTS,
    VALID_CARD_CODES,
    compute_unseen_cards,
    format_compact,
)
from doudizhu_ai.state import (
    INITIAL_HAND_SIZES,
    POSITIONS,
    GameState,
    classic_terminal_score,
)

TRAJECTORY_SCHEMA = "doudizhu_trajectory.v1"
DEFAULT_TRAJECTORY_DIR = Path.home() / ".doudizhu_ai" / "trajectories"
DEFAULT_BELIEF_SUMMARY_SAMPLES = 64

_SHORT_POS_NAME: dict[str, str] = {
    "landlord": "landlord",
    "landlord_down": "down",
    "landlord_up": "up",
}


def _remove_multiset(cards: list[int], to_remove: list[int]) -> list[int]:
    rem = collections.Counter(cards)
    for c in to_remove:
        if rem[c] <= 0:
            raise ValueError(f"card {CARD_TO_STR.get(c, str(c))} not present in hand")
        rem[c] -= 1
    out: list[int] = []
    for c in sorted(rem):
        out.extend([c] * rem[c])
    return out


def resolve_revealed_remaining(
    *,
    my_pos: str,
    my_hand: list[int],
    three_landlord_cards: list[int],
    played_cards: dict[str, list[int]],
    cards_left: dict[str, int],
    revealed_inputs: dict[str, list[int]],
) -> dict[str, list[int]]:
    """Validate and complete all three seats' remaining hands from 1 or 2 revealed opponents.

    When one opponent's remaining cards are supplied, the other opponent's remaining
    cards are uniquely inferred via 54-card deck conservation. When both are supplied,
    their union is checked against the exact unseen pool.
    """
    if not revealed_inputs:
        raise ValueError("must supply at least one opponent's remaining cards")

    other_positions = [p for p in POSITIONS if p != my_pos]
    for pos in revealed_inputs:
        if pos not in POSITIONS:
            raise ValueError(f"unknown position {pos!r}")
        if pos == my_pos:
            raise ValueError(
                f"cannot reveal own seat ({_SHORT_POS_NAME[my_pos]}); specify opponent seat(s)"
            )

    unseen = compute_unseen_cards(my_hand, played_cards)
    expected_unseen = int(cards_left[other_positions[0]]) + int(cards_left[other_positions[1]])
    if len(unseen) != expected_unseen:
        raise ValueError(
            f"cannot reconstruct opponents' hands: unseen pool has {len(unseen)} cards, "
            f"but opponents' cards_left sum to {expected_unseen} (was 'sync' used?)"
        )

    unseen_counter = collections.Counter(unseen)
    resolved_opps: dict[str, list[int]] = {}
    for pos, raw_cards in revealed_inputs.items():
        cards = sorted(raw_cards)
        expected_n = int(cards_left[pos])
        if len(cards) != expected_n:
            raise ValueError(
                f"[{_SHORT_POS_NAME[pos]}] expected {expected_n} remaining card(s), got {len(cards)}"
            )
        resolved_opps[pos] = cards

    if len(resolved_opps) == 1:
        known_pos = next(iter(resolved_opps))
        other_pos = other_positions[1] if other_positions[0] == known_pos else other_positions[0]
        known_counter = collections.Counter(resolved_opps[known_pos])
        overflow = known_counter - unseen_counter
        if overflow:
            bad = format_compact(sorted(overflow.elements()))
            raise ValueError(
                f"[{_SHORT_POS_NAME[known_pos]}] card(s) {bad} not available in unseen deck"
            )
        inferred = sorted((unseen_counter - known_counter).elements())
        if len(inferred) != int(cards_left[other_pos]):
            raise ValueError(
                f"[{_SHORT_POS_NAME[other_pos]}] inferred {len(inferred)} cards, "
                f"expected {cards_left[other_pos]}"
            )
        resolved_opps[other_pos] = inferred
    else:
        combined = collections.Counter(resolved_opps[other_positions[0]]) + collections.Counter(
            resolved_opps[other_positions[1]]
        )
        if combined != unseen_counter:
            extra = combined - unseen_counter
            missing = unseen_counter - combined
            parts: list[str] = []
            if extra:
                parts.append(f"extra={format_compact(sorted(extra.elements()))}")
            if missing:
                parts.append(f"missing={format_compact(sorted(missing.elements()))}")
            raise ValueError(
                "revealed opponent hands do not match remaining unseen deck"
                + (f" ({', '.join(parts)})" if parts else "")
            )

    remaining_by_pos: dict[str, list[int]] = {
        my_pos: sorted(my_hand),
        other_positions[0]: resolved_opps[other_positions[0]],
        other_positions[1]: resolved_opps[other_positions[1]],
    }

    # Check locked landlord bottom cards constraint.
    if three_landlord_cards:
        locked_bottom = collections.Counter(three_landlord_cards) - collections.Counter(
            played_cards["landlord"]
        )
        missing_bottom = locked_bottom - collections.Counter(remaining_by_pos["landlord"])
        if missing_bottom:
            bad = format_compact(sorted(missing_bottom.elements()))
            raise ValueError(
                f"unplayed landlord bottom card(s) {bad} missing from landlord's remaining hand"
            )

    return remaining_by_pos


def auto_infer_remaining_hands(
    *,
    my_pos: str,
    my_hand: list[int],
    three_landlord_cards: list[int],
    played_cards: dict[str, list[int]],
    cards_left: dict[str, int],
    has_sync: bool = False,
) -> dict[str, list[int]] | None:
    """Automatically infer all remaining hands when an opponent has 0 cards left."""
    if has_sync:
        return None
    empty_opps = [p for p in POSITIONS if p != my_pos and int(cards_left[p]) == 0]
    if not empty_opps:
        return None
    try:
        return resolve_revealed_remaining(
            my_pos=my_pos,
            my_hand=my_hand,
            three_landlord_cards=three_landlord_cards,
            played_cards=played_cards,
            cards_left=cards_left,
            revealed_inputs={empty_opps[0]: []},
        )
    except ValueError:
        return None


def reconstruct_initial_hands(
    *,
    played_cards: dict[str, list[int]],
    remaining_by_pos: dict[str, list[int]],
    three_landlord_cards: list[int],
) -> dict[str, list[int]] | None:
    """Reconstruct and verify the full 20/17/17 initial deal from played + remaining cards."""
    initial: dict[str, list[int]] = {}
    total_counter: collections.Counter[int] = collections.Counter()
    for pos in POSITIONS:
        cards = sorted(list(played_cards[pos]) + list(remaining_by_pos[pos]))
        if len(cards) != INITIAL_HAND_SIZES[pos]:
            return None
        initial[pos] = cards
        total_counter.update(cards)
    if total_counter != FULL_DECK_COUNTS:
        return None
    if three_landlord_cards:
        if collections.Counter(three_landlord_cards) - collections.Counter(initial["landlord"]):
            return None
    return initial


def reconstruct_hands_per_ply(
    initial_hands: dict[str, list[int]],
    action_seq: list[tuple[str, list[int]]],
) -> list[dict[str, list[int]]] | None:
    """Reconstruct exact 3-player hands BEFORE each ply in `action_seq`."""
    cur = {pos: sorted(initial_hands[pos]) for pos in POSITIONS}
    per_ply: list[dict[str, list[int]]] = []
    for pos, move in action_seq:
        per_ply.append({p: list(cur[p]) for p in POSITIONS})
        if move:
            try:
                cur[pos] = _remove_multiset(cur[pos], move)
            except ValueError:
                return None
    return per_ply


def summarize_belief_prediction(
    state: GameState,
    *,
    n_samples: int = DEFAULT_BELIEF_SUMMARY_SAMPLES,
    seed: int | None = None,
    config: BeliefConfig | None = None,
) -> dict[str, Any] | None:
    """Compute a compact Belief Transformer summary for `state` (my_pos perspective).

    Returns expected rank counts for `opp0` and `opp1` (in cyclic seat order),
    high-card/rocket/bomb probabilities, ESS ratio, and backend metadata.
    Returns None if the visible state cannot be consistently split (e.g. partial deck).
    """
    try:
        canon = extract_canonical_state_np(state)
        my_seat = int(canon["seat"])
        opp0_pos = POSITIONS[(my_seat + 1) % 3]
        opp1_pos = POSITIONS[(my_seat + 2) % 3]

        unseen = compute_unseen_cards(state.hand, state.played_cards)
        expected_unseen = int(state.cards_left[opp0_pos]) + int(state.cards_left[opp1_pos])
        if len(unseen) != expected_unseen:
            return None

        locked_landlord = _extract_locked_landlord_cards(state, unseen)
        pool = list(unseen)
        for card in locked_landlord:
            pool.remove(card)

        need0 = int(state.cards_left[opp0_pos]) - (
            len(locked_landlord) if opp0_pos == "landlord" else 0
        )
        need1 = int(state.cards_left[opp1_pos]) - (
            len(locked_landlord) if opp1_pos == "landlord" else 0
        )
        if need0 < 0 or need1 < 0 or need0 + need1 != len(pool):
            return None

        free_pool_np = _counts_from_cards(pool)
        locked_cnt = np.zeros(15, dtype=np.int32)
        for c in locked_landlord:
            locked_cnt[_CODE_TO_RANK[c]] += 1
        lock0_cnt = locked_cnt if opp0_pos == "landlord" else np.zeros(15, dtype=np.int32)
        lock1_cnt = locked_cnt if opp1_pos == "landlord" else np.zeros(15, dtype=np.int32)

        backend = "deterministic"
        ess_ratio = 1.0
        temperature: float | None = None
        used_samples = 0

        if need0 == 0 or need1 == 0:
            k0 = free_pool_np if need1 == 0 else np.zeros(15, dtype=np.int32)
            opp0_samples = (k0 + lock0_cnt)[None, :]
            opp1_samples = (free_pool_np - k0 + lock1_cnt)[None, :]
        else:
            neural_net = config.net if config is not None else get_default_belief_net()
            rng = random.Random(seed)
            if neural_net is not None:
                from doudizhu_ai.belief import _temperature

                temp = _temperature(neural_net, config)
                samples_k0, ess_ratio = neural_net.sample_worlds_v2_np(
                    canon=canon,
                    n_samples=n_samples,
                    rng=rng,
                    temperature=temp,
                    stratified=True,
                )
                opp0_samples = samples_k0 + lock0_cnt[None, :]
                opp1_samples = (free_pool_np[None, :] - samples_k0) + lock1_cnt[None, :]
                backend = "neural_transformer_ar"
                temperature = round(float(temp), 4)
                used_samples = int(n_samples)
            else:
                worlds, binfo = sample_determinizations(
                    state, n=n_samples, rng=rng, stratified=True, config=config
                )
                if not worlds:
                    return None
                opp0_samples = np.stack(
                    [_counts_from_cards(w[opp0_pos]) for w in worlds], axis=0
                )
                opp1_samples = np.stack(
                    [_counts_from_cards(w[opp1_pos]) for w in worlds], axis=0
                )
                backend = str(binfo.get("belief_backend", "rule_fallback"))
                ess_ratio = float(binfo.get("effective_sample_acceptance", 1.0))
                used_samples = len(worlds)

        opp0_exp = np.round(opp0_samples.mean(axis=0).astype(np.float64), 4).tolist()
        opp1_exp = np.round(opp1_samples.mean(axis=0).astype(np.float64), 4).tolist()

        return {
            "backend": backend,
            "n_samples": used_samples,
            "temperature": temperature,
            "ess_ratio": round(float(ess_ratio), 4),
            "opp0_pos": opp0_pos,
            "opp1_pos": opp1_pos,
            "need0": int(need0),
            "need1": int(need1),
            "free_pool": [int(x) for x in free_pool_np.tolist()],
            "locked_landlord_cards": list(locked_landlord),
            "ranks": list(VALID_CARD_CODES),
            "opp0_expected_counts": opp0_exp,
            "opp1_expected_counts": opp1_exp,
            "opp0_rj_prob": round(float((opp0_samples[:, 14] > 0).mean()), 4),
            "opp0_bj_prob": round(float((opp0_samples[:, 13] > 0).mean()), 4),
            "opp0_rocket_prob": round(
                float(((opp0_samples[:, 14] > 0) & (opp0_samples[:, 13] > 0)).mean()), 4
            ),
            "opp1_rocket_prob": round(
                float(((opp1_samples[:, 14] > 0) & (opp1_samples[:, 13] > 0)).mean()), 4
            ),
            "opp0_bomb_prob": round(
                float((opp0_samples[:, :13] == 4).any(axis=1).mean()), 4
            ),
            "opp1_bomb_prob": round(
                float((opp1_samples[:, :13] == 4).any(axis=1).mean()), 4
            ),
        }
    except Exception:
        return None


def build_trajectory_record(
    *,
    my_pos: str,
    initial_hand: list[int],
    three_landlord_cards: list[int],
    played_cards: dict[str, list[int]],
    action_seq: list[tuple[str, list[int]]],
    cards_left: dict[str, int],
    bomb_count: int,
    base_score: int,
    multipliers: dict[str, int],
    max_multiplier: int | None,
    landlord_moves_count: int,
    peasant_moves_count: int,
    game_over: bool,
    winner: str | None,
    wp_history: list[float],
    ai_turn_details: dict[int, dict[str, Any]],
    belief_turn_details: dict[int, dict[str, Any]],
    ply_observations: dict[int, dict[str, Any]],
    revealed_remaining: dict[str, list[int]] | None,
    reveal_source: str | None,
    bids: list[dict[str, Any]],
    double: dict[str, Any] | None,
    events: list[dict[str, Any]],
    table_result: dict[str, Any] | None,
    started_at: float | None,
    end_reason: str,
    source: str | None,
    engine_version: str,
    budget_sec: float,
    search_config: dict[str, Any],
) -> dict[str, Any]:
    """Assemble a complete `doudizhu_trajectory.v1` JSON record."""
    now = _dt.datetime.now()
    has_sync = any(e.get("cmd") == "sync" for e in events)

    terminal_scores: dict[str, float] | None = None
    my_score: float | None = None
    we_won: bool | None = None
    spring_tag = ""
    if game_over and winner is not None:
        terminal_scores = classic_terminal_score(
            winner=winner,
            bomb_count=bomb_count,
            landlord_moves=landlord_moves_count,
            peasant_moves=peasant_moves_count,
            base_score=base_score,
            multipliers=multipliers,
            max_multiplier=max_multiplier,
        )
        my_score = terminal_scores[my_pos]
        we_won = my_score > 0.0
        if winner == "landlord" and peasant_moves_count == 0:
            spring_tag = "SPRING"
        elif winner == "peasants" and landlord_moves_count == 1:
            spring_tag = "ANTI-SPRING"

    initial_hands: dict[str, list[int]] | None = None
    per_ply_gt: list[dict[str, list[int]]] | None = None
    if revealed_remaining is not None and not has_sync:
        initial_hands = reconstruct_initial_hands(
            played_cards=played_cards,
            remaining_by_pos=revealed_remaining,
            three_landlord_cards=three_landlord_cards,
        )
        if initial_hands is not None:
            per_ply_gt = reconstruct_hands_per_ply(initial_hands, action_seq)

    ground_truth_complete = initial_hands is not None and per_ply_gt is not None

    steps: list[dict[str, Any]] = []
    n_plies = len(action_seq)
    for idx, (pos, move) in enumerate(action_seq):
        is_last = idx == n_plies - 1
        ai_det = ai_turn_details.get(idx)
        action_source = (
            "ai"
            if ai_det is not None
            else ("opponent" if pos != my_pos else "me_override")
        )
        step: dict[str, Any] = {
            "ply": idx,
            "actor": pos,
            "actor_short": _SHORT_POS_NAME[pos],
            "action": list(move),
            "action_compact": format_compact(move) if move else "PASS",
            "action_source": action_source,
            "observation": ply_observations.get(idx),
            "ai": ai_det,
            "belief": belief_turn_details.get(idx),
            "ground_truth_hands": per_ply_gt[idx] if per_ply_gt is not None else None,
            "done": bool(game_over and is_last),
            "reward": (
                float(terminal_scores[pos])
                if (game_over and is_last and terminal_scores is not None)
                else 0.0
            ),
            "my_reward": (
                float(my_score)
                if (game_over and is_last and my_score is not None)
                else 0.0
            ),
        }
        steps.append(step)

    return {
        "schema": TRAJECTORY_SCHEMA,
        "started_at": started_at,
        "saved_at": _time.time(),
        "saved_iso": now.isoformat(timespec="seconds"),
        "end_reason": end_reason,
        "source": source,
        "engine": engine_version,
        "budget_sec": budget_sec,
        "search": dict(search_config),
        "position": my_pos,
        "position_short": _SHORT_POS_NAME[my_pos],
        "initial_hand": list(initial_hand),
        "initial_hand_compact": format_compact(initial_hand),
        "three_landlord_cards": list(three_landlord_cards),
        "three_landlord_cards_compact": format_compact(three_landlord_cards),
        "revealed_remaining": (
            {p: list(revealed_remaining[p]) for p in POSITIONS}
            if revealed_remaining is not None
            else None
        ),
        "revealed_remaining_compact": (
            {p: format_compact(revealed_remaining[p]) for p in POSITIONS}
            if revealed_remaining is not None
            else None
        ),
        "reveal_source": reveal_source,
        "ground_truth_complete": ground_truth_complete,
        "has_sync": has_sync,
        "initial_hands": (
            {p: list(initial_hands[p]) for p in POSITIONS}
            if initial_hands is not None
            else None
        ),
        "initial_hands_compact": (
            {p: format_compact(initial_hands[p]) for p in POSITIONS}
            if initial_hands is not None
            else None
        ),
        "bids": list(bids),
        "double": double,
        "outcome": {
            "game_over": game_over,
            "winner": winner,
            "we_won": we_won,
            "my_score": my_score,
            "terminal_scores": terminal_scores,
            "bombs": bomb_count,
            "spring_tag": spring_tag,
            "cards_left": dict(cards_left),
            "total_plies": n_plies,
        },
        "table_result": table_result,
        "wp_history": list(wp_history),
        "events": list(events),
        "steps": steps,
    }


def write_trajectory_atomic(
    record: dict[str, Any],
    *,
    trajectory_dir: Path,
    old_path: Path | None,
) -> Path:
    """Atomically write a trajectory JSON file, replacing `old_path` if outcome tag changed."""
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    outcome = record["outcome"]
    if outcome["game_over"] and outcome["we_won"] is not None:
        outcome_tag = "win" if outcome["we_won"] else "loss"
    else:
        outcome_tag = "in_progress" if record["end_reason"] == "in_progress" else "aborted"

    gt_tag = "_gt" if record.get("ground_truth_complete") else ""
    started = _dt.datetime.fromtimestamp(record.get("started_at") or _time.time())
    stamp = started.strftime("%Y%m%d_%H%M%S")
    base_name = f"{stamp}_{record['position_short']}_{outcome_tag}{gt_tag}"
    path = trajectory_dir / f"{base_name}.json"
    seq_i = 1
    while path != old_path and path.exists():
        path = trajectory_dir / f"{base_name}_{seq_i}.json"
        seq_i += 1
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    if old_path is not None and old_path != path:
        old_path.unlink(missing_ok=True)
    return path
