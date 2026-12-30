"""Opt-in trajectory persistence, opponent hand reveal, and Belief summaries.

Saves per-ply observations, actions, AI search metadata, Belief Transformer
prediction summaries, terminal/table rewards, and verified ground-truth opponent
hands (either auto-inferred when an opponent goes out or entered via `reveal`)
as atomic `doudizhu_trajectory.v1` JSON files.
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

from doudizhu_ai.belief import BeliefConfig, sample_determinizations
from doudizhu_ai.belief_net import _CODE_TO_RANK, _POS_TO_SEAT, _counts_from_cards
from doudizhu_ai.cards import (
    FULL_DECK_COUNTS,
    compute_unseen_cards,
    format_compact,
    is_bomb_or_rocket,
)
from doudizhu_ai.state import (
    INITIAL_HAND_SIZES,
    POSITIONS,
    GameState,
    _infer_last_move,
    classic_terminal_score,
)

TRAJECTORY_SCHEMA = "doudizhu_trajectory.v1"
DEFAULT_TRAJECTORY_DIR = Path.home() / ".doudizhu_ai" / "trajectories"
DEFAULT_BELIEF_SUMMARY_SAMPLES = 64

SHORT_POS_NAME: dict[str, str] = {
    "landlord": "landlord",
    "landlord_down": "down",
    "landlord_up": "up",
}


def resolve_remaining_hands(
    *,
    my_pos: str,
    my_hand: list[int],
    initial_hand: list[int],
    three_landlord_cards: list[int],
    played_cards: dict[str, list[int]],
    cards_left: dict[str, int],
    revealed_by_pos: dict[str, list[int]] | None = None,
    has_sync: bool = False,
) -> tuple[dict[str, list[int]] | None, dict[str, list[int]] | None]:
    """Validate/complete all three remaining hands and reconstruct initial hands.

    Args:
        revealed_by_pos: Optional mapping containing 0, 1, or 2 opponent positions
            (`p != my_pos`) mapped to their remaining unplayed cards.
            - If 0 opponents are given, auto-infers both remaining hands iff one
              opponent has `cards_left == 0` and unseen counts match cleanly;
              otherwise returns `(None, None)`.
            - If 1 opponent is given, validates it and auto-infers the other
              opponent's remaining cards from the unseen deck pool.
            - If 2 opponents are given, cross-checks both against the unseen pool.

    Returns:
        `(remaining_hands, initial_hands)` where each maps all three `POSITIONS`
        to sorted int card codes. `initial_hands` is `None` when `has_sync` is
        True (missing plays prevent exact initial-deal reconstruction).

    Raises:
        ValueError: If explicit `revealed_by_pos` conflicts with `cards_left`,
            the 54-card deck, or landlord bottom cards.
    """
    other_positions = [p for p in POSITIONS if p != my_pos]
    p0, p1 = other_positions[0], other_positions[1]
    explicit = bool(revealed_by_pos)
    provided = dict(revealed_by_pos or {})

    for pos in provided:
        if pos not in other_positions:
            raise ValueError(
                f"Cannot reveal your own seat ({SHORT_POS_NAME.get(pos, pos)}); "
                f"specify opponent seat(s): {', '.join(SHORT_POS_NAME[p] for p in other_positions)}"
            )

    unseen = compute_unseen_cards(my_hand, played_cards)
    expected_unseen = int(cards_left[p0]) + int(cards_left[p1])
    if len(unseen) != expected_unseen:
        if explicit:
            raise ValueError(
                f"Cannot reconcile unseen deck ({len(unseen)} cards) with opponent counts "
                f"({SHORT_POS_NAME[p0]}={cards_left[p0]}, {SHORT_POS_NAME[p1]}={cards_left[p1]})"
            )
        return None, None

    unseen_cnt = collections.Counter(unseen)
    remaining: dict[str, list[int]] = {my_pos: sorted(my_hand)}

    if len(provided) == 0:
        if cards_left[p0] == 0:
            remaining[p0] = []
            remaining[p1] = sorted(unseen)
        elif cards_left[p1] == 0:
            remaining[p1] = []
            remaining[p0] = sorted(unseen)
        else:
            return None, None
    elif len(provided) == 1:
        p_given = next(iter(provided))
        p_other = p1 if p_given == p0 else p0
        rem_given = sorted(provided[p_given])
        if len(rem_given) != int(cards_left[p_given]):
            raise ValueError(
                f"{SHORT_POS_NAME[p_given]} has {cards_left[p_given]} card(s) left, "
                f"got {len(rem_given)}"
            )
        given_cnt = collections.Counter(rem_given)
        if given_cnt - unseen_cnt:
            extra = sorted((given_cnt - unseen_cnt).elements())
            raise ValueError(
                f"{SHORT_POS_NAME[p_given]} revealed card(s) not in unseen deck: {format_compact(extra)}"
            )
        rem_other = sorted((unseen_cnt - given_cnt).elements())
        if len(rem_other) != int(cards_left[p_other]):
            raise ValueError(
                f"Inferred {SHORT_POS_NAME[p_other]} count {len(rem_other)} does not match "
                f"cards_left={cards_left[p_other]}"
            )
        remaining[p_given] = rem_given
        remaining[p_other] = rem_other
    else:
        rem0 = sorted(provided[p0])
        rem1 = sorted(provided[p1])
        if len(rem0) != int(cards_left[p0]):
            raise ValueError(
                f"{SHORT_POS_NAME[p0]} has {cards_left[p0]} card(s) left, got {len(rem0)}"
            )
        if len(rem1) != int(cards_left[p1]):
            raise ValueError(
                f"{SHORT_POS_NAME[p1]} has {cards_left[p1]} card(s) left, got {len(rem1)}"
            )
        combined = collections.Counter(rem0) + collections.Counter(rem1)
        if combined != unseen_cnt:
            extra = sorted((combined - unseen_cnt).elements())
            missing = sorted((unseen_cnt - combined).elements())
            parts: list[str] = []
            if extra:
                parts.append(f"unexpected={format_compact(extra)}")
            if missing:
                parts.append(f"missing={format_compact(missing)}")
            raise ValueError(
                "Revealed opponent hands do not match unseen deck (" + ", ".join(parts) + ")"
            )
        remaining[p0] = rem0
        remaining[p1] = rem1

    # Validate landlord bottom cards against landlord's played + remaining cards.
    if three_landlord_cards:
        locked_bottom = collections.Counter(three_landlord_cards) - collections.Counter(
            played_cards.get("landlord", [])
        )
        rem_landlord_cnt = collections.Counter(remaining["landlord"])
        if locked_bottom - rem_landlord_cnt:
            missing_b = sorted((locked_bottom - rem_landlord_cnt).elements())
            if explicit:
                raise ValueError(
                    f"Landlord remaining hand is missing unplayed bottom card(s): {format_compact(missing_b)}"
                )
            return None, None

    if has_sync:
        return remaining, None

    initial_hands = {
        pos: sorted(list(played_cards.get(pos, [])) + list(remaining[pos]))
        for pos in POSITIONS
    }
    for pos in POSITIONS:
        if len(initial_hands[pos]) != INITIAL_HAND_SIZES[pos]:
            if explicit:
                raise ValueError(
                    f"Reconstructed initial hand for {SHORT_POS_NAME[pos]} has "
                    f"{len(initial_hands[pos])} cards, expected {INITIAL_HAND_SIZES[pos]}"
                )
            return None, None

    if initial_hands[my_pos] != sorted(initial_hand):
        if explicit:
            raise ValueError("Reconstructed hand does not match your initial hand")
        return None, None

    total_deck = collections.Counter()
    for pos in POSITIONS:
        total_deck.update(initial_hands[pos])
    if total_deck != FULL_DECK_COUNTS:
        if explicit:
            raise ValueError("Reconstructed 3-player deal violates 54-card deck conservation")
        return None, None

    if three_landlord_cards:
        if collections.Counter(three_landlord_cards) - collections.Counter(initial_hands["landlord"]):
            if explicit:
                raise ValueError("Landlord initial hand does not contain three_landlord_cards")
            return None, None

    return remaining, initial_hands


def reconstruct_hands_per_ply(
    initial_hands: dict[str, list[int]],
    action_seq: list[tuple[str, list[int]]],
) -> list[dict[str, list[int]]]:
    """Replay `action_seq` from `initial_hands` to get exact hands before each ply."""
    cur = {pos: collections.Counter(initial_hands[pos]) for pos in POSITIONS}
    out: list[dict[str, list[int]]] = []
    for ply_idx, (pos, move) in enumerate(action_seq):
        out.append({p: sorted(cur[p].elements()) for p in POSITIONS})
        if move:
            mv_cnt = collections.Counter(move)
            if mv_cnt - cur[pos]:
                raise ValueError(
                    f"Action at ply {ply_idx + 1} ({SHORT_POS_NAME[pos]} {format_compact(move)}) "
                    "uses card(s) not in reconstructed hand"
                )
            cur[pos] -= mv_cnt
    return out


def summarize_belief_state(
    state: GameState,
    *,
    n_samples: int = DEFAULT_BELIEF_SUMMARY_SAMPLES,
    seed: int | None = None,
    config: BeliefConfig | None = None,
) -> dict[str, Any] | None:
    """Compute a compact Belief Transformer prediction summary for `state`.

    Returns expected per-rank card counts for cyclic opponents `opp0 = (seat+1)%3`
    and `opp1 = (seat+2)%3`, along with joker, rocket, and bomb probabilities.
    """
    try:
        my_seat = _POS_TO_SEAT[state.position]
        opp0_pos = POSITIONS[(my_seat + 1) % 3]
        opp1_pos = POSITIONS[(my_seat + 2) % 3]
        rng = random.Random(seed) if seed is not None else random.Random()
        worlds, info = sample_determinizations(
            state=state,
            n=max(1, int(n_samples)),
            rng=rng,
            stratified=True,
            config=config,
        )
        if not worlds:
            return None

        n_w = len(worlds)
        cnt0 = np.zeros((n_w, 15), dtype=np.int32)
        cnt1 = np.zeros((n_w, 15), dtype=np.int32)
        for i, w in enumerate(worlds):
            cnt0[i] = _counts_from_cards(w[opp0_pos])
            cnt1[i] = _counts_from_cards(w[opp1_pos])

        exp0 = cnt0.mean(axis=0)
        exp1 = cnt1.mean(axis=0)
        p0_rj = float((cnt0[:, 14] > 0).mean())
        p0_bj = float((cnt0[:, 13] > 0).mean())
        p0_rk = float(((cnt0[:, 14] > 0) & (cnt0[:, 13] > 0)).mean())
        p1_rk = float(((cnt1[:, 14] > 0) & (cnt1[:, 13] > 0)).mean())
        p0_bomb = float((cnt0[:, :13] == 4).any(axis=1).mean())
        p1_bomb = float((cnt1[:, :13] == 4).any(axis=1).mean())

        unseen = compute_unseen_cards(state.hand, state.played_cards)
        locked = list(info.get("locked_landlord_cards") or [])
        unseen_cnt = _counts_from_cards(unseen)
        locked_cnt = _counts_from_cards(locked)
        free_pool = np.maximum(0, unseen_cnt - locked_cnt)

        return {
            "backend": str(info.get("belief_backend", "unknown")),
            "n_samples": n_w,
            "ess_ratio": round(float(info.get("effective_sample_acceptance", 1.0)), 4),
            "pass_constraints_count": int(info.get("pass_constraints_count", 0)),
            "locked_landlord_cards": locked,
            "opp0_pos": opp0_pos,
            "opp1_pos": opp1_pos,
            "opp0_cards_left": int(state.cards_left[opp0_pos]),
            "opp1_cards_left": int(state.cards_left[opp1_pos]),
            "free_pool": [int(x) for x in free_pool],
            "opp0_expected": [round(float(x), 4) for x in exp0],
            "opp1_expected": [round(float(x), 4) for x in exp1],
            "opp0_rj_prob": round(p0_rj, 4),
            "opp0_bj_prob": round(p0_bj, 4),
            "opp0_rocket_prob": round(p0_rk, 4),
            "opp1_rocket_prob": round(p1_rk, 4),
            "opp0_bomb_prob": round(p0_bomb, 4),
            "opp1_bomb_prob": round(p1_bomb, 4),
        }
    except Exception:
        return None


def _reconstruct_public_observations(
    *,
    my_pos: str,
    initial_hand: list[int],
    three_landlord_cards: list[int],
    action_seq: list[tuple[str, list[int]]],
) -> list[dict[str, Any]]:
    """Reconstruct observable state before every ply for a clean (non-synced) game."""
    my_hand_cnt = collections.Counter(initial_hand)
    played: dict[str, list[int]] = {p: [] for p in POSITIONS}
    cards_left: dict[str, int] = dict(INITIAL_HAND_SIZES)
    bomb_count = 0
    prefix_seq: list[tuple[str, list[int]]] = []
    obs_list: list[dict[str, Any]] = []

    for pos, move in action_seq:
        last_move, last_pos = _infer_last_move(prefix_seq, pos)
        rem_bottom = sorted(
            (
                collections.Counter(three_landlord_cards)
                - collections.Counter(played["landlord"])
            ).elements()
        )
        obs_list.append(
            {
                "my_hand": sorted(my_hand_cnt.elements()),
                "played_cards": {p: list(played[p]) for p in POSITIONS},
                "cards_left": dict(cards_left),
                "last_move": list(last_move),
                "last_move_pos": last_pos,
                "remaining_bottom": rem_bottom,
                "bomb_count": bomb_count,
            }
        )
        if move:
            if pos == my_pos:
                my_hand_cnt -= collections.Counter(move)
            played[pos].extend(move)
            cards_left[pos] = max(0, cards_left[pos] - len(move))
            if is_bomb_or_rocket(move):
                bomb_count += 1
        prefix_seq.append((pos, list(move)))
    return obs_list


def build_trajectory_record(
    *,
    my_pos: str,
    hand: list[int],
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
    ai_belief_summaries: dict[int, dict[str, Any]],
    revealed_remaining: dict[str, list[int]] | None,
    reveal_source: str | None,
    bids: list[dict[str, Any]],
    double: dict[str, Any] | None,
    events: list[dict[str, Any]],
    table_result: dict[str, Any] | None,
    started_at: float | None,
    end_reason: str,
    source: str | None,
    engine: str,
    budget_sec: float,
    search_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Assemble a complete `doudizhu_trajectory.v1` JSON dictionary."""
    now = _dt.datetime.now()
    has_sync = any(e.get("cmd") == "sync" for e in events)

    my_score: float | None = None
    terminal_scores: dict[str, float] | None = None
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

    # Attempt to reconstruct verified initial hands & per-ply ground-truth hands.
    resolved_remaining: dict[str, list[int]] | None = None
    initial_hands: dict[str, list[int]] | None = None
    eff_reveal_source = reveal_source
    try:
        if revealed_remaining is not None:
            opp_only = {p: list(revealed_remaining[p]) for p in POSITIONS if p != my_pos and p in revealed_remaining}
            resolved_remaining, initial_hands = resolve_remaining_hands(
                my_pos=my_pos,
                my_hand=hand,
                initial_hand=initial_hand,
                three_landlord_cards=three_landlord_cards,
                played_cards=played_cards,
                cards_left=cards_left,
                revealed_by_pos=opp_only,
                has_sync=has_sync,
            )
        elif game_over and not has_sync:
            resolved_remaining, initial_hands = resolve_remaining_hands(
                my_pos=my_pos,
                my_hand=hand,
                initial_hand=initial_hand,
                three_landlord_cards=three_landlord_cards,
                played_cards=played_cards,
                cards_left=cards_left,
                revealed_by_pos=None,
                has_sync=False,
            )
            if resolved_remaining is not None:
                eff_reveal_source = "auto_opponent_win"
    except ValueError:
        resolved_remaining = None
        initial_hands = None

    hands_per_ply: list[dict[str, list[int]]] | None = None
    if initial_hands is not None:
        try:
            hands_per_ply = reconstruct_hands_per_ply(initial_hands, action_seq)
        except ValueError:
            initial_hands = None
            hands_per_ply = None

    ground_truth_complete = initial_hands is not None and hands_per_ply is not None
    public_obs = (
        _reconstruct_public_observations(
            my_pos=my_pos,
            initial_hand=initial_hand,
            three_landlord_cards=three_landlord_cards,
            action_seq=action_seq,
        )
        if not has_sync
        else None
    )

    n_plies = len(action_seq)
    steps: list[dict[str, Any]] = []
    for idx, (pos, move) in enumerate(action_seq):
        ai_det = ai_turn_details.get(idx)
        action_source = "opponent" if pos != my_pos else ("ai" if ai_det is not None else "me_override")
        is_last = idx == n_plies - 1
        step_reward = float(my_score) if (is_last and my_score is not None) else 0.0
        step_entry: dict[str, Any] = {
            "ply": idx + 1,
            "actor": pos,
            "actor_short": SHORT_POS_NAME[pos],
            "action": list(move),
            "action_compact": format_compact(move) if move else "PASS",
            "action_source": action_source,
            "reward": step_reward,
            "done": bool(is_last and game_over),
        }
        if public_obs is not None:
            step_entry["observation"] = public_obs[idx]
        if ai_det is not None:
            step_entry["ai"] = dict(ai_det)
        belief_sum = ai_belief_summaries.get(idx)
        if belief_sum is not None:
            step_entry["belief"] = dict(belief_sum)
        if hands_per_ply is not None:
            step_entry["ground_truth_hands"] = hands_per_ply[idx]
        steps.append(step_entry)

    return {
        "schema": TRAJECTORY_SCHEMA,
        "started_at": started_at,
        "saved_at": _time.time(),
        "saved_iso": now.isoformat(timespec="seconds"),
        "end_reason": end_reason,
        "source": source,
        "engine": engine,
        "budget_sec": budget_sec,
        "search": dict(search_cfg),
        "position": my_pos,
        "position_short": SHORT_POS_NAME[my_pos],
        "initial_hand": list(initial_hand),
        "initial_hand_compact": format_compact(initial_hand),
        "three_landlord_cards": list(three_landlord_cards),
        "three_landlord_cards_compact": format_compact(three_landlord_cards),
        "has_sync": has_sync,
        "ground_truth_complete": ground_truth_complete,
        "reveal_source": eff_reveal_source if resolved_remaining is not None else None,
        "revealed_remaining": resolved_remaining,
        "initial_hands": initial_hands,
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


def save_trajectory_atomic(
    record: dict[str, Any],
    trajectory_dir: Path,
    *,
    old_path: Path | None = None,
) -> Path:
    """Atomically write `record` to `trajectory_dir`, replacing `old_path` if renamed."""
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    outcome = record.get("outcome") or {}
    if outcome.get("game_over") and outcome.get("we_won") is not None:
        outcome_tag = "win" if outcome["we_won"] else "loss"
    else:
        outcome_tag = "in_progress" if record.get("end_reason") == "in_progress" else "aborted"

    gt_tag = "_gt" if record.get("ground_truth_complete") else ""
    started_ts = record.get("started_at") or _time.time()
    stamp = _dt.datetime.fromtimestamp(float(started_ts)).strftime("%Y%m%d_%H%M%S")
    pos_short = record.get("position_short") or SHORT_POS_NAME.get(str(record.get("position")), "unknown")
    base_name = f"{stamp}_{pos_short}_{outcome_tag}{gt_tag}"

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
