"""Constraint-filtered belief & determinization sampler for Dou Dizhu.

Implements:
1. Exact hard constraints:
   - Exact card counts (`state.cards_left`) and deck accounting (`compute_unseen_cards`).
   - Exact unplayed `three_landlord_cards` locked to Landlord's hand (zero leakage to Farmers).
2. Soft likelihood constraints (via deadlock-free Gumbel-Top-K importance resampling):
   - Opponent pass constraints inferred from `state.action_seq` (with rocket-preservation awareness
     and urgency weighting when a player or rival has few cards left).
   - Landlord bid strength prior inferred from `state.bid_history`.
3. Bidding-phase world sampler (`sample_bidding_worlds`) with prior-bid conditioning.
"""

from __future__ import annotations

from collections import Counter
import math
import os
import random
from typing import Any

import numpy as np

from doudizhu_ai.cards import FULL_DECK, VALID_CARD_CODES, classify_move, compute_unseen_cards
from doudizhu_ai.state import GameState

POSITIONS: tuple[str, str, str] = ("landlord", "landlord_down", "landlord_up")
_BID_HIGH_BONUS: tuple[tuple[int, float], ...] = (
    (14, 0.40),  # RJ (30)
    (13, 0.30),  # BJ (20)
    (12, 0.22),  # 2 (17)
    (11, 0.08),  # A (14)
)


def _counts_row_to_sorted_cards(counts: np.ndarray) -> list[int]:
    """Convert a length-15 rank-count array to a sorted list of card codes."""
    cards: list[int] = []
    for r in range(15):
        c = int(counts[r])
        if c > 0:
            code = VALID_CARD_CODES[r]
            if c == 1:
                cards.append(code)
            else:
                cards.extend([code] * c)
    return cards


def _is_opponent(pos_a: str, pos_b: str) -> bool:
    """Return True if pos_a and pos_b are on opposing teams (Landlord vs Farmer)."""
    return (pos_a == "landlord") != (pos_b == "landlord")


def _extract_locked_landlord_cards(state: GameState, unseen: list[int]) -> list[int]:
    """Return sorted cards from `three_landlord_cards` that Landlord MUST still hold.

    Uses exact multiset arithmetic: if `three_landlord_cards` contains `b_r` copies of rank `r`
    and Landlord has played `p_r` copies of rank `r` so far, then Landlord must still hold
    at least `max(0, b_r - p_r)` copies of rank `r`.
    """
    if state.position == "landlord" or not state.three_landlord_cards:
        return []

    bottom_counts = Counter(state.three_landlord_cards)
    landlord_played = Counter(state.played_cards.get("landlord", []))
    unseen_counts = Counter(unseen)
    landlord_limit = max(0, int(state.cards_left.get("landlord", 0)))

    locked: list[int] = []
    for rank in sorted(bottom_counts):
        must_hold = bottom_counts[rank] - landlord_played.get(rank, 0)
        if must_hold <= 0:
            continue
        take = min(must_hold, unseen_counts.get(rank, 0), landlord_limit - len(locked))
        if take > 0:
            locked.extend([rank] * take)
            unseen_counts[rank] -= take
        if len(locked) >= landlord_limit:
            break

    locked.sort()
    return locked


def _extract_pass_constraints(
    state: GameState, other_positions: list[str]
) -> list[dict[str, Any]]:
    """Extract informative pass constraints from `state.action_seq`.

    Only extracts passes by an unseen player against an *opponent* move (teammate passes
    between Farmers are often cooperative and are intentionally excluded).
    """
    if not state.action_seq:
        return []

    other_set = set(other_positions)
    # Reconstruct exact cards_left at the start of action_seq by adding back plays in action_seq.
    cur_left: dict[str, int] = {
        p: int(state.cards_left.get(p, 0)) for p in POSITIONS
    }
    for pos, action in state.action_seq:
        if pos in cur_left and action:
            cur_left[pos] += len(action)

    # Deduplicate by (passer, move_type, main_rank) keeping the highest-urgency observation.
    best_by_key: dict[tuple[str, str, int | None], dict[str, Any]] = {}

    last_move: list[int] = []
    last_pos: str | None = None
    passes_since_last = 0

    for pos, action in state.action_seq:
        if action:
            if pos in cur_left:
                cur_left[pos] = max(0, cur_left[pos] - len(action))
            last_move = list(action)
            last_pos = pos
            passes_since_last = 0
        else:
            if (
                last_move
                and last_pos is not None
                and last_pos != pos
                and pos in other_set
                and _is_opponent(pos, last_pos)
            ):
                move_type, main_rank = classify_move(last_move)
                if move_type != "pass":
                    constraint = {
                        "passer": pos,
                        "rival_pos": last_pos,
                        "move_type": move_type,
                        "main_rank": main_rank,
                        "move_len": len(last_move),
                        "passer_cards_left": cur_left.get(pos, 10),
                        "rival_cards_left": cur_left.get(last_pos, 10),
                    }
                    key = (pos, move_type, main_rank)
                    prev = best_by_key.get(key)
                    if prev is None or (
                        constraint["rival_cards_left"] < prev["rival_cards_left"]
                        or constraint["passer_cards_left"] < prev["passer_cards_left"]
                    ):
                        best_by_key[key] = constraint

            passes_since_last += 1
            if passes_since_last >= 2:
                last_move = []
                last_pos = None
                passes_since_last = 0

    return list(best_by_key.values())


def _extract_bid_prior_strength(
    bid_history: list[dict[str, Any]], other_positions: list[str]
) -> float:
    """Return Landlord bid aggressiveness in [0.0, 1.0] if Landlord is unseen."""
    if "landlord" not in other_positions or not bid_history:
        return 0.0

    max_score_bid = 0
    rob_count = 0
    saw_call = False

    for entry in bid_history:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("action", entry.get("bid", ""))
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = int(raw)
            if val > max_score_bid:
                max_score_bid = val
        elif isinstance(raw, str):
            s = raw.strip().lower()
            if s in ("3", "bid_3"):
                max_score_bid = max(max_score_bid, 3)
            elif s in ("2", "bid_2"):
                max_score_bid = max(max_score_bid, 2)
            elif s in ("1", "bid_1"):
                max_score_bid = max(max_score_bid, 1)
            elif s == "rob":
                rob_count += 1
            elif s == "call":
                saw_call = True

    if max_score_bid >= 3 or rob_count >= 2:
        return 1.0
    if rob_count == 1:
        return 0.75
    if max_score_bid == 2:
        return 0.5
    if saw_call:
        return 0.4
    if max_score_bid == 1:
        return 0.2
    return 0.0


def _score_world_log_weight(
    hands_by_pos: dict[str, list[int]],
    free_landlord_cards: list[int],
    pass_constraints: list[dict[str, Any]],
    bid_prior_strength: float,
) -> float:
    """Compute soft log-likelihood weight for a proposed hidden-card assignment."""
    lw = 0.0

    if pass_constraints:
        counts_cache: dict[str, Counter[int]] = {}
        for c in pass_constraints:
            passer = c["passer"]
            hc = counts_cache.get(passer)
            if hc is None:
                hc = Counter(hands_by_pos[passer])
                counts_cache[passer] = hc

            has_rocket = hc.get(20, 0) >= 1 and hc.get(30, 0) >= 1
            rival_left = c["rival_cards_left"]
            passer_left = c["passer_cards_left"]
            if rival_left <= 3:
                urgency = 1.6
            elif passer_left <= 6:
                urgency = 1.3
            else:
                urgency = 1.0

            mtype = c["move_type"]
            r = c["main_rank"]

            if mtype == "single" and r is not None:
                if r == 20:
                    # Passed on Black Joker -> very unlikely to hold Red Joker.
                    if hc.get(30, 0) >= 1:
                        lw -= 2.4 * urgency
                elif r == 17:
                    # Passed on single 2 -> unlikely to hold jokers (only softly preserved early-game for rocket).
                    if has_rocket:
                        rocket_pen = 1.3 if (passer_left <= 7 or rival_left <= 5) else 0.7
                        lw -= rocket_pen * urgency
                    else:
                        if hc.get(30, 0) >= 1:
                            lw -= 1.8 * urgency
                        if hc.get(20, 0) >= 1:
                            lw -= 1.5 * urgency
                    if passer_left <= 6 and hc.get(17, 0) >= 1:
                        lw -= 0.35 * hc[17]
                elif r == 14:
                    # Passed on single A -> lower likelihood of single 2 or standalone jokers.
                    n2 = hc.get(17, 0)
                    if n2 == 1:
                        lw -= 0.9 * urgency
                    elif n2 >= 2:
                        lw -= 0.35 * urgency
                    if not has_rocket:
                        if hc.get(20, 0) >= 1:
                            lw -= 0.9 * urgency
                        if hc.get(30, 0) >= 1:
                            lw -= 0.8 * urgency
                elif r == 13 and (passer_left <= 6 or rival_left <= 4):
                    if hc.get(14, 0) == 1:
                        lw -= 0.5 * urgency
                    if hc.get(17, 0) == 1:
                        lw -= 0.7 * urgency
                    if not has_rocket and (hc.get(20, 0) >= 1 or hc.get(30, 0) >= 1):
                        lw -= 0.6 * urgency
                elif rival_left <= 2:
                    # Rival about to win: passing with any strictly higher single is very unlikely.
                    if any(rk > r for rk in hc):
                        lw -= 1.4

            elif mtype == "pair" and r is not None:
                if r == 14:
                    if hc.get(17, 0) >= 2:
                        lw -= 1.4 * urgency
                elif r >= 11:
                    if any(rk > r and cnt >= 2 for rk, cnt in hc.items() if rk <= 17):
                        lw -= 0.7 * urgency

            elif mtype in ("triple", "triple_single", "triple_pair") and r is not None:
                if r >= 12 or rival_left <= 4:
                    if any(rk > r and cnt >= 3 for rk, cnt in hc.items() if rk <= 17):
                        lw -= 0.6 * urgency

            elif mtype == "bomb" and r is not None:
                if rival_left <= 4:
                    if has_rocket or any(
                        rk > r and cnt == 4 for rk, cnt in hc.items()
                    ):
                        lw -= 1.4

            # Desperation bomb/rocket check when rival was at <= 2 cards.
            if rival_left <= 2 and mtype != "rocket":
                if has_rocket or any(cnt == 4 for cnt in hc.values()):
                    lw -= 1.2

    if bid_prior_strength > 0.0 and free_landlord_cards:
        s = bid_prior_strength
        for card in free_landlord_cards:
            if card == 30:
                lw += 0.40 * s
            elif card == 20:
                lw += 0.30 * s
            elif card == 17:
                lw += 0.22 * s
            elif card == 14:
                lw += 0.08 * s

    return lw


def _systematic_resample_indices(
    log_weights: list[float], k: int, rng: random.Random
) -> tuple[list[int], float]:
    """Low-variance Systematic Importance Resampling (SIR) weighted by exp(log_weights).

    Converges exactly to the target posterior P(w) proportional to exp(log_weight(w))
    without clipping low-acceptance regions and without ever deadlocking.
    Returns `(indices, ess_ratio)`.
    """
    m = len(log_weights)
    if m == 0 or k <= 0:
        return [], 1.0

    max_lw = max(log_weights)
    weights = [math.exp(lw - max_lw) for lw in log_weights]
    sum_w = sum(weights)
    if sum_w <= 0.0:
        return [rng.randrange(m) for _ in range(k)], 1.0

    sum_w2 = sum(w * w for w in weights)
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else float(m)
    ess_ratio = max(0.0, min(1.0, ess / float(m)))

    step = sum_w / float(k)
    u0 = rng.random() * step
    indices: list[int] = []
    cdf = weights[0]
    j = 0
    for i in range(k):
        target = u0 + i * step
        while target > cdf and j < m - 1:
            j += 1
            cdf += weights[j]
        indices.append(j)

    rng.shuffle(indices)
    return indices, ess_ratio


def sample_determinizations(
    state: GameState, n: int, rng: random.Random | None = None
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Sample `n` valid full-information worlds consistent with `state`.

    Guarantees:
    - Acting player's hand equals `sorted(state.hand)`.
    - Exact card counts matching `state.cards_left` for all 3 players.
    - All unplayed `state.three_landlord_cards` are strictly locked into Landlord's hand.
    - Soft opponent-pass constraints and Landlord bid prior applied via deadlock-free
      Systematic Importance Resampling (SIR).

    Returns:
        `(worlds, belief_info)` where each world maps
        `{"landlord": [...], "landlord_down": [...], "landlord_up": [...]}`.
    """
    if n <= 0:
        return [], {
            "locked_landlord_cards": [],
            "pass_constraints_count": 0,
            "bid_prior_strength": 0.0,
            "effective_sample_acceptance": 1.0,
            "unseen_count": 0,
            "pool_count": 0,
            "proposals_evaluated": 0,
        }

    if rng is None:
        rng = random.Random()

    my_pos = state.position
    my_hand = sorted(state.hand)
    other_positions = [p for p in POSITIONS if p != my_pos]
    p0, p1 = other_positions[0], other_positions[1]

    unseen = compute_unseen_cards(my_hand, state.played_cards)
    expected_unseen = int(state.cards_left[p0]) + int(state.cards_left[p1])
    if len(unseen) != expected_unseen:
        raise ValueError(
            f"Inconsistent card counts: unseen has {len(unseen)} cards, "
            f"but cards_left[{p0}]={state.cards_left[p0]} + "
            f"cards_left[{p1}]={state.cards_left[p1]} = {expected_unseen}."
        )

    locked_landlord = _extract_locked_landlord_cards(state, unseen)

    # Remove locked_landlord cards from unseen to build the free sampling pool.
    pool: list[int] = []
    if locked_landlord:
        locked_rem = Counter(locked_landlord)
        for card in unseen:
            if locked_rem.get(card, 0) > 0:
                locked_rem[card] -= 1
            else:
                pool.append(card)
    else:
        pool = list(unseen)

    need0 = int(state.cards_left[p0]) - (len(locked_landlord) if p0 == "landlord" else 0)
    need1 = int(state.cards_left[p1]) - (len(locked_landlord) if p1 == "landlord" else 0)
    if need0 < 0 or need1 < 0 or need0 + need1 != len(pool):
        raise ValueError(
            f"Inconsistent locked bottom cards: need0={need0}, need1={need1}, pool={len(pool)}."
        )

    pass_constraints = _extract_pass_constraints(state, other_positions)
    bid_prior_strength = _extract_bid_prior_strength(state.bid_history, other_positions)
    has_soft_constraints = bool(pass_constraints) or (bid_prior_strength > 0.0)

    # Trivial split: one unseen player has 0 free slots left -> deterministic assignment.
    if need0 == 0 or need1 == 0:
        worlds: list[dict[str, list[int]]] = []
        free0 = pool[:need0]
        free1 = pool[need0:]
        h0 = sorted(free0 + (locked_landlord if p0 == "landlord" else []))
        h1 = sorted(free1 + (locked_landlord if p1 == "landlord" else []))
        for _ in range(n):
            worlds.append({my_pos: list(my_hand), p0: list(h0), p1: list(h1)})

        belief_info = {
            "locked_landlord_cards": locked_landlord,
            "pass_constraints_count": len(pass_constraints),
            "bid_prior_strength": round(bid_prior_strength, 3),
            "effective_sample_acceptance": 1.0,
            "unseen_count": len(unseen),
            "pool_count": len(pool),
            "proposals_evaluated": n,
            "belief_backend": "deterministic",
        }
        return worlds, belief_info

    # Neural Belief Network path (when weights are loaded and enabled)
    from doudizhu_ai.belief_net import (
        _CODE_TO_RANK,
        build_features_single_np,
        exact_dp_sample_np,
        extract_canonical_state_np,
        get_default_belief_net,
    )

    neural_net = get_default_belief_net()
    if neural_net is not None:
        canon = extract_canonical_state_np(state)
        # If caller supplied a truncated synthetic action_seq snippet (<32 entries yet missing
        # cards from played_cards), temporal sequence features are out-of-distribution; fall back
        # cleanly to explicit rule-based pass/bid constraints when soft constraints are present.
        is_partial_seq = (
            len(state.action_seq) < 32
            and int(canon["seq32"].sum()) < int(canon["played"].sum())
        )
        if is_partial_seq and has_soft_constraints:
            neural_net = None

    if neural_net is not None:
        my_seat = canon["seat"]
        cyc_p0 = POSITIONS[(my_seat + 1) % 3]
        cyc_p1 = POSITIONS[(my_seat + 2) % 3]

        seq_x, static_x, free_pool_np, cyc_need0, cyc_need1 = build_features_single_np(
            canon["seat"],
            canon["my_hand"],
            canon["played"],
            canon["bottom"],
            canon["seq32"],
            canon["cards_left"],
        )
        # Ensure exact alignment with the locked_landlord calculation above
        if int(free_pool_np.sum()) == len(pool) and cyc_need0 > 0 and cyc_need1 > 0:
            temp_env = os.environ.get("DOUDIZHU_BELIEF_TEMP")
            temp = float(temp_env) if temp_env else float(neural_net.temperature)

            # Optional Landlord bid prior as additive (15, 5) log-potential
            bid_bias: np.ndarray | None = None
            if bid_prior_strength > 0.0:
                bid_bias = np.zeros((15, 5), dtype=np.float64)
                s = float(bid_prior_strength)
                for rk, bonus in _BID_HIGH_BONUS:
                    u_r = int(free_pool_np[rk])
                    if u_r <= 0:
                        continue
                    if cyc_p0 == "landlord":
                        for k_c in range(u_r + 1):
                            bid_bias[rk, k_c] = k_c * bonus * s
                    elif cyc_p1 == "landlord":
                        for k_c in range(u_r + 1):
                            bid_bias[rk, k_c] = (u_r - k_c) * bonus * s

            locked_cnt = np.zeros(15, dtype=np.int32)
            for c in locked_landlord:
                locked_cnt[_CODE_TO_RANK[c]] += 1
            lock0_cnt = locked_cnt if cyc_p0 == "landlord" else np.zeros(15, dtype=np.int32)
            lock1_cnt = locked_cnt if cyc_p1 == "landlord" else np.zeros(15, dtype=np.int32)

            if hasattr(neural_net, "sample_worlds_v2_np"):
                # Autoregressive Joint Sampler v1.2 (urgency + rank-conv + AR GRU)
                samples_k0, ess_ratio = neural_net.sample_worlds_v2_np(
                    canon=canon,
                    n_samples=n,
                    rng=rng,
                    temperature=temp,
                    extra_rank_bias=bid_bias,
                )
                props_eval = n
                backend_name = "neural_ar_v2_joint"
            elif hasattr(neural_net, "sample_worlds_np"):
                # Autoregressive Joint Sampler (v1.1)
                samples_k0, ess_ratio = neural_net.sample_worlds_np(
                    seq_x=seq_x,
                    static_x=static_x,
                    free_pool=free_pool_np,
                    need0=cyc_need0,
                    n_samples=n,
                    rng=rng,
                    temperature=temp,
                    extra_rank_bias=bid_bias,
                )
                props_eval = n
                backend_name = "neural_ar_joint"
            else:
                if hasattr(neural_net, "predict_delta_logits_v2"):
                    delta_logits = neural_net.predict_delta_logits_v2(canon)
                    ver_tag = "neural_v2_dp"
                else:
                    delta_logits = neural_net.predict_delta_logits(seq_x, static_x)
                    ver_tag = "neural_v1_dp"
                if bid_bias is not None:
                    delta_logits = delta_logits.astype(np.float64) + bid_bias

                sampler_mode = os.environ.get("DOUDIZHU_BELIEF_SAMPLER", "dp").strip().lower()
                if sampler_mode == "sir":
                    # Importance resampling ablation: uniform proposals scored by neural sum_r delta_logits[r, k_r]
                    num_proposals = max(n * 6, 128) if n <= 200 else n * 4
                    buf = list(pool)
                    prop_k0 = np.zeros((num_proposals, 15), dtype=np.int32)
                    lws: list[float] = []
                    scaled = delta_logits * temp
                    for pi in range(num_proposals):
                        rng.shuffle(buf)
                        for c in buf[:cyc_need0]:
                            prop_k0[pi, _CODE_TO_RANK[c]] += 1
                        lw = float(scaled[np.arange(15), prop_k0[pi]].sum())
                        lws.append(lw)
                    chosen_idx, ess_ratio = _systematic_resample_indices(lws, n, rng)
                    samples_k0 = prop_k0[chosen_idx]
                    props_eval = num_proposals
                    backend_name = f"{ver_tag}_sir"
                else:
                    # Default: Exact Backward-DP sampler (100% ESS within model posterior)
                    samples_k0, ess_ratio = exact_dp_sample_np(
                        delta_logits=delta_logits,
                        free_pool=free_pool_np,
                        need0=cyc_need0,
                        n_samples=n,
                        rng=rng,
                        temperature=temp,
                    )
                    props_eval = n
                    backend_name = ver_tag

            worlds = []
            for i_w in range(n):
                k0 = samples_k0[i_w]
                k1 = free_pool_np - k0
                h0 = _counts_row_to_sorted_cards(k0 + lock0_cnt)
                h1 = _counts_row_to_sorted_cards(k1 + lock1_cnt)
                worlds.append({my_pos: list(my_hand), cyc_p0: h0, cyc_p1: h1})

            belief_info = {
                "locked_landlord_cards": locked_landlord,
                "pass_constraints_count": len(pass_constraints),
                "bid_prior_strength": round(bid_prior_strength, 3),
                "effective_sample_acceptance": round(ess_ratio, 4),
                "unseen_count": len(unseen),
                "pool_count": len(pool),
                "proposals_evaluated": props_eval,
                "belief_backend": backend_name,
            }
            return worlds, belief_info

    # Rule-based fallback fast path: no soft constraints.
    if not has_soft_constraints:
        worlds = []
        buf = list(pool)
        for _ in range(n):
            rng.shuffle(buf)
            free0 = buf[:need0]
            free1 = buf[need0:]
            h0 = sorted(free0 + (locked_landlord if p0 == "landlord" else []))
            h1 = sorted(free1 + (locked_landlord if p1 == "landlord" else []))
            worlds.append({my_pos: list(my_hand), p0: h0, p1: h1})

        belief_info = {
            "locked_landlord_cards": locked_landlord,
            "pass_constraints_count": len(pass_constraints),
            "bid_prior_strength": round(bid_prior_strength, 3),
            "effective_sample_acceptance": 1.0,
            "unseen_count": len(unseen),
            "pool_count": len(pool),
            "proposals_evaluated": n,
            "belief_backend": "rule_v0_uniform",
        }
        return worlds, belief_info

    # Oversample proposals and apply Systematic Importance Resampling (SIR).
    num_proposals = max(n * 6, 128) if n <= 200 else n * 4

    proposals: list[tuple[list[int], list[int]]] = []
    log_weights: list[float] = []
    buf = list(pool)

    for _ in range(num_proposals):
        rng.shuffle(buf)
        free0 = buf[:need0]
        free1 = buf[need0:]
        h0 = free0 + locked_landlord if p0 == "landlord" else free0
        h1 = free1 + locked_landlord if p1 == "landlord" else free1
        free_landlord = free0 if p0 == "landlord" else (free1 if p1 == "landlord" else [])

        lw = _score_world_log_weight(
            hands_by_pos={p0: h0, p1: h1},
            free_landlord_cards=free_landlord,
            pass_constraints=pass_constraints,
            bid_prior_strength=bid_prior_strength,
        )
        proposals.append((h0, h1))
        log_weights.append(lw)

    chosen_indices, ess_ratio = _systematic_resample_indices(log_weights, n, rng)

    worlds = []
    for idx in chosen_indices:
        h0, h1 = proposals[idx]
        worlds.append({my_pos: list(my_hand), p0: sorted(h0), p1: sorted(h1)})

    belief_info = {
        "locked_landlord_cards": locked_landlord,
        "pass_constraints_count": len(pass_constraints),
        "bid_prior_strength": round(bid_prior_strength, 3),
        "effective_sample_acceptance": round(ess_ratio, 4),
        "unseen_count": len(unseen),
        "pool_count": len(pool),
        "proposals_evaluated": num_proposals,
    }
    return worlds, belief_info


def _hand_high_card_score(hand: list[int]) -> float:
    """Fast heuristic strength score for conditioning hidden opponent hands on prior bids."""
    s = 0.0
    for c in hand:
        if c == 30:
            s += 1.0
        elif c == 20:
            s += 0.75
        elif c == 17:
            s += 0.55
        elif c == 14:
            s += 0.18
    return s


def sample_bidding_worlds(
    hand17: list[int],
    my_seat: int,
    bid_history: list[dict[str, Any]],
    n: int,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Sample `n` pre-deal bidding worlds for `search_bid`.

    Each returned world dict contains:
        - `"hands17"`: `{0: [...], 1: [...], 2: [...]}` (sorted 17-card hands)
        - `"bottom"`: sorted 3-card landlord bottom (`three_landlord_cards`)

    When `bid_history` contains prior opponent calls/robs/high-bids or passes,
    softly reweights proposals toward consistent opponent hand strengths.
    """
    if n <= 0:
        return []
    if rng is None:
        rng = random.Random()

    my_hand = sorted(hand17)
    if len(my_hand) != 17:
        raise ValueError(f"Expected 17 cards for bidding hand, got {len(my_hand)}.")

    rem_counts = Counter(FULL_DECK)
    for c in my_hand:
        if rem_counts.get(c, 0) <= 0:
            raise ValueError(f"Invalid bidding hand: card {c} exceeds deck count.")
        rem_counts[c] -= 1
    pool: list[int] = []
    for c in sorted(rem_counts):
        pool.extend([c] * rem_counts[c])

    other_seats = [s for s in (0, 1, 2) if s != my_seat]
    s0, s1 = other_seats[0], other_seats[1]

    # Infer soft strength direction (+ for aggressive bid/call/rob, - for pass) per opponent seat.
    seat_bias: dict[int, float] = {s0: 0.0, s1: 0.0}
    seat_aliases = {
        "first": 0, "second": 1, "third": 2,
        "seat_0": 0, "seat_1": 1, "seat_2": 2,
        "p0": 0, "p1": 1, "p2": 2,
        "0": 0, "1": 1, "2": 2,
        0: 0, 1: 1, 2: 2,
    }
    for idx, entry in enumerate(bid_history):
        if not isinstance(entry, dict):
            continue
        raw_seat = entry.get("seat", entry.get("pos", entry.get("position", idx % 3)))
        seat = seat_aliases.get(raw_seat, idx % 3)
        if seat not in seat_bias:
            continue
        raw_act = entry.get("action", entry.get("bid", ""))
        if isinstance(raw_act, (int, float)) and not isinstance(raw_act, bool):
            val = int(raw_act)
            if val == 0:
                seat_bias[seat] -= 0.25
            elif val == 1:
                seat_bias[seat] += 0.15
            elif val == 2:
                seat_bias[seat] += 0.45
            elif val >= 3:
                seat_bias[seat] += 0.80
        elif isinstance(raw_act, str):
            act_s = raw_act.strip().lower()
            if act_s in ("pass", "0"):
                seat_bias[seat] -= 0.25
            elif act_s in ("call", "1"):
                seat_bias[seat] += 0.40
            elif act_s in ("rob", "2"):
                seat_bias[seat] += 0.65
            elif act_s == "3":
                seat_bias[seat] += 0.80

    has_bias = any(abs(v) > 1e-6 for v in seat_bias.values())

    if not has_bias:
        worlds: list[dict[str, Any]] = []
        buf = list(pool)
        for _ in range(n):
            rng.shuffle(buf)
            bottom = sorted(buf[:3])
            h0 = sorted(buf[3:20])
            h1 = sorted(buf[20:37])
            worlds.append(
                {"hands17": {my_seat: list(my_hand), s0: h0, s1: h1}, "bottom": bottom}
            )
        return worlds

    num_proposals = max(n * 4, 64)
    proposals: list[tuple[list[int], list[int], list[int]]] = []
    log_weights: list[float] = []
    buf = list(pool)
    for _ in range(num_proposals):
        rng.shuffle(buf)
        bottom = buf[:3]
        h0 = buf[3:20]
        h1 = buf[20:37]
        lw = (
            seat_bias[s0] * _hand_high_card_score(h0)
            + seat_bias[s1] * _hand_high_card_score(h1)
        )
        proposals.append((bottom, h0, h1))
        log_weights.append(lw)

    chosen_indices, _ = _systematic_resample_indices(log_weights, n, rng)
    worlds = []
    for idx in chosen_indices:
        bottom, h0, h1 = proposals[idx]
        worlds.append(
            {
                "hands17": {my_seat: list(my_hand), s0: sorted(h0), s1: sorted(h1)},
                "bottom": sorted(bottom),
            }
        )
    return worlds
