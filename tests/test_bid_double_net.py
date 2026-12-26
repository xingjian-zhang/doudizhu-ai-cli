"""Unit & integration tests for Classic-Mode Bid17Net & Double20Net."""

from __future__ import annotations

import numpy as np
import pytest

from doudizhu_ai.bid_double_net import (
    encode_bid17_counts,
    encode_double20_counts,
    predict_bid17,
    predict_double20,
    predict_double20_batch,
    _to_counts,
)
from doudizhu_ai.cards import parse_cards
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import _bid_history_log_likelihood, search_bid, search_double
from doudizhu_ai.state import GameState


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return ModelRegistry()


def test_encoders_shapes_and_invariants() -> None:
    monster_17 = parse_cards("BJ RJ 2 2 2 A A A K K K Q Q Q J J 9")
    bottom = parse_cards("2 A K")
    monster_20 = sorted(monster_17 + bottom)

    c17 = _to_counts(monster_17)[np.newaxis]
    r17, g17 = encode_bid17_counts(c17)
    assert r17.shape == (1, 4, 15)
    assert g17.shape == (1, 10)
    assert int(r17.sum()) == 17
    assert g17[0, 4] == 1.0  # rocket present

    c20 = _to_counts(monster_20)[np.newaxis]
    cbot = _to_counts(bottom)[np.newaxis]
    r20, g20 = encode_double20_counts(c20, cbot, np.array([0], dtype=np.int64))
    assert r20.shape == (1, 12, 15)
    assert g20.shape == (1, 15)
    assert int(r20[0, 0:4].sum()) == 20
    assert int(r20[0, 4:8].sum()) == 3
    assert int(r20[0, 8:12].sum()) == 34  # unseen free cards for landlord
    assert g20[0, 0] == 1.0 and g20[0, 1] == 0.0 and g20[0, 2] == 0.0

    # Farmer unseen_free excludes both farmer's 17 cards AND the 3 revealed bottom cards.
    rfm, gfm = encode_double20_counts(c17, cbot, np.array([1], dtype=np.int64))
    assert int(rfm[0, 0:4].sum()) == 17
    assert int(rfm[0, 4:8].sum()) == 3
    assert int(rfm[0, 8:12].sum()) == 34
    assert gfm[0, 1] == 1.0


def test_bid17_and_double20_monotonicity_and_batch_parity(registry: ModelRegistry) -> None:
    assert registry.has_bid_double()
    monster_17 = parse_cards("BJ RJ 2 2 2 A A A K K K Q Q Q J J 9")
    trash_17 = parse_cards("3 3 4 5 5 7 7 8 10 10 J Q Q K 4 8 K")
    bottom = parse_cards("2 A K")

    pm = predict_bid17(registry.load_bid17(), monster_17)
    pt = predict_bid17(registry.load_bid17(), trash_17)
    assert pm["ll_unit_adp"] > pt["ll_unit_adp"] + 1.0
    assert pm["ll_wp"] > 0.80
    assert pt["ll_wp"] < 0.35

    monster_20 = sorted(monster_17 + bottom)
    weak_20 = parse_cards("3 3 4 4 5 7 7 8 8 10 10 J J K K A 3 7 10 K")
    dm = predict_double20(registry.load_double20(), monster_20, bottom, "landlord")
    dw = predict_double20(registry.load_double20(), weak_20, parse_cards("3 7 10"), "landlord")
    assert dm["unit_adp"] > 0.8
    assert dm["win_rate"] > 0.80
    assert dw["unit_adp"] < -0.5
    assert dw["win_rate"] < 0.35

    # Batch vs single parity
    ev_b, wp_b, lm_b = predict_double20_batch(
        registry.load_double20(),
        np.stack([_to_counts(monster_20), _to_counts(weak_20)], axis=0),
        np.stack([_to_counts(bottom), _to_counts(parse_cards("3 7 10"))], axis=0),
        np.array([0, 0], dtype=np.int64),
    )
    assert abs(float(ev_b[0]) - dm["unit_adp"]) < 1e-5
    assert abs(float(wp_b[1]) - dw["win_rate"]) < 1e-5
    assert abs(float(lm_b[0]) - dm["log2_mult"]) < 1e-5


def test_search_bid_classic_fast_and_fallback(registry: ModelRegistry) -> None:
    monster_17 = parse_cards("BJ RJ 2 2 2 A A A K K K Q Q Q J J 9")
    trash_17 = parse_cards("3 3 4 5 5 7 7 8 10 10 J Q Q K 4 8 K")

    # Classic fast path uses Bid17Net
    res_m = search_bid(monster_17, "first", [], "classic", registry, budget_sec=0.0, workers=1)
    assert res_m["strategy_used"] == "bid17_net_fast"
    assert res_m["win_rate_source"] == "bid17_net_est"
    assert res_m["best_action"] == "call"

    res_t = search_bid(trash_17, "first", [], "classic", registry, budget_sec=0.0, workers=1)
    assert res_t["strategy_used"] == "bid17_net_fast"
    assert res_t["best_action"] == "pass"

    # Score mode stays on sl_fast
    res_sc = search_bid(monster_17, "first", [], "score", registry, budget_sec=0.0, workers=1)
    assert res_sc["strategy_used"] == "sl_fast"
    assert res_sc["best_action"] == 3

    # Disabling bid_double_dir cleanly falls back to sl_fast
    reg_off = ModelRegistry(bid_double_dir="off")
    assert not reg_off.has_bid_double()
    res_off = search_bid(monster_17, "first", [], "classic", reg_off, budget_sec=0.0, workers=1)
    assert res_off["strategy_used"] == "sl_fast"


def test_search_double_fast_and_fallback(registry: ModelRegistry) -> None:
    monster_20 = parse_cards("BJ RJ 2 2 2 2 A A A K K K Q Q Q J J J 9 9")
    weak_20 = parse_cards("3 3 4 4 5 7 7 8 8 10 10 J J K K A 3 7 10 K")

    ms = GameState(
        position="landlord",
        hand=monster_20,
        three_landlord_cards=parse_cards("2 A K"),
        cards_left={"landlord": 20, "landlord_down": 17, "landlord_up": 17},
        base_score=1,
    )
    res_m = search_double(ms, registry, budget_sec=0.0, workers=1)
    assert res_m["strategy_used"] == "double20_net_fast"
    assert res_m["best_action"] == "super_double"
    assert res_m["multiplier"] == 4

    ws = GameState(
        position="landlord",
        hand=weak_20,
        three_landlord_cards=parse_cards("3 7 10"),
        cards_left={"landlord": 20, "landlord_down": 17, "landlord_up": 17},
        base_score=1,
    )
    res_w = search_double(ws, registry, budget_sec=0.0, workers=1)
    assert res_w["strategy_used"] == "double20_net_fast"
    assert res_w["best_action"] == "no_double"
    assert res_w["multiplier"] == 1

    # Fallback when disabled
    reg_off = ModelRegistry(bid_double_dir="off")
    res_off = search_double(ms, reg_off, budget_sec=0.0, workers=1)
    assert res_off["strategy_used"] == "fast_heuristic"


def test_bid_history_log_likelihood_monotonicity() -> None:
    # Opponent seat 1 called: strong seat-1 hand must get much higher log-likelihood than weak hand.
    ll_strong = _bid_history_log_likelihood([(1, "call")], my_seat=0, classic_by_seat={1: 0.9, 2: -0.4})
    ll_weak = _bid_history_log_likelihood([(1, "call")], my_seat=0, classic_by_seat={1: -0.9, 2: -0.4})
    assert ll_strong > ll_weak + 2.0

    # Opponent seat 1 called and seat 2 robbed: both strong beats weak robber.
    ll_rob_strong = _bid_history_log_likelihood(
        [(1, "call"), (2, "rob")], my_seat=0, classic_by_seat={1: 0.6, 2: 0.9}
    )
    ll_rob_weak = _bid_history_log_likelihood(
        [(1, "call"), (2, "rob")], my_seat=0, classic_by_seat={1: 0.6, 2: -0.8}
    )
    assert ll_rob_strong > ll_rob_weak + 2.0

    # Own actions must not affect opponent log-likelihood.
    ll_own_only = _bid_history_log_likelihood([(0, "call")], my_seat=0, classic_by_seat={1: -0.9, 2: -0.9})
    assert ll_own_only == 0.0


def test_search_bid_classic_bayesian_mc(registry: ModelRegistry) -> None:
    monster_17 = parse_cards("BJ RJ 2 2 2 A A A K K K Q Q Q J J 9")
    trash_17 = parse_cards("3 3 4 5 5 7 7 8 10 10 J Q Q K 4 8 K")

    # Strong hand facing a caller should rob under Bayesian MC search.
    res_m = search_bid(
        monster_17,
        "second",
        [{"seat": 0, "action": "call"}],
        "classic",
        registry,
        budget_sec=0.3,
        workers=1,
        seed=42,
    )
    assert res_m["strategy_used"] == "mc_bid_rollout"
    assert res_m["best_action"] == "rob"
    assert res_m["stats"]["worlds_evaluated"] >= 128

    # Trash hand facing a caller should pass.
    res_t = search_bid(
        trash_17,
        "second",
        [{"seat": 0, "action": "call"}],
        "classic",
        registry,
        budget_sec=0.3,
        workers=1,
        seed=42,
    )
    assert res_t["strategy_used"] == "mc_bid_rollout"
    assert res_t["best_action"] == "pass"
    assert res_t["stats"]["worlds_evaluated"] >= 128


def test_search_double_prior_respects_existing_multipliers_and_cap(
    registry: ModelRegistry,
) -> None:
    """Double20Net Bayesian prior must scale with existing opponent multipliers and max_multiplier."""
    monster_20 = parse_cards("BJ RJ 2 2 2 2 A A A K K K Q Q Q J J J 9 9")
    st_cap = GameState(
        position="landlord",
        hand=monster_20,
        three_landlord_cards=parse_cards("2 A K"),
        cards_left={"landlord": 20, "landlord_down": 17, "landlord_up": 17},
        base_score=2,
        multipliers={"landlord": 1, "landlord_down": 4, "landlord_up": 4},
        max_multiplier=4,
    )
    res_cap = search_double(st_cap, registry, budget_sec=0.25, workers=1, seed=42)
    by_act = {c["action"]: c["expected_adp"] for c in res_cap["candidates"]}
    # Because opponent multipliers already hit max_multiplier=4, doubling cannot increase EV.
    assert abs(by_act["super_double"] - by_act["no_double"]) < 1e-4
    assert abs(by_act["double"] - by_act["no_double"]) < 1e-4
    assert res_cap["best_action"] == "no_double"


def test_model_registry_explicit_resnet_and_student_off(registry: ModelRegistry) -> None:
    """Explicit resnet_dir must not be silently overridden by weights/resnet_sft; student_dir=off disables student."""
    reg_explicit = ModelRegistry(resnet_dir=registry.resnet_dir)
    assert reg_explicit.resnet_sft_dir is None
    reg_no_stu = ModelRegistry(student_dir="off")
    assert reg_no_stu.student_dir is None
    assert not reg_no_stu.has_student()
