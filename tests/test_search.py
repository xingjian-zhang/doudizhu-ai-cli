"""Unit and integration tests for doudizhu_ai.belief and doudizhu_ai.search."""

from __future__ import annotations

from collections import Counter
import random

import pytest

from doudizhu_ai import endgame as endgame_mod
from doudizhu_ai import search as search_mod
from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import FULL_DECK, legal_actions, parse_cards
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.search import (
    search_bid,
    search_double,
    search_play,
    shutdown_worker_pool,
)
from doudizhu_ai.state import GameState, classic_terminal_score


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    reg = ModelRegistry()
    reg.load_resnet()
    reg.load_adp()
    reg.load_bid_sl()
    yield reg
    shutdown_worker_pool()


def _make_midgame_state_farmer_view() -> GameState:
    """Build a realistic valid midgame state from landlord_down's perspective."""
    # Partition 54-card deck cleanly so every card count is exact.
    my_hand = parse_cards("3 4 5 6 7 8 9 10 J Q K A 2")  # 13 cards
    played_landlord = parse_cards("3 3 4 4 5 5 A")  # 7 cards (includes one Ace!)
    played_down = parse_cards("6 6 7 7")  # 4 cards
    played_up = parse_cards("8 8 9 9")  # 4 cards
    # Remaining unseen = 54 - 13 - 15 = 26 cards: landlord has 13, landlord_up has 13.
    # Suppose three_landlord_cards = [14, 14, 30] (two Aces + RJ).
    # Landlord played ONE Ace (14), so Landlord MUST still hold at least ONE 14 and ONE 30!
    three_lc = [14, 14, 30]
    action_seq = [
        ("landlord", parse_cards("3 3 4 4 5 5")),
        ("landlord_down", parse_cards("6 6 7 7")),
        ("landlord_up", parse_cards("8 8 9 9")),
        ("landlord", parse_cards("A")),
        ("landlord_down", []),
        ("landlord_up", []),
    ]
    return GameState(
        position="landlord_down",
        hand=my_hand,
        three_landlord_cards=three_lc,
        played_cards={
            "landlord": played_landlord,
            "landlord_down": played_down,
            "landlord_up": played_up,
        },
        action_seq=action_seq,
        cards_left={"landlord": 13, "landlord_down": 13, "landlord_up": 13},
        last_move=parse_cards("A"),
        last_move_pos="landlord",
        bomb_count=0,
        base_score=1,
        bid_history=[{"pos": "first", "action": 3}],
        landlord_moves_count=2,
        peasant_moves_count=2,
    )


# ---------------------------------------------------------------------------
# 1. Belief & Determinization Sampler Tests
# ---------------------------------------------------------------------------


def test_belief_three_landlord_cards_hard_lock_zero_violations() -> None:
    """Unplayed three_landlord_cards MUST be locked to Landlord in 100/100 samples."""
    state = _make_midgame_state_farmer_view()
    worlds, info = sample_determinizations(state, n=100, rng=random.Random(42))

    assert len(worlds) == 100
    assert info["locked_landlord_cards"] == [14, 30]

    deck_counter = Counter(FULL_DECK)
    played_all = (
        state.played_cards["landlord"]
        + state.played_cards["landlord_down"]
        + state.played_cards["landlord_up"]
    )

    for w in worlds:
        assert len(w["landlord"]) == state.cards_left["landlord"]
        assert len(w["landlord_down"]) == state.cards_left["landlord_down"]
        assert len(w["landlord_up"]) == state.cards_left["landlord_up"]
        assert w["landlord_down"] == sorted(state.hand)

        # Hard lock: Landlord MUST hold >= 1 Ace (14) and >= 1 Red Joker (30).
        l_cnt = Counter(w["landlord"])
        assert l_cnt[14] >= 1, f"Locked Ace leaked out of landlord hand: {w['landlord']}"
        assert l_cnt[30] >= 1, f"Locked RJ leaked out of landlord hand: {w['landlord']}"

        # Full 54-card conservation.
        total = Counter(w["landlord"] + w["landlord_down"] + w["landlord_up"] + played_all)
        assert total == deck_counter


def test_belief_pass_constraints_shift_joker_distribution() -> None:
    """When Landlord passes on a Farmer's single 2, Landlord holds BJ/RJ much less often."""
    # Farmer plays single 2 (17); Landlord passes while down to 6 cards!
    my_hand = parse_cards("3 4 5 6 7 8")  # 6 cards
    # Construct played cards totaling 42 cards leaving 12 unseen (6 landlord, 6 up).
    played_landlord = parse_cards("3 3 3 4 4 4 5 5 5 6 6 6 7 7")  # 14 cards
    played_down = parse_cards("7 8 8 8 9 9 9 9 10 10 2")  # 11 cards
    played_up = parse_cards("10 10 J J J J Q Q Q Q K")  # 11 cards
    # Total known = 6 + 14 + 11 + 11 = 42 -> 12 unseen: K K K A A A A 2 2 2 BJ RJ
    state = GameState(
        position="landlord_down",
        hand=my_hand,
        three_landlord_cards=[],
        played_cards={
            "landlord": played_landlord,
            "landlord_down": played_down,
            "landlord_up": played_up,
        },
        action_seq=[
            ("landlord_down", [17]),
            ("landlord_up", []),
            ("landlord", []),
        ],
        cards_left={"landlord": 6, "landlord_down": 6, "landlord_up": 6},
        last_move=[],
        last_move_pos=None,
        landlord_moves_count=4,
        peasant_moves_count=4,
    )

    worlds, info = sample_determinizations(state, n=200, rng=random.Random(123))
    assert len(worlds) == 200
    assert info["pass_constraints_count"] >= 1
    assert 0.0 < info["effective_sample_acceptance"] < 1.0

    # Under uniform sampling, P(RJ in landlord) = 0.50 and P(BJ in landlord) = 0.50.
    # Under pass-on-2 constraint, Landlord should hold standalone RJ/BJ far less than 50%!
    rj_rate = sum(1 for w in worlds if 30 in w["landlord"]) / len(worlds)
    bj_rate = sum(1 for w in worlds if 20 in w["landlord"]) / len(worlds)
    assert rj_rate < 0.35, f"Expected RJ rate < 0.35 after passing on 2, got {rj_rate:.3f}"
    assert bj_rate < 0.35, f"Expected BJ rate < 0.35 after passing on 2, got {bj_rate:.3f}"


# ---------------------------------------------------------------------------
# 2. search_play Tests (Forced, Fast ResNet, Midgame PIMC, Endgame Exact)
# ---------------------------------------------------------------------------


def test_search_play_forced_single_legal(registry: ModelRegistry) -> None:
    """When only Pass is legal (facing Rocket), return immediately with forced_single_legal."""
    state = _make_midgame_state_farmer_view()
    state.last_move = [20, 30]
    state.last_move_pos = "landlord"

    res = search_play(state, registry, budget_sec=5.0, workers=1, seed=1)
    assert res["strategy_used"] == "forced_single_legal"
    assert res["best_action"]["is_pass"] is True
    assert res["best_action"]["cards"] == []
    assert res["stats"]["simulations_run"] == 0


def test_search_play_budget_zero_uses_base_resnet(registry: ModelRegistry) -> None:
    """budget_sec=0.0 must use pure DouZero_ResNet with 0 rollouts."""
    state = _make_midgame_state_farmer_view()
    res = search_play(state, registry, budget_sec=0.0, top_k=6, workers=1, seed=7)

    assert res["strategy_used"] == "base_resnet"
    assert res["stats"]["simulations_run"] == 0
    assert res["stats"]["worlds_evaluated"] == 0
    assert len(res["candidates"]) >= 1
    legal = legal_actions(state.hand, state.last_move)
    assert res["best_action"]["cards"] in legal


def test_search_play_midgame_pimc_1_5s(registry: ModelRegistry) -> None:
    """Midgame search with budget=1.5s runs PIMC rollouts and returns valid ranked candidates."""
    state = _make_midgame_state_farmer_view()
    res = search_play(
        state, registry, budget_sec=1.5, top_k=5, workers=1, mode="auto", seed=42
    )

    assert res["strategy_used"] == "pimc_rollout"
    assert res["stats"]["simulations_run"] > 0
    assert res["stats"]["worlds_evaluated"] > 0
    assert res["stats"]["belief"]["locked_landlord_cards"] == [14, 30]
    assert len(res["candidates"]) >= 2
    legal = legal_actions(state.hand, state.last_move)
    assert res["best_action"]["cards"] in legal
    for c in res["candidates"]:
        assert c["rollouts"] > 0
        assert 0.0 <= c["search_wp"] <= 1.0


def _make_endgame_state() -> GameState:
    """Clean 12-card endgame (4 cards each, 42 played), landlord to lead."""
    my_hand = parse_cards("3 A 2 RJ")  # 4 cards for landlord!
    # Put 42 cards in played_cards, leaving 8 unseen cards for the two farmers.
    unseen_target = parse_cards("4 5 6 7 8 9 K BJ")  # 8 cards
    rem = Counter(FULL_DECK)
    for c in my_hand + unseen_target:
        rem[c] -= 1
    played_pool: list[int] = []
    for c in sorted(rem):
        played_pool.extend([c] * rem[c])
    assert len(played_pool) == 42

    return GameState(
        position="landlord",
        hand=my_hand,
        three_landlord_cards=[],
        played_cards={
            "landlord": played_pool[:16],
            "landlord_down": played_pool[16:29],
            "landlord_up": played_pool[29:42],
        },
        action_seq=[("landlord", [played_pool[0]]), ("landlord_down", [played_pool[16]])],
        cards_left={"landlord": 4, "landlord_down": 4, "landlord_up": 4},
        last_move=[],
        last_move_pos=None,
        bomb_count=0,
        base_score=1,
        landlord_moves_count=4,
        peasant_moves_count=4,
    )


def test_search_play_endgame_triggers_cpp_exact_solver(registry: ModelRegistry) -> None:
    """An eligible endgame state must invoke the C++ exact solver and return endgame_exact."""
    assert endgame_mod.is_endgame_eligible({"landlord": 4, "landlord_down": 4, "landlord_up": 4})

    state = _make_endgame_state()
    res = search_play(
        state, registry, budget_sec=2.0, top_k=6, workers=4, mode="auto", seed=99
    )
    assert res["strategy_used"] == "endgame_exact"
    assert res["stats"]["worlds_evaluated"] >= 4
    assert res["stats"]["nodes_searched"] > 0
    legal = legal_actions(state.hand, state.last_move)
    assert res["best_action"]["cards"] in legal
    assert res["candidates"][0]["exact_solved"] >= 4


def test_search_play_falls_back_without_endgame_library(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(endgame_mod, "_LIB", None)
    monkeypatch.setattr(endgame_mod, "_candidate_lib_paths", lambda: [])
    monkeypatch.setattr(search_mod, "_ENDGAME_WARNED", False)
    state = _make_endgame_state()

    for _ in range(2):
        res = search_play(state, registry, budget_sec=0.3, workers=1, seed=1)
        assert res["strategy_used"] in ("pimc_rollout", "base_resnet")
        assert res["best_action"]["cards"] in legal_actions(state.hand, state.last_move)

    warnings = [r for r in caplog.records if "endgame solver unavailable" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.parametrize("cap", [None, 1, 6, 8, 100])
@pytest.mark.parametrize("multipliers", [(1, 1, 1), (2, 2, 2), (2, 1, 4)])
@pytest.mark.parametrize("landlord_wins", [True, False])
@pytest.mark.parametrize("spring", [True, False])
def test_endgame_score_matches_classic_terminal_score(
    cap: int | None, multipliers: tuple[int, int, int], landlord_wins: bool, spring: bool
) -> None:
    """Solver scores must agree with the reference scoring, including doubling and the cap."""
    mults = dict(zip(("landlord", "landlord_down", "landlord_up"), multipliers))
    winner = "landlord" if landlord_wins else "landlord_down"
    landlord_moves, peasant_moves = (1, 0) if spring else (3, 2)
    # The winner is on turn, leads freely, and goes out with their only card.
    solved = endgame_mod.solve_perfect_endgame(
        hands={"landlord": [3], "landlord_down": [4], "landlord_up": [5]},
        current_pos=winner,
        last_move=[],
        last_move_pos=None,
        bomb_count=2,
        landlord_moves=landlord_moves,
        peasant_moves=peasant_moves,
        base_score=3,
        max_multiplier=cap,
    )
    expected = classic_terminal_score(
        winner=winner,
        bomb_count=2,
        landlord_moves=landlord_moves + int(landlord_wins),
        peasant_moves=peasant_moves + int(not landlord_wins),
        base_score=3,
        multipliers=mults,
        max_multiplier=cap,
    )
    for pos in mults:
        state = GameState(
            position=pos, hand=[3], base_score=3, multipliers=mults, max_multiplier=cap
        )
        got = search_mod._endgame_landlord_score_to_player_score(solved.landlord_score, state)
        assert got == expected[pos]


def test_search_play_endgame_respects_cap_with_doubling(registry: ModelRegistry) -> None:
    state = _make_endgame_state()
    state.bomb_count = 2
    state.multipliers = {"landlord": 2, "landlord_down": 2, "landlord_up": 2}
    state.max_multiplier = 8

    res = search_play(state, registry, budget_sec=2.0, workers=4, seed=99)

    assert res["strategy_used"] == "endgame_exact"
    # Every outcome is already at the cap: +/-8 per farmer, so +/-16 for the landlord.
    for cand in res["candidates"]:
        assert cand["search_adp"] == pytest.approx(16 * (2 * cand["search_wp"] - 1), abs=0.01)


# ---------------------------------------------------------------------------
# 3. search_bid Tests (Classic & Score modes, Monster vs Trash hand)
# ---------------------------------------------------------------------------


def test_search_bid_classic_monster_and_trash(registry: ModelRegistry) -> None:
    """Classic mode: monstrous hand calls & robs; genuinely weak disconnected hand passes."""
    monster_17 = parse_cards("BJ RJ 2 2 2 A A A K K K Q Q Q J J 9")
    # Disconnected low hand: no 2/joker/A, no bombs/triples, no long straight or pair chain.
    trash_17 = parse_cards("3 3 4 5 5 7 7 8 10 10 J Q Q K 4 8 K")
    assert len(monster_17) == 17
    assert len(trash_17) == 17

    # Monster hand calling first
    res_call = search_bid(
        monster_17, "first", [], "classic", registry, budget_sec=1.2, workers=1, seed=11
    )
    assert res_call["strategy_used"] == "mc_bid_rollout"
    assert res_call["best_action"] == "call"
    assert res_call["stats"]["worlds_evaluated"] > 0

    # Monster hand robbing after seat 0 called
    res_rob = search_bid(
        monster_17,
        "second",
        [{"pos": "first", "action": "call"}],
        "classic",
        registry,
        budget_sec=1.2,
        workers=1,
        seed=12,
    )
    assert res_rob["best_action"] == "rob"

    # Trash hand should pass
    res_trash = search_bid(
        trash_17, "first", [], "classic", registry, budget_sec=1.2, workers=1, seed=13
    )
    assert res_trash["best_action"] == "pass"


def test_search_bid_score_monster_and_trash(registry: ModelRegistry) -> None:
    """Score mode (0/1/2/3): monstrous hand bids 3; genuinely weak hand bids 0."""
    monster_17 = parse_cards("BJ RJ 2 2 2 A A A K K K Q Q Q J J 9")
    trash_17 = parse_cards("3 3 4 5 5 7 7 8 10 10 J Q Q K 4 8 K")

    res_monster = search_bid(
        monster_17, "first", [], "score", registry, budget_sec=1.2, workers=1, seed=21
    )
    assert res_monster["strategy_used"] == "mc_bid_rollout"
    assert res_monster["best_action"] == 3

    res_trash = search_bid(
        trash_17, "first", [], "score", registry, budget_sec=1.2, workers=1, seed=22
    )
    assert res_trash["best_action"] == 0

    # Fast path check
    res_fast = search_bid(
        monster_17, "first", [], "score", registry, budget_sec=0.0, workers=1, seed=23
    )
    assert res_fast["strategy_used"] == "sl_fast"
    assert res_fast["best_action"] == 3


# ---------------------------------------------------------------------------
# 4. search_double Tests (Monstrous vs Weak hand)
# ---------------------------------------------------------------------------


def test_search_double_monster_vs_weak_hand(registry: ModelRegistry) -> None:
    """Monstrous Landlord hand doubles/super-doubles; weak disconnected hand chooses no_double."""
    monster_20 = parse_cards("BJ RJ 2 2 2 2 A A A K K K Q Q Q J J J 9 9")
    # Genuinely awful 20-card Landlord hand: scattered gaps (no 6, no 9, no Q, no 2, no jokers).
    weak_20 = parse_cards("3 3 4 4 5 7 7 8 8 10 10 J J K K A 3 7 10 K")
    assert len(monster_20) == 20
    assert len(weak_20) == 20

    monster_state = GameState(
        position="landlord",
        hand=monster_20,
        three_landlord_cards=parse_cards("2 A K"),
        cards_left={"landlord": 20, "landlord_down": 17, "landlord_up": 17},
        base_score=1,
    )
    res_monster = search_double(
        monster_state, registry, budget_sec=1.5, workers=1, seed=31
    )
    assert res_monster["strategy_used"] == "mc_double_rollout"
    assert res_monster["best_action"] in ("double", "super_double")
    assert res_monster["multiplier"] in (2, 4)
    assert res_monster["stats"]["win_rate"] > 0.70

    weak_state = GameState(
        position="landlord",
        hand=weak_20,
        three_landlord_cards=parse_cards("3 7 10"),
        cards_left={"landlord": 20, "landlord_down": 17, "landlord_up": 17},
        base_score=1,
    )
    res_weak = search_double(
        weak_state, registry, budget_sec=1.5, workers=1, seed=32
    )
    assert res_weak["strategy_used"] == "mc_double_rollout"
    assert res_weak["best_action"] == "no_double"
    assert res_weak["multiplier"] == 1


@pytest.mark.multicore
def test_search_play_multicore_spawn_pool(registry: ModelRegistry) -> None:
    """Verify spawn-based 4-worker persistent pool runs cleanly without PyTorch deadlock."""
    state = _make_midgame_state_farmer_view()
    res = search_play(
        state, registry, budget_sec=3.0, top_k=4, workers=4, mode="auto", seed=77
    )
    assert res["strategy_used"] == "pimc_rollout"
    assert res["stats"]["simulations_run"] >= 16
    assert res["stats"]["worlds_evaluated"] >= 4
    legal = legal_actions(state.hand, state.last_move)
    assert res["best_action"]["cards"] in legal
