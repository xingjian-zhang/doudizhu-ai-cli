"""Comprehensive tests for doudizhu_ai core: cards, state, models, and CLI."""

from __future__ import annotations

import collections
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from doudizhu_ai.cards import (
    FULL_DECK,
    classify_move,
    compute_unseen_cards,
    format_cards,
    format_compact,
    is_bomb_or_rocket,
    legal_actions,
    parse_cards,
)
from doudizhu_ai.models import ModelRegistry, encode_obs_resnet
from doudizhu_ai.state import POSITIONS, GameState, classic_terminal_score

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_BIN = REPO_ROOT / "bin" / "doudizhu-ai"


# ---------------------------------------------------------------------------
# 1. Card Encoding, Parsing, Formatting, and Unseen Cards
# ---------------------------------------------------------------------------

def test_full_deck_composition():
    assert len(FULL_DECK) == 54
    counts = collections.Counter(FULL_DECK)
    for rank in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17):
        assert counts[rank] == 4
    assert counts[20] == 1
    assert counts[30] == 1


def test_parse_and_format_cards():
    assert parse_cards("") == []
    assert parse_cards("pass") == []
    assert parse_cards("PASS") == []
    assert parse_cards([]) == []
    assert parse_cards(None) == []

    assert parse_cards("34567") == [3, 4, 5, 6, 7]
    assert parse_cards("10 J Q K A 2 BJ RJ") == [10, 11, 12, 13, 14, 17, 20, 30]
    assert parse_cards("TJQKA2XD") == [10, 11, 12, 13, 14, 17, 20, 30]
    assert parse_cards("10JQKA2BJRJ") == [10, 11, 12, 13, 14, 17, 20, 30]
    assert parse_cards(["BJ", "3", "A", "10"]) == [3, 10, 14, 20]
    assert parse_cards([30, 17, 3]) == [3, 17, 30]

    codes = [3, 10, 11, 12, 13, 14, 17, 20, 30]
    assert format_cards(codes) == ["3", "10", "J", "Q", "K", "A", "2", "BJ", "RJ"]
    assert format_compact(codes) == "3TJQKA2XD"
    assert parse_cards(format_cards(codes)) == codes
    assert parse_cards(format_compact(codes)) == codes

    with pytest.raises(ValueError):
        parse_cards([2])  # '2' must be code 17, not 2
    with pytest.raises(ValueError):
        parse_cards("34Z")


def test_bomb_and_rocket_detection():
    assert is_bomb_or_rocket([3, 3, 3, 3])
    assert is_bomb_or_rocket([17, 17, 17, 17])
    assert is_bomb_or_rocket([20, 30])
    assert is_bomb_or_rocket([30, 20])
    assert not is_bomb_or_rocket([3, 3, 3, 4])
    assert not is_bomb_or_rocket([17, 17])
    assert not is_bomb_or_rocket([])


def test_compute_unseen_cards():
    hand = parse_cards("33334444555566667777")
    played = {"landlord": parse_cards("8888"), "landlord_down": parse_cards("BJ RJ"), "landlord_up": []}
    unseen = compute_unseen_cards(hand, played)
    assert len(unseen) == 54 - 20 - 4 - 2
    assert 3 not in unseen
    assert 8 not in unseen
    assert 20 not in unseen and 30 not in unseen

    with pytest.raises(ValueError):
        compute_unseen_cards(parse_cards("3333"), {"landlord": parse_cards("3")})


# ---------------------------------------------------------------------------
# 2. Move Classification & 14-Type Classic Legal Move Generation
# ---------------------------------------------------------------------------

def test_classify_all_14_move_types():
    assert classify_move([]) == ("pass", None)
    assert classify_move(parse_cards("A")) == ("single", 14)
    assert classify_move(parse_cards("22")) == ("pair", 17)
    assert classify_move(parse_cards("KKK")) == ("triple", 13)
    assert classify_move(parse_cards("7777")) == ("bomb", 7)
    assert classify_move(parse_cards("BJ RJ")) == ("rocket", None)
    assert classify_move(parse_cards("5553")) == ("triple_single", 5)
    assert classify_move(parse_cards("55533")) == ("triple_pair", 5)
    assert classify_move(parse_cards("789TJ")) == ("straight", 7)
    assert classify_move(parse_cards("334455")) == ("pair_chain", 3)
    assert classify_move(parse_cards("666777")) == ("airplane", 6)
    assert classify_move(parse_cards("66677734")) == ("airplane_single", 6)
    assert classify_move(parse_cards("6667773344")) == ("airplane_pair", 6)
    assert classify_move(parse_cards("888834")) == ("four_two_singles", 8)
    assert classify_move(parse_cards("88883344")) == ("four_two_pairs", 8)
    assert classify_move(parse_cards("34562")) == ("invalid", None)


def test_legal_actions_rules():
    # Straight cannot contain 2
    hand = parse_cards("TJQKA2")
    lead_moves = legal_actions(hand, [])
    assert parse_cards("TJQKA") in lead_moves
    assert parse_cards("JQKA2") not in lead_moves
    assert [] not in lead_moves  # cannot pass when leading

    # Following single: higher singles + bomb + rocket + pass
    hand2 = parse_cards("33335A2BJRJ")
    follow = legal_actions(hand2, parse_cards("K"))
    assert parse_cards("A") in follow
    assert parse_cards("2") in follow
    assert parse_cards("BJ") in follow
    assert parse_cards("RJ") in follow
    assert parse_cards("3333") in follow
    assert parse_cards("BJRJ") in follow
    assert [] in follow
    assert parse_cards("5") not in follow

    # Following bomb: only higher bomb or rocket or pass
    follow_bomb = legal_actions(parse_cards("33339999BJRJ"), parse_cards("5555"))
    assert follow_bomb == [parse_cards("9999"), parse_cards("BJRJ"), []]

    # Following rocket: only pass
    assert legal_actions(parse_cards("2222AAAA"), parse_cards("BJRJ")) == [[]]

    # 4+2 singles and 4+2 pairs
    hand4 = parse_cards("88883344")
    moves_4_2 = legal_actions(hand4, parse_cards("555534"))
    assert parse_cards("888834") in moves_4_2
    assert parse_cards("888833") in moves_4_2
    moves_4_22 = legal_actions(hand4, parse_cards("55553366"))
    assert parse_cards("88883344") in moves_4_22


@pytest.mark.upstream
@pytest.mark.skipif(
    not os.path.isdir(os.getenv("DOUZERO_ROOT", "")),
    reason="Reference DouZero repo not present on this machine",
)
def test_legal_actions_matches_douzero_fuzz():
    """Fuzz-verify 100% set equivalence with DouZero MovesGener/move_selector."""
    dz_root = os.environ["DOUZERO_ROOT"]
    if dz_root not in sys.path:
        sys.path.insert(0, dz_root)
    from douzero.env.game import GameEnv as DzGameEnv

    class RngAgent:
        def __init__(self, r):
            self.r = r
        def act(self, info):
            return self.r.choice(info.legal_actions)

    rng = random.Random(1234)
    checked = 0
    for _ in range(8):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        env = DzGameEnv({p: RngAgent(rng) for p in POSITIONS})
        env.card_play_init({
            "landlord": sorted(deck[:20]),
            "landlord_up": sorted(deck[20:37]),
            "landlord_down": sorted(deck[37:54]),
            "three_landlord_cards": sorted(deck[17:20]),
        })
        while not env.game_over:
            info = env.game_infoset
            ours = {tuple(a) for a in legal_actions(info.player_hand_cards, info.last_move)}
            refs = {tuple(sorted(a)) for a in info.legal_actions}
            assert ours == refs, f"Mismatch on hand={info.player_hand_cards}, rival={info.last_move}"
            checked += 1
            env.step()
    assert checked >= 200


# ---------------------------------------------------------------------------
# 3. GameState & Classic Terminal Scoring
# ---------------------------------------------------------------------------

def test_gamestate_from_dict_auto_derivation():
    # Landlord plays 3333 (bomb), down passes, up passes -> landlord leads freely!
    ll_hand = parse_cards("445566778899TTJJ")  # 16 cards left after playing 3333
    payload = {
        "position": "landlord",
        "hand": ll_hand,
        "three_landlord_cards": "345",
        "action_seq": [
            ["landlord", "3333"],
            ["landlord_down", "pass"],
            ["landlord_up", ""],
        ],
    }
    state = GameState.from_dict(payload)
    assert state.played_cards["landlord"] == [3, 3, 3, 3]
    assert state.cards_left == {"landlord": 16, "landlord_down": 17, "landlord_up": 17}
    assert state.last_move == []
    assert state.last_move_pos is None
    assert state.bomb_count == 1
    assert state.landlord_moves_count == 1
    assert state.peasant_moves_count == 0
    # One '3' was played from three_landlord_cards ('3','4','5'), leaving ['4','5']
    assert state.remaining_three_landlord_cards() == [4, 5]


def test_gamestate_from_dict_validation():
    # Invalid position
    with pytest.raises(ValueError):
        GameState.from_dict({"position": "invalid", "hand": "345"})

    # Deck overflow (5 threes)
    with pytest.raises(ValueError):
        GameState.from_dict({
            "position": "landlord",
            "hand": "3333",
            "played_cards": {"landlord": "3", "landlord_down": "", "landlord_up": ""},
        })

    # cards_left mismatch with hand
    with pytest.raises(ValueError):
        GameState.from_dict({
            "position": "landlord",
            "hand": "345",
            "cards_left": {"landlord": 4, "landlord_down": 17, "landlord_up": 17},
        })


def test_classic_terminal_score():
    # Standard win/loss
    s1 = classic_terminal_score("landlord", bomb_count=0, landlord_moves=5, peasant_moves=4)
    assert s1 == {"landlord": 2.0, "landlord_down": -1.0, "landlord_up": -1.0}
    assert sum(s1.values()) == 0.0

    s2 = classic_terminal_score("peasants", bomb_count=0, landlord_moves=3, peasant_moves=5)
    assert s2 == {"landlord": -2.0, "landlord_down": 1.0, "landlord_up": 1.0}
    assert sum(s2.values()) == 0.0

    # Spring (peasant_moves == 0) + 1 bomb + base_score=3 -> mult = 2 * 2 = 4 -> farmer +/-12, landlord +/-24
    s_spring = classic_terminal_score(
        "landlord", bomb_count=1, landlord_moves=4, peasant_moves=0, base_score=3
    )
    assert s_spring == {"landlord": 24.0, "landlord_down": -12.0, "landlord_up": -12.0}
    assert sum(s_spring.values()) == 0.0

    # Anti-Spring (peasants win & landlord_moves == 1) + asymmetric doubling
    s_anti = classic_terminal_score(
        "landlord_down",
        bomb_count=1,
        landlord_moves=1,
        peasant_moves=5,
        base_score=2,
        multipliers={"landlord": 2, "landlord_down": 4, "landlord_up": 1},
    )
    # common = 2^1 * 2 = 4; down_mult = 4*2*4 = 32 -> 64; up_mult = 4*2*1 = 8 -> 16
    assert s_anti == {"landlord": -80.0, "landlord_down": 64.0, "landlord_up": 16.0}
    assert sum(s_anti.values()) == 0.0

    # Max multiplier cap
    s_cap = classic_terminal_score(
        "landlord",
        bomb_count=4,
        landlord_moves=3,
        peasant_moves=0,
        base_score=1,
        multipliers={"landlord": 2, "landlord_down": 2, "landlord_up": 1},
        max_multiplier=32,
    )
    assert s_cap == {"landlord": 64.0, "landlord_down": -32.0, "landlord_up": -32.0}
    assert sum(s_cap.values()) == 0.0


# ---------------------------------------------------------------------------
# 4. Dual-Model Loader & Inference
# ---------------------------------------------------------------------------

def test_model_registry_inference_and_threads():
    assert torch.get_num_threads() == 1
    reg = ModelRegistry()
    # Local weights directory should exist and be selected by default
    assert reg.resnet_dir == REPO_ROOT / "weights" / "resnet"
    assert reg.adp_dir == REPO_ROOT / "weights" / "adp"
    assert reg.bid_sl_path == REPO_ROOT / "weights" / "sl" / "bid_weights_new.pkl"

    # Opening landlord hand (20 cards)
    deck = list(FULL_DECK)
    random.Random(7).shuffle(deck)
    state = GameState(
        position="landlord",
        hand=sorted(deck[:20]),
        three_landlord_cards=sorted(deck[17:20]),
    )

    res_scores = reg.score_actions_resnet(state)
    adp_scores = reg.score_actions_adp(state)
    assert len(res_scores) > 0
    assert len(res_scores) == len(adp_scores)
    assert all(np.isfinite(sc) for _, sc in res_scores)
    assert all(np.isfinite(sc) for _, sc in adp_scores)

    best_adp = reg.best_action_adp(state)
    expected_best = max(adp_scores, key=lambda p: p[1])[0]
    assert best_adp == expected_best

    # Fast-path with single legal action
    assert reg.best_action_adp(state, actions=[[]]) == []

    # SLModel bidding strength sanity: monster hand >> trash hand
    monster = parse_cards("BJRJ2222AAAAKKKQQJJ")
    trash = parse_cards("345789TJQ3579JQ46")
    assert reg.score_bid_sl(monster) > reg.score_bid_sl(trash)


@pytest.mark.upstream
@pytest.mark.skipif(
    not os.path.isdir(os.getenv("ALPHADOU_ROOT", "")),
    reason="Reference AlphaDou repo not present on this machine",
)
def test_resnet_obs_bit_exact_against_alphadou():
    """Verify encode_obs_resnet matches AlphaDou _get_obs_resnet bit-for-bit."""
    for k in list(sys.modules):
        if k == "douzero" or k.startswith("douzero."):
            del sys.modules[k]
    ad_root = os.environ["ALPHADOU_ROOT"]
    sys.path.insert(0, ad_root)
    try:
        from douzero.env.env_res import _get_obs_resnet
        from douzero.env.game import GameEnv as AlphaGameEnv

        class RngPlayer:
            def __init__(self, r):
                self.r = r
            def act(self, info):
                return self.r.choice(info.legal_actions)

        rng = random.Random(99)
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        orig_three = sorted(deck[51:54])
        env = AlphaGameEnv({
            p: RngPlayer(rng)
            for p in ("first", "second", "third", "landlord", "landlord_down", "landlord_up")
        })
        env.bid_init({
            "first": sorted(deck[:17]),
            "second": sorted(deck[17:34]),
            "third": sorted(deck[34:51]),
            "three_landlord_cards": list(orig_three),
        })
        env.players["first"].act = lambda info: [3]
        env.step()
        assert env.bid_over

        turns = 0
        while not env.game_over:
            info = env.game_infoset
            state = GameState(
                position=info.player_position,
                hand=list(info.player_hand_cards),
                three_landlord_cards=list(orig_three),
                played_cards={p: list(info.played_cards[p]) for p in POSITIONS},
                action_seq=[(p, list(a)) for p, a in info.card_play_action_seq],
                cards_left=dict(info.num_cards_left_dict),
                last_move=list(info.last_move),
                bomb_count=info.bomb_num,
            )
            ref_obs = _get_obs_resnet(info, info.player_position)
            z_b, x_b = encode_obs_resnet(state, info.legal_actions)
            assert np.array_equal(z_b, ref_obs["z_batch"])
            assert np.array_equal(x_b, ref_obs["x_batch"])
            turns += 1
            env.step()
        assert turns > 10
    finally:
        if ad_root in sys.path:
            sys.path.remove(ad_root)


# ---------------------------------------------------------------------------
# 5. CLI & serve-stdio Smoke Tests
# ---------------------------------------------------------------------------

def _run_cli(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI_BIN), *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )


def test_cli_legal_play_bid_double_selfplay():
    # 1. legal
    res = _run_cli("legal", "--json", json.dumps({"hand": "34567", "last_move": ""}))
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["count"] == 6  # 5 singles + 1 straight
    assert any(a["combo_type"] == "straight" for a in data["actions"])

    # 2. play (fast mode, budget 0)
    play_payload = {
        "position": "landlord",
        "hand": "33445566778899TTJJ22",
        "three_landlord_cards": "JJ2",
    }
    res_play = _run_cli("play", "--mode", "fast", "--budget", "0", "--json", json.dumps(play_payload))
    assert res_play.returncode == 0, res_play.stderr
    play_out = json.loads(res_play.stdout)
    assert play_out["strategy_used"] == "base_resnet"
    assert "best_action" in play_out and len(play_out["candidates"]) >= 1

    # 3. bid (classic & score, budget 0)
    monster_hand = "BJRJ2222AAAAKKKQQJJ"
    res_bid_c = _run_cli(
        "bid", "--rule", "classic", "--budget", "0",
        "--json", json.dumps({"hand": monster_hand, "position": "first", "bid_history": []}),
    )
    assert res_bid_c.returncode == 0, res_bid_c.stderr
    bid_c = json.loads(res_bid_c.stdout)
    assert bid_c["best_action"] == "call"

    res_bid_s = _run_cli(
        "bid", "--rule", "score", "--budget", "0",
        "--json", json.dumps({"hand": monster_hand, "position": "first", "bid_history": []}),
    )
    assert res_bid_s.returncode == 0, res_bid_s.stderr
    bid_s = json.loads(res_bid_s.stdout)
    assert bid_s["best_action"] == 3

    # 4. double (budget 0)
    res_dbl = _run_cli("double", "--budget", "0", "--json", json.dumps(play_payload))
    assert res_dbl.returncode == 0, res_dbl.stderr
    dbl_out = json.loads(res_dbl.stdout)
    assert dbl_out["best_action"] in ("no_double", "double", "super_double")

    # 5. selfplay (2 fast games)
    res_sp = _run_cli("selfplay", "--games", "2", "--budget", "0", "--seed", "1")
    assert res_sp.returncode == 0, res_sp.stderr
    sp_out = json.loads(res_sp.stdout)
    assert sp_out["games"] == 2
    assert sp_out["landlord_wins"] + sp_out["farmer_wins"] == 2


def test_cli_serve_stdio():
    requests = [
        {"id": 1, "cmd": "ping", "params": {}},
        {"id": 2, "cmd": "legal", "params": {"hand": "3334", "last_move": ""}},
        {
            "id": 3,
            "cmd": "play",
            "params": {
                "position": "landlord",
                "hand": "33445566778899TTJJ22",
                "three_landlord_cards": "JJ2",
                "mode": "fast",
                "budget": 0,
            },
        },
        {
            "id": 4,
            "cmd": "bid",
            "params": {"hand": "BJRJ2222AAAAKKKQQJJ", "rule": "classic", "budget": 0},
        },
        {"id": 5, "cmd": "unknown_cmd", "params": {}},
        {"id": 6, "cmd": "quit", "params": {}},
    ]
    ndjson_in = "\n".join(json.dumps(r) for r in requests) + "\n"
    res = _run_cli("serve-stdio", stdin_text=ndjson_in)
    assert res.returncode == 0, res.stderr
    lines = [json.loads(line) for line in res.stdout.strip().splitlines()]
    assert len(lines) == 6
    assert lines[0] == {"id": 1, "ok": True, "result": {"status": "pong"}}
    assert lines[1]["ok"] is True and lines[1]["result"]["count"] > 0
    assert lines[2]["ok"] is True and lines[2]["result"]["strategy_used"] == "base_resnet"
    assert lines[3]["ok"] is True and lines[3]["result"]["best_action"] == "call"
    assert lines[4]["ok"] is False and "Unknown cmd" in lines[4]["error"]
    assert lines[5] == {"id": 6, "ok": True, "result": {"status": "bye"}}


def test_farmer_cannot_hold_unplayed_bottom_cards():
    state = dict(position="landlord_down", hand="3456789TJQKA222XD", three_landlord_cards="2DX")
    with pytest.raises(ValueError, match="three_landlord_cards"):
        GameState.from_dict(state)
    # One of the two bottom threes was played. The remaining copy can still be held.
    state.update(hand="333456789TJQKA2XD", three_landlord_cards="334", played_cards={"landlord": "3"})
    with pytest.raises(ValueError, match="three_landlord_cards"):
        GameState.from_dict(state)
    state.update(hand="334456789TJQKA2XD")
    GameState.from_dict(state)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", -1])
def test_invalid_budget(value):
    from doudizhu_ai.state import validate_budget

    with pytest.raises(ValueError, match="budget"):
        validate_budget(value)


def test_malformed_bid_does_not_become_pass():
    from doudizhu_ai.search import _parse_bid_history

    for entry in ({"seat": "frist", "action": "pass"}, {"action": "cal"}):
        with pytest.raises(ValueError):
            _parse_bid_history([entry], "classic")


def test_preload_respects_optional_policies():
    registry = ModelRegistry()
    assert registry._student is registry._bid17 is registry._double20 is None
    registry.preload()
    assert registry._student and registry._bid17 and registry._double20
    disabled = ModelRegistry(student_dir="off", bid_double_dir="off")
    disabled.preload()
    assert disabled._student is disabled._bid17 is disabled._double20 is None
