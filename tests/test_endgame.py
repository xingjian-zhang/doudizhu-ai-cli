"""Thorough verification suite for the C++17 Exact Endgame Solver & Python ctypes wrapper."""

from __future__ import annotations

import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


from doudizhu_ai.cards import (
    FULL_DECK,
    is_bomb_or_rocket,
    legal_actions as core_legal_actions,
)
from doudizhu_ai.endgame import (
    EndgameResult,
    generate_legal_moves_cpp,
    is_endgame_eligible,
    solve_perfect_endgame,
)

# Optionally load upstream DouZero repo when present (e.g. dev/CI box) for ground-truth fuzzing;
# falls back cleanly to doudizhu_ai.cards on standalone installs (e.g. MacBook).
_DOUZERO_CANDIDATES = [
    Path(os.environ["DOUZERO_ROOT"]) if os.environ.get("DOUZERO_ROOT") else None,
    Path(__file__).resolve().parents[2] / "doudizhu-poc" / "DouZero",
]
_HAS_DOUZERO = False
for _cand in _DOUZERO_CANDIDATES:
    if _cand is not None and (_cand / "douzero" / "env" / "move_generator.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        _HAS_DOUZERO = True
        break

if _HAS_DOUZERO:
    from douzero.env import move_detector as dz_md
    from douzero.env import move_selector as dz_ms
    from douzero.env.move_generator import MovesGener as DzMovesGener


def _reference_legal_moves(hand: list[int], rival_move: list[int]) -> set[tuple[int, ...]]:
    """Reference legal move set: exact DouZero replica if available, else doudizhu_ai.cards."""
    if not _HAS_DOUZERO:
        return {tuple(sorted(m)) for m in core_legal_actions(hand, rival_move)}

    sorted_hand = sorted(hand)
    sorted_rival = sorted(rival_move)
    mg = DzMovesGener(sorted_hand)
    rival_type = dz_md.get_move_type(sorted_rival)
    t = rival_type["type"]
    rlen = rival_type.get("len", 1)

    if t == dz_md.TYPE_0_PASS:
        moves = mg.gen_moves()
    elif t == dz_md.TYPE_1_SINGLE:
        moves = dz_ms.filter_type_1_single(mg.gen_type_1_single(), sorted_rival)
    elif t == dz_md.TYPE_2_PAIR:
        moves = dz_ms.filter_type_2_pair(mg.gen_type_2_pair(), sorted_rival)
    elif t == dz_md.TYPE_3_TRIPLE:
        moves = dz_ms.filter_type_3_triple(mg.gen_type_3_triple(), sorted_rival)
    elif t == dz_md.TYPE_4_BOMB:
        moves = dz_ms.filter_type_4_bomb(
            mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), sorted_rival
        )
    elif t == dz_md.TYPE_5_KING_BOMB:
        moves = []
    elif t == dz_md.TYPE_6_3_1:
        moves = dz_ms.filter_type_6_3_1(mg.gen_type_6_3_1(), sorted_rival)
    elif t == dz_md.TYPE_7_3_2:
        moves = dz_ms.filter_type_7_3_2(mg.gen_type_7_3_2(), sorted_rival)
    elif t == dz_md.TYPE_8_SERIAL_SINGLE:
        moves = dz_ms.filter_type_8_serial_single(
            mg.gen_type_8_serial_single(repeat_num=rlen), sorted_rival
        )
    elif t == dz_md.TYPE_9_SERIAL_PAIR:
        moves = dz_ms.filter_type_9_serial_pair(
            mg.gen_type_9_serial_pair(repeat_num=rlen), sorted_rival
        )
    elif t == dz_md.TYPE_10_SERIAL_TRIPLE:
        moves = dz_ms.filter_type_10_serial_triple(
            mg.gen_type_10_serial_triple(repeat_num=rlen), sorted_rival
        )
    elif t == dz_md.TYPE_11_SERIAL_3_1:
        moves = dz_ms.filter_type_11_serial_3_1(
            mg.gen_type_11_serial_3_1(repeat_num=rlen), sorted_rival
        )
    elif t == dz_md.TYPE_12_SERIAL_3_2:
        moves = dz_ms.filter_type_12_serial_3_2(
            mg.gen_type_12_serial_3_2(repeat_num=rlen), sorted_rival
        )
    elif t == dz_md.TYPE_13_4_2:
        moves = dz_ms.filter_type_13_4_2(mg.gen_type_13_4_2(), sorted_rival)
    elif t == dz_md.TYPE_14_4_22:
        moves = dz_ms.filter_type_14_4_22(mg.gen_type_14_4_22(), sorted_rival)
    else:
        raise ValueError(f"Unsupported rival move type: {rival_type} for {sorted_rival}")

    if t not in (dz_md.TYPE_0_PASS, dz_md.TYPE_4_BOMB, dz_md.TYPE_5_KING_BOMB):
        moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

    if len(sorted_rival) != 0:
        moves = moves + [[]]

    return {tuple(sorted(m)) for m in moves}


def _bruteforce_minimax(
    hands: dict[str, list[int]],
    pos: str,
    last_move: list[int],
    last_move_pos: str | None,
    bomb_count: int,
    landlord_moves: int,
    peasant_moves: int,
    base_score: int = 1,
    max_multiplier: int = 0,
    score_mode: int = 1,
) -> float:
    """Reference zero-optimization Python minimax for verifying exactness on small hands."""
    next_p = {"landlord": "landlord_down", "landlord_down": "landlord_up", "landlord_up": "landlord"}
    if last_move_pos == pos:
        last_move = []
        last_move_pos = None

    legal = sorted(_reference_legal_moves(hands[pos], last_move))
    is_max = pos == "landlord"
    best = -1e18 if is_max else 1e18

    for act_t in legal:
        act = list(act_t)
        if not act:
            val = _bruteforce_minimax(
                hands, next_p[pos], last_move, last_move_pos,
                bomb_count, landlord_moves, peasant_moves,
                base_score, max_multiplier, score_mode,
            )
        else:
            new_h = list(hands[pos])
            for c in act:
                new_h.remove(c)
            nb = bomb_count + (1 if is_bomb_or_rocket(act) else 0)
            nlm = landlord_moves + (1 if is_max else 0)
            npm = peasant_moves + (0 if is_max else 1)

            if len(new_h) == 0:
                if score_mode == 0:
                    val = 1.0 if is_max else -1.0
                else:
                    sp = 2 if (is_max and npm == 0) or ((not is_max) and nlm <= 1) else 1
                    mult = (2 ** nb) * sp
                    if max_multiplier > 0:
                        mult = min(mult, max_multiplier)
                    val = float(base_score * mult) if is_max else -float(base_score * mult)
            else:
                nh = dict(hands)
                nh[pos] = new_h
                val = _bruteforce_minimax(
                    nh, next_p[pos], act, pos, nb, nlm, npm,
                    base_score, max_multiplier, score_mode,
                )

        if is_max:
            best = max(best, val)
        else:
            best = min(best, val)
    return best


# ---------------------------------------------------------------------------
# 1. Fuzz-verify 100% move-generator equivalence against DouZero (600+ cases)
# ---------------------------------------------------------------------------

def test_move_generator_edge_cases():
    """Explicitly test all 14 move types and subtle DouZero corner cases."""
    cases = [
        # Leading with bombs, rocket, 4+2 (same & diff kickers), 4+22
        ([3, 3, 3, 3, 5, 5, 7, 7, 20, 30], []),
        # Leading with two 4-of-a-kinds (4+22 must require 2 distinct kicker pairs!)
        ([4, 4, 4, 4, 6, 6, 6, 6, 9, 9], []),
        # Straight & pair chain boundary at A (14) and 2 (17) — 2 must NOT join straight!
        ([10, 11, 12, 13, 14, 17, 10, 11, 12, 13, 14, 17], []),
        # Airplane + singles with duplicate kickers and adjacent triple
        ([3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 9, 9, 10], []),
        # Airplane + pairs (distinct pair kickers only)
        ([3, 3, 3, 4, 4, 4, 7, 7, 7, 7, 9, 9], []),
        # Following each move type
        ([3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 17, 17, 20, 30], [3]),
        ([3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 17, 17, 20, 30], [5, 5]),
        ([3, 3, 3, 5, 5, 5, 8, 8, 8, 14, 14, 14], [4, 4, 4]),
        ([3, 3, 3, 5, 5, 5, 8, 8, 8, 14, 14, 14, 20], [4, 4, 4, 17]),
        ([3, 3, 3, 5, 5, 5, 8, 8, 8, 9, 9, 14, 14], [4, 4, 4, 17, 17]),
        ([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17], [3, 4, 5, 6, 7]),
        ([3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9], [3, 3, 4, 4, 5, 5]),
        ([4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7], [3, 3, 3, 4, 4, 4]),
        ([4, 4, 4, 5, 5, 5, 6, 6, 6, 9, 9, 10, 11], [3, 3, 3, 4, 4, 4, 7, 8]),
        ([4, 4, 4, 5, 5, 5, 6, 6, 6, 9, 9, 10, 10, 11, 11], [3, 3, 3, 4, 4, 4, 7, 7, 8, 8]),
        ([5, 5, 5, 5, 6, 6, 7, 8, 9, 9], [4, 4, 4, 4, 3, 3]),
        ([5, 5, 5, 5, 6, 6, 7, 7, 9, 9], [4, 4, 4, 4, 3, 3, 8, 8]),
        # Following 4-bomb: only higher 4-bombs, rocket, pass
        ([3, 3, 3, 3, 7, 7, 7, 7, 17, 17, 17, 17, 20, 30], [7, 7, 7, 7]),
        # Following rocket: ONLY pass!
        ([3, 3, 3, 3, 17, 17, 17, 17], [20, 30]),
        # Following airplane+1 len=3 with triple kicker
        ([3, 3, 3, 4, 4, 4, 5, 5, 5, 9, 9, 9, 10, 11, 12], [3, 3, 3, 4, 4, 4, 5, 5, 5, 8, 8, 8]),
    ]
    for hand, rival in cases:
        cpp_moves = generate_legal_moves_cpp(hand, rival)
        cpp_set = {tuple(m) for m in cpp_moves}
        # Also verify no duplicates returned by C++
        assert len(cpp_moves) == len(cpp_set), f"Duplicate moves in C++ for hand={hand}, rival={rival}"
        ref_set = _reference_legal_moves(hand, rival)
        assert cpp_set == ref_set, (
            f"Mismatch for hand={hand}, rival={rival}:\n"
            f"  only in C++: {cpp_set - ref_set}\n"
            f"  only in ref: {ref_set - cpp_set}"
        )


def test_move_generator_fuzz_600_random_hands():
    """Fuzz-verify 100% set-identical legal moves across 600 random leading & following hands."""
    rng = random.Random(20261226)
    tested_leading = 0
    tested_following = 0

    for i in range(600):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        hand_size = rng.randint(1, 20)
        hand = sorted(deck[:hand_size])

        if i % 3 == 0:
            # Leading freely
            rival = []
            tested_leading += 1
        else:
            # Generate a realistic rival move from the remaining deck
            rival_hand_size = rng.randint(1, 17)
            rival_hand = sorted(deck[hand_size : hand_size + rival_hand_size])
            if _HAS_DOUZERO:
                rival_candidates = DzMovesGener(rival_hand).gen_moves()
                # Filter out rare MovesGener combos that move_detector classifies as TYPE_15_WRONG
                valid_rivals = [
                    sorted(m) for m in rival_candidates
                    if dz_md.get_move_type(sorted(m))["type"] != dz_md.TYPE_15_WRONG
                ]
            else:
                valid_rivals = core_legal_actions(rival_hand, [])
            rival = rng.choice(valid_rivals) if valid_rivals else []
            tested_following += 1

        cpp_moves = generate_legal_moves_cpp(hand, rival)
        cpp_set = {tuple(m) for m in cpp_moves}
        assert len(cpp_moves) == len(cpp_set), f"Duplicate C++ move at iter {i}"
        ref_set = _reference_legal_moves(hand, rival)
        assert cpp_set == ref_set, (
            f"Fuzz mismatch at iter {i} (hand={hand}, rival={rival}):\n"
            f"  only in C++: {cpp_set - ref_set}\n"
            f"  only in ref: {ref_set - cpp_set}"
        )

    assert tested_leading == 200
    assert tested_following == 400


# ---------------------------------------------------------------------------
# 2. Exactness cross-check vs brute-force Python minimax
# ---------------------------------------------------------------------------

def test_exactness_vs_bruteforce_minimax():
    """Cross-check C++ alpha-beta solver against brute-force Python minimax on 25 random 9-12 card positions."""
    rng = random.Random(42)
    positions = ["landlord", "landlord_down", "landlord_up"]

    for trial in range(25):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        n0 = rng.randint(2, 4)
        n1 = rng.randint(2, 4)
        n2 = rng.randint(2, 4)
        hands = {
            "landlord": sorted(deck[:n0]),
            "landlord_down": sorted(deck[n0 : n0 + n1]),
            "landlord_up": sorted(deck[n0 + n1 : n0 + n1 + n2]),
        }
        cur = rng.choice(positions)
        bomb_count = rng.randint(0, 2)
        lm = rng.choice([1, 2])
        pm = rng.choice([0, 1])
        max_mult = rng.choice([0, 4])
        score_mode = rng.choice([0, 1])

        ref_score = _bruteforce_minimax(
            hands, cur, [], None, bomb_count, lm, pm,
            base_score=1, max_multiplier=max_mult, score_mode=score_mode,
        )
        res = solve_perfect_endgame(
            hands=hands,
            current_pos=cur,
            last_move=[],
            last_move_pos=None,
            bomb_count=bomb_count,
            landlord_moves=lm,
            peasant_moves=pm,
            base_score=1,
            max_multiplier=max_mult,
            max_nodes=5_000_000,
            time_limit_ms=5000,
            score_mode=score_mode,
        )
        assert res.solved is True
        assert res.landlord_score == ref_score, (
            f"Trial {trial} mismatch: C++={res.landlord_score}, brute={ref_score}, "
            f"hands={hands}, cur={cur}, mode={score_mode}"
        )


# ---------------------------------------------------------------------------
# 3. Trap & Tactical Endgame Puzzles
# ---------------------------------------------------------------------------

def test_trap_puzzle_retain_lead_control():
    """Greedy small-card-first loses; playing high control cards first wins!

    Landlord leads with [3, 17, 30] (3, 2, RJ).
    Down holds [14, 20] (A, BJ). Up holds [13] (K).
    - If Landlord leads [3]: Down plays [14] (or Up plays [13] -> wins immediately!).
      Even if Landlord beats [14] with [17] and Down plays [20], Landlord plays [30] -> wait:
      if Landlord leads [3], Down passes -> Up plays [13] and WINS IMMEDIATELY (-1)!
    - If Landlord leads [30] (RJ): both must pass, then Landlord leads [17] (2): Down plays [20] (BJ) ->
      Wait! If Down plays [20], Down then plays [14] and wins!
      SO Landlord MUST lead [17] (2) first? Let's trace:
      - Lead [17]: Down plays [20], Landlord plays [30] -> both pass -> Landlord plays [3] -> WINS (+1)!
      - If Down passes [17], Up passes -> Landlord leads [30] -> both pass -> Landlord leads [3] -> WINS (+1)!
    What an awesome trap puzzle:
      - Lead [3] -> LOSES (-1)
      - Lead [30] -> LOSES (-1) (Down saves [20] to beat [17]!)
      - ONLY Lead [17] -> WINS (+1)!
    """
    hands = {
        "landlord": [3, 17, 30],
        "landlord_down": [14, 20],
        "landlord_up": [13],
    }
    res = solve_perfect_endgame(
        hands=hands,
        current_pos="landlord",
        last_move=[],
        last_move_pos=None,
        candidate_actions=[[3], [17], [30]],
    )
    assert res.solved is True
    assert res.best_action == [17]
    assert res.landlord_score == 1.0
    score_by_act = {tuple(a.action): a.landlord_score for a in res.action_scores}
    assert score_by_act[(3,)] == -1.0
    assert score_by_act[(30,)] == -1.0
    assert score_by_act[(17,)] == 1.0


def test_trap_puzzle_peasant_cooperative_pass():
    """Peasant must pass partner's move instead of overtaking and losing lead to Landlord.

    Landlord holds [17, 3] (2, 3).
    Down just played [14] (A) and has [4] left (1 card).
    Up (acting!) holds [20, 5, 6] (BJ, 5, 6).
    - If Up passes: Landlord plays [17] (2), Down passes, Up plays [20] (BJ), Landlord passes ->
      Wait: if Up plays [20] on Landlord's [17], then Up leads [5] -> Landlord plays [3]? No, Landlord has [3] so Landlord passes, Down passes -> Up leads [6] and WINS!
    Let's construct a pure cooperative-pass trap:
    - Down played [13] (K), Down has [14, 14] (pair A) left? Wait, if Down played [13] and has [17] (2) left:
      Landlord holds [14, 4, 4] (A, 4, 4).
      Up holds [17, 5, 6] (2, 5, 6), Down played [13] (K) and holds [3] (1 card).
      Let's make it crisp:
      Down played [14] (A) and holds [3] (1 card).
      Landlord holds [30, 4, 5] (RJ, 4, 5).
      Up holds [20, 6, 7] (BJ, 6, 7).
      - If Up overtakes Down's [14] with [20]: Landlord beats with [30], then Landlord plays [4] ->
        Down can't beat [4] (has [3]), Up plays [6] -> Landlord passes, Down passes -> Up plays [7] and wins.
      Let's make Up overtaking strictly LOSE:
      Down played [17] (2) and holds [3] (1 card).
      Landlord holds [30, 8, 8] (RJ, 8, 8).
      Up holds [20, 6, 7] (BJ, 6, 7).
      - If Up passes on Down's [17]:
        - If Landlord passes: Down leads [3] and WINS immediately (-1)!
        - If Landlord plays [30]: Down passes, Up passes, Landlord plays [8, 8] and WINS (+1)!
      Wait: make Landlord NOT have RJ, instead Landlord has [20, 8, 8] and Up has [30, 6, 7]?
      No: Down played [14] (A), Down has [17] (2).
      Landlord holds [30, 9, 9] (RJ, 9, 9).
      Up holds [20, 5, 6] (BJ, 5, 6).
      Better yet:
      Down played [13] (K) and holds [3] (1 card).
      Landlord holds [14, 14, 17] (A, A, 2).
      Up holds [20, 4, 5] (BJ, 4, 5) — wait:
      - If Up PASSES:
        - Landlord MUST beat [13] with [14] (if Landlord plays [17], Up plays [20], wait if Landlord plays [14], Down passes, Up plays [20], Landlord passes, Down passes, Up plays [4] -> Down passes, Landlord plays [14] -> Down passes, Up passes -> Landlord plays [17] -> wins!).
      Even simpler, 100% transparent cooperative pass puzzle:
      Down just played [17] (2) and has [3] left!
      Landlord holds [20, 9, 9] (BJ, 9, 9).
      Up holds [30, 4, 5] (RJ, 4, 5).
      - If Up PASSES on Down's [17]:
        - If Landlord plays [20]: Down passes, Up plays [30] -> both pass -> wait, Up has [4, 5] and Landlord has [9, 9] (no single >= 4! Oh wait Landlord CAN play single [9]!).
      So give Landlord `[20, 3, 3]` and Up `[30, 4, 5]`? Then Landlord plays single `3` < `4`!
      Let's check:
      Down played [17] (2) and holds [14] (A).
      Landlord holds [20, 3, 3] (BJ, 3, 3).
      Up holds [30, 4, 5] (RJ, 4, 5).
      - If Up OVERTAKES Down's [17] with [30]:
        Landlord passes, Down passes, Up leads [4] -> Landlord passes (3 < 4), Down plays [14] and WINS (-1)!
      Wait, Down still wins! We want overtaking to LOSE:
      Give Down `[3, 3]` (pair 3) and Down just played `[17]` (2)!
      Landlord holds `[4, 4, 20]` (4, 4, BJ).
      Up holds `[30, 5, 6]` (RJ, 5, 6).
      Trace:
      - If Up OVERTAKES Down's `[17]` with `[30]`:
        Both pass -> Up leads `[5]` (or `[6]`) -> Landlord plays `[20]` -> both pass -> Landlord plays `[4, 4]` -> WINS (+1)!
      - If Up PASSES on Down's `[17]`:
        - If Landlord passes: Down plays `[3, 3]` and WINS (-1)!
        - If Landlord plays `[20]`: Down passes -> Up plays `[30]` -> both pass -> Up leads `[5]` -> Landlord CANNOT beat `[5]` (only `[4, 4]` left!) -> Down passes -> Up plays `[6]` and WINS (-1)!
      BINGO!!
      - Passing `[17]` -> Peasants WIN (`-1`)!
      - Playing `[30]` on partner's `[17]` -> Landlord WINS (`+1`)!
    """
    hands = {
        "landlord": [4, 4, 20],
        "landlord_down": [3, 3],
        "landlord_up": [5, 6, 30],
    }
    res = solve_perfect_endgame(
        hands=hands,
        current_pos="landlord_up",
        last_move=[17],
        last_move_pos="landlord_down",
        candidate_actions=[[], [30]],
    )
    assert res.solved is True
    assert res.best_action == []
    assert res.landlord_score == -1.0
    score_by_act = {tuple(a.action): a.landlord_score for a in res.action_scores}
    assert score_by_act[()] == -1.0
    assert score_by_act[(30,)] == 1.0


def test_adp_bomb_beats_instant_nonbomb_win():
    """In ADP mode, Landlord must bomb first (+2) instead of winning in 1 move with 4+2 (+1)!"""
    hands = {
        "landlord": [4, 4, 4, 4, 3, 3],
        "landlord_down": [7, 8],
        "landlord_up": [9, 10],
    }
    # ADP mode: bombing [4,4,4,4] then playing [3,3] scores +2 (1 bomb),
    # whereas playing [3,3,4,4,4,4] in 1 move scores only +1 (0 bombs)!
    res_adp = solve_perfect_endgame(
        hands=hands,
        current_pos="landlord",
        last_move=[],
        last_move_pos=None,
        score_mode=1,
    )
    assert res_adp.solved is True
    assert res_adp.best_action == [4, 4, 4, 4]
    assert res_adp.landlord_score == 2.0

    # WP mode: any win scores +1
    res_wp = solve_perfect_endgame(
        hands=hands,
        current_pos="landlord",
        last_move=[],
        last_move_pos=None,
        score_mode=0,
    )
    assert res_wp.solved is True
    assert res_wp.landlord_score == 1.0


def test_spring_and_antispring_and_max_multiplier():
    """Verify exact Spring (2x), Anti-Spring (2x), and max_multiplier capping."""
    # Spring choice: Landlord has [3, 30] (peasant_moves == 0!).
    # Down has [4, 5], Up has [6, 7].
    # - Lead [30] -> both pass -> lead [3] -> Landlord wins with peasant_moves == 0 -> SPRING (+2)!
    # - Lead [3] -> Down plays [4] (peasant_moves becomes 1!) -> Landlord plays [30] -> wins, NO spring (+1)!
    hands_spring = {
        "landlord": [3, 30],
        "landlord_down": [4, 5],
        "landlord_up": [6, 7],
    }
    res = solve_perfect_endgame(
        hands=hands_spring,
        current_pos="landlord",
        last_move=[],
        last_move_pos=None,
        bomb_count=0,
        landlord_moves=1,
        peasant_moves=0,
        base_score=1,
        candidate_actions=[[3], [30]],
    )
    assert res.solved is True
    assert res.best_action == [30]
    assert res.landlord_score == 2.0
    score_by_act = {tuple(a.action): a.landlord_score for a in res.action_scores}
    assert score_by_act[(30,)] == 2.0
    assert score_by_act[(3,)] == 1.0

    # Anti-Spring: Landlord has moved once (landlord_moves=1), Down wins immediately -> -2!
    hands_anti = {
        "landlord": [3, 4],
        "landlord_down": [14, 14],
        "landlord_up": [5, 6],
    }
    res_anti = solve_perfect_endgame(
        hands=hands_anti,
        current_pos="landlord_down",
        last_move=[10, 10],
        last_move_pos="landlord",
        bomb_count=1,       # 2^1 = 2, plus Anti-Spring 2x -> 4x -> -4
        landlord_moves=1,
        peasant_moves=0,
        base_score=3,       # 3 * 4 = 12 -> -12
    )
    assert res_anti.solved is True
    assert res_anti.best_action == [14, 14]
    assert res_anti.landlord_score == -12.0

    # Same position capped at max_multiplier=2 -> base_score(3) * 2 = -6
    res_cap = solve_perfect_endgame(
        hands=hands_anti,
        current_pos="landlord_down",
        last_move=[10, 10],
        last_move_pos="landlord",
        bomb_count=1,
        landlord_moves=1,
        peasant_moves=0,
        base_score=3,
        max_multiplier=2,
    )
    assert res_cap.solved is True
    assert res_cap.landlord_score == -6.0


# ---------------------------------------------------------------------------
# 4. Budget Enforcement, Thread Safety & Eligibility
# ---------------------------------------------------------------------------

def test_budget_limits_clean_abort():
    """Hard max_nodes and time_limit_ms return cleanly without hanging or crashing."""
    # Deep 27-card position
    hands = {
        "landlord": [3, 4, 5, 6, 7, 9, 10, 11, 14],
        "landlord_down": [3, 4, 6, 7, 8, 9, 12, 13, 17],
        "landlord_up": [5, 8, 10, 11, 12, 13, 14, 17, 20],
    }
    res_nodes = solve_perfect_endgame(
        hands=hands,
        current_pos="landlord",
        last_move=[],
        last_move_pos=None,
        max_nodes=2048,
        time_limit_ms=5000,
    )
    assert isinstance(res_nodes, EndgameResult)
    assert res_nodes.solved is False
    assert res_nodes.nodes_searched <= 4096

    # Full 54-card balanced opening position (no long straights) so 20ms always aborts cleanly.
    deep_hands = {
        "landlord": [3, 3, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 13, 14, 17, 17, 20],
        "landlord_down": [3, 4, 4, 6, 6, 7, 8, 8, 10, 10, 11, 12, 12, 13, 14, 14, 17],
        "landlord_up": [3, 4, 4, 5, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 17, 30],
    }
    t0 = time.perf_counter()
    res_time = solve_perfect_endgame(
        hands=deep_hands,
        current_pos="landlord",
        last_move=[],
        last_move_pos=None,
        max_nodes=500_000_000,
        time_limit_ms=20,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    assert res_time.solved is False
    assert wall_ms < 250.0, f"Time limit 20ms took {wall_ms:.1f}ms"


def test_thread_safety_concurrent_solving():
    """Verify zero global mutable state by solving 24 concurrent puzzles across 4 threads."""
    puzzles = [
        (
            {"landlord": [3, 17, 30], "landlord_down": [14, 20], "landlord_up": [13]},
            "landlord", [], None, [17], 1.0,
        ),
        (
            {"landlord": [4, 4, 4, 4, 3, 3], "landlord_down": [7, 8], "landlord_up": [9, 10]},
            "landlord", [], None, [4, 4, 4, 4], 2.0,
        ),
        (
            {"landlord": [4, 4, 20], "landlord_down": [3, 3], "landlord_up": [5, 6, 30]},
            "landlord_up", [17], "landlord_down", [], -1.0,
        ),
        (
            {
                "landlord": [5, 6, 7, 8, 9, 17],
                "landlord_down": [4, 4, 12, 13, 20],
                "landlord_up": [10, 11, 14, 14, 30],
            },
            "landlord", [], None, None, None,
        ),
    ]

    # Get reference result for puzzle 3
    ref3 = solve_perfect_endgame(puzzles[3][0], puzzles[3][1], puzzles[3][2], puzzles[3][3])
    assert ref3.solved is True

    def _run(idx: int):
        h, pos, lm, lpos, exp_act, exp_sc = puzzles[idx % len(puzzles)]
        res = solve_perfect_endgame(h, pos, lm, lpos, time_limit_ms=2000)
        assert res.solved is True
        if exp_act is not None:
            assert res.best_action == exp_act
            assert res.landlord_score == exp_sc
        else:
            assert res.landlord_score == ref3.landlord_score
        return res.nodes_searched

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, range(24)))
    assert all(n >= 0 for n in results)


def test_endgame_speed_15_to_20_cards():
    """Typical 15-20 card endgames must solve cleanly in < 50 ms on average."""
    rng = random.Random(777)
    times_ms = []
    solved_cnt = 0

    for _ in range(20):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        n0 = rng.randint(5, 7)
        n1 = rng.randint(5, 7)
        n2 = rng.randint(5, 6)
        hands = {
            "landlord": sorted(deck[:n0]),
            "landlord_down": sorted(deck[n0 : n0 + n1]),
            "landlord_up": sorted(deck[n0 + n1 : n0 + n1 + n2]),
        }
        res = solve_perfect_endgame(
            hands=hands,
            current_pos="landlord",
            last_move=[],
            last_move_pos=None,
            max_nodes=5_000_000,
            time_limit_ms=500,
        )
        if res.solved:
            solved_cnt += 1
            times_ms.append(res.elapsed_ms)

    assert solved_cnt >= 18, f"Only {solved_cnt}/20 15-20 card endgames solved within 500ms"
    median_ms = sorted(times_ms)[len(times_ms) // 2]
    assert median_ms < 50.0, f"Median 15-20 card endgame solve time {median_ms:.2f}ms >= 50ms"


def test_airplane_len4_with_triple_kicker_batch_gen():
    """Regression: Airplane(L>=4) with triple/quad single-kickers (e.g. 333444555666+9+JJJ) must not fail rc=-1."""
    import numpy as np
    from doudizhu_ai.endgame import generate_legal_moves_batch

    hand = np.array([[0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 3, 0, 1, 0]], dtype=np.int16)
    last_triple_kicker = np.array([[3, 3, 3, 3, 0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 0]], dtype=np.int16)
    last_quad_kicker = np.array([[3, 3, 3, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0]], dtype=np.int16)

    for last in (last_triple_kicker, last_quad_kicker):
        res = generate_legal_moves_batch(hand, last)
        assert res is not None
        moves, offsets = res
        assert int(offsets[1]) >= 1
        assert int(moves[-1].sum()) == 0  # Pass is always legal


def test_solve_endgame_value_batch_matches_single():
    """Zero-copy C++ solve_endgame_value_batch matches solve_perfect_endgame bit-for-bit."""
    import numpy as np
    from doudizhu_ai.endgame import POS_TO_INT, solve_endgame_value_batch
    from doudizhu_ai.rollout import SEATS, to_counts

    cases = [
        ({"landlord": [3, 17, 30], "landlord_down": [14, 20], "landlord_up": [13]}, [], None, 0, 1, 1),
        ({"landlord": [4, 4, 4, 4, 3, 3], "landlord_down": [7, 8], "landlord_up": [9, 10]}, [], None, 0, 1, 1),
        ({"landlord": [5, 6, 7], "landlord_down": [17, 20], "landlord_up": [14, 30]}, [12], "landlord_up", 1, 2, 2),
    ]
    hands_arr = np.stack([[to_counts(c[0][p]) for p in SEATS] for c in cases])
    lasts_arr = np.stack([to_counts(c[1]) for c in cases])
    lseats = np.array([POS_TO_INT[c[2]] if c[2] else -1 for c in cases], dtype=np.int32)
    bombs = np.array([c[3] for c in cases], dtype=np.int32)
    lmoves = np.array([c[4] for c in cases], dtype=np.int32)
    pmoves = np.array([c[5] for c in cases], dtype=np.int32)

    out = solve_endgame_value_batch(
        hands_arr, lasts_arr, lseats, bombs, lmoves, pmoves,
        current_pos=0, max_multiplier=0, max_nodes=200_000, time_limit_ms=100,
    )
    assert out is not None
    scores, solved = out
    assert solved.all()
    for i, (h, lm, lmp, bc, lmv, pmv) in enumerate(cases):
        ref = solve_perfect_endgame(h, "landlord", lm, lmp, bc, lmv, pmv, base_score=1, max_multiplier=0)
        assert ref.solved
        assert int(scores[i]) == int(round(ref.landlord_score))




def test_is_endgame_eligible():
    assert is_endgame_eligible({"landlord": 8, "landlord_down": 7, "landlord_up": 7}) is True  # sum 22
    assert is_endgame_eligible({"landlord": 12, "landlord_down": 11, "landlord_up": 5}) is True  # min 5, sum 28
    assert is_endgame_eligible({"landlord": 12, "landlord_down": 12, "landlord_up": 5}) is False  # sum 29 > 28
    assert is_endgame_eligible({"landlord": 8, "landlord_down": 8, "landlord_up": 7}) is False  # sum 23, min 7
    assert is_endgame_eligible({}) is False


def test_native_batch_rejects_mismatched_rows_and_narrowing_overflow():
    import numpy as np
    import pytest
    from doudizhu_ai.endgame import generate_legal_moves_batch, solve_endgame_value_batch

    hands = np.zeros((2, 3, 15), dtype=np.int16)
    lasts = np.zeros((2, 15), dtype=np.int16)
    col = np.zeros(2, dtype=np.int32)
    with pytest.raises(ValueError, match="bombs"):
        solve_endgame_value_batch(hands, lasts, col, col[:1], col, col, 0)
    with pytest.raises(ValueError, match="lasts"):
        generate_legal_moves_batch(hands[:, 0], lasts[:, :-1])
    lasts[0, 0] = 256
    with pytest.raises(ValueError, match="lasts"):
        generate_legal_moves_batch(hands[:, 0], lasts)
