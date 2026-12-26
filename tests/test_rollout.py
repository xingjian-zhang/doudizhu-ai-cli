"""The batched rollout path must reproduce the one-game reference implementation."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from doudizhu_ai import endgame as endgame_mod
from doudizhu_ai import rollout
from doudizhu_ai import search as search_mod
from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.cards import FULL_DECK, legal_actions
from doudizhu_ai.models import ModelRegistry, encode_obs_adp, encode_obs_resnet
from doudizhu_ai.rollout_student import (
    FastRolloutStudent,
    RolloutStudentNet,
    encode_obs_student,
    encode_student_actions_counts,
)
from doudizhu_ai.state import NEXT_POS, POSITIONS, GameState


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return ModelRegistry()


def _play_random(seed: int, plies: int) -> tuple[GameState, dict[str, list[int]]]:
    """A state after exactly `plies` random moves, with a real choice to make, and all hands."""
    while True:
        rng = random.Random(seed)
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        hands = {
            "landlord": sorted(deck[:20]),
            "landlord_down": sorted(deck[20:37]),
            "landlord_up": sorted(deck[37:]),
        }
        seq: list[list] = []
        pos = "landlord"
        while True:
            state = GameState.from_dict({
                "position": pos, "hand": hands[pos], "action_seq": seq,
                "three_landlord_cards": sorted(deck[17:20]),
            })
            actions = legal_actions(state.hand, state.last_move)
            if len(seq) == plies:
                if len(actions) > 2:
                    return state, hands
                break
            move = rng.choice(actions)
            for c in move:
                hands[pos].remove(c)
            seq.append([pos, move])
            if not hands[pos]:
                break
            pos = NEXT_POS[pos]
        seed += 10_000


# Plies chosen so that every seat acts, with short and long (over 15 and 32 moves) histories.
STATES = [(seed, plies) for seed, plies in enumerate((0, 1, 2, 5, 9, 10, 16, 20, 25, 33, 34, 35))]


def _games(state: GameState, hands: dict[str, list[int]]) -> rollout._Games:
    return rollout._Games(
        [hands], [state.three_landlord_cards], state.played_cards, state.action_seq,
        state.last_move, state.last_move_pos, state.bomb_count,
        state.landlord_moves_count, state.peasant_moves_count, max_plies=4,
    )


def _as_set(rows: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(int(v) for v in row) for row in rows}


def test_states_cover_all_seats() -> None:
    assert {_play_random(*s)[0].position for s in STATES} == set(POSITIONS)


@pytest.mark.parametrize("seed,plies", STATES)
def test_encoders_are_bit_exact(seed: int, plies: int) -> None:
    state, hands = _play_random(seed, plies)
    g = _games(state, hands)
    seat, q = rollout.SEATS.index(state.position), np.array([0])
    actions = legal_actions(state.hand, state.last_move)

    z_ref, x_ref = encode_obs_resnet(state, actions)
    z, x = rollout._encode_resnet(g, seat, q)
    np.testing.assert_array_equal(z[0], z_ref[0, 1:])
    np.testing.assert_array_equal(x, x_ref[0])
    moves = np.stack([rollout.to_counts(a) for a in actions])
    np.testing.assert_array_equal(rollout._encode_cards(moves), z_ref[:, 0])

    z_ref, x_ref = encode_obs_adp(state, actions)
    z, x = rollout._encode_adp(g, seat, q)
    np.testing.assert_array_equal(z[0], z_ref[0])
    np.testing.assert_array_equal(x[0], x_ref[0, :-54])

    for use_bot in (False, True):
        r_ref, g_ref, a_ref, _ = encode_obs_student(state, actions, use_bottom=use_bot)
        r_bat, g_bat = rollout._encode_student(g, seat, q, use_bottom=use_bot)
        np.testing.assert_array_equal(r_bat[0], r_ref[0])
        np.testing.assert_array_equal(g_bat[0], g_ref[0])
        moves_s = np.stack([rollout.to_counts(a) for a in actions])
        a_bat = encode_student_actions_counts(
            np.repeat(g.hands[0, seat][np.newaxis], len(actions), axis=0), moves_s
        )
        np.testing.assert_array_equal(a_bat, a_ref)


@pytest.mark.parametrize("position", POSITIONS)
def test_fast_models_match_modules(registry: ModelRegistry, position: str) -> None:
    states = [s for s, _ in (_play_random(*a) for a in STATES) if s.position == position]
    zs, xs, state_zs, owner = [], [], [], []
    with torch.no_grad():
        for i, state in enumerate(states):
            actions = legal_actions(state.hand, state.last_move)
            z, x = map(torch.from_numpy, encode_obs_resnet(state, actions))
            expected = registry.load_resnet()[position](z, x)
            fast_r = registry.fast_resnet(position)
            torch.testing.assert_close(fast_r(z, x), expected, rtol=0, atol=1e-5)
            # Also verify zero-copy Shared-State conv1 + folded Linear1 path is bit-equivalent.
            owner_r = torch.zeros(len(actions), dtype=torch.long)
            torch.testing.assert_close(
                fast_r.call_shared(z[:1, 1:], z[:, 0], owner_r, x[0]),
                expected,
                rtol=0,
                atol=1e-5,
            )
            z, x = map(torch.from_numpy, encode_obs_adp(state, actions))
            zs.append(z)
            xs.append(x)
            state_zs.append(z[:1])
            owner += [i] * len(actions)
        # Several states in one batch, as in rollouts.
        firsts = torch.stack([x[0, :-54] for x in xs])
        expected = registry.load_adp()[position](torch.cat(zs), torch.cat(xs))
        got = registry.fast_adp(position)(
            torch.cat(state_zs), firsts, torch.cat(xs)[:, -54:], torch.tensor(owner)
        )
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-4)


def test_fast_student_matches_module() -> None:
    """FastRolloutStudent must match RolloutStudentNet.eval() across multi-state batches."""
    torch.manual_seed(0)
    model = RolloutStudentNet(c_hid=32, c_out=16, num_blocks=2, s_hid=64, h_dim=32)
    rs, gs, acts, owners = [], [], [], []
    for i, (seed, plies) in enumerate(STATES[:4]):
        state, _ = _play_random(seed, plies)
        actions = legal_actions(state.hand, state.last_move)
        r_i, g_i, a_i, _ = encode_obs_student(state, actions)
        rs.append(torch.from_numpy(r_i))
        gs.append(torch.from_numpy(g_i))
        acts.append(torch.from_numpy(a_i))
        owners.append(torch.full((len(actions),), i, dtype=torch.long))
    r_b, g_b, a_b, o_b = torch.cat(rs), torch.cat(gs), torch.cat(acts), torch.cat(owners)
    model.train()
    _ = model(r_b, g_b, a_b, o_b)
    model.eval()
    fast = FastRolloutStudent(model)
    with torch.no_grad():
        torch.testing.assert_close(fast(r_b, g_b, a_b, o_b), model(r_b, g_b, a_b, o_b), rtol=0, atol=1e-4)


@pytest.mark.parametrize("policy", ["student", "hybrid_student", "hybrid_student_top8"])
def test_batch_matches_reference_student(registry: ModelRegistry, policy: str) -> None:
    """Batched student & hybrid_student_top8 rollouts must match single-game reference."""
    if not registry.has_student():
        pytest.skip("No rollout student weights installed in weights/student/")
    for seed, plies in STATES[::4]:
        _assert_same_outcomes(_play_random(seed, plies)[0], registry, policy)


def test_batch_matches_reference_hybrid_student_top8_with_endgame_leaf(
    registry: ModelRegistry,
) -> None:
    """Batched hybrid_student_top8 + C++ endgame leaf tail must match single-game reference."""
    if not registry.has_student():
        pytest.skip("No rollout student weights installed in weights/student/")
    state, _ = _play_random(STATES[-1][0], STATES[-1][1])
    _assert_same_outcomes(
        state,
        registry,
        "hybrid_student_top8",
        n=4,
        endgame_leaf_max_cards=16,
        endgame_leaf_min_hand=5,
        max_multiplier=32,
    )


def test_batch_moves_match_python_generator() -> None:
    rng = random.Random(0)
    hands, lasts, expected = [], [], []
    for _ in range(300):
        deck = list(FULL_DECK)
        rng.shuffle(deck)
        hand, other = deck[: rng.randint(1, 20)], deck[20:40]
        last = rng.choice([[], rng.choice(legal_actions(other, []))])
        hands.append(rollout.to_counts(hand))
        lasts.append(rollout.to_counts(last))
        expected.append(_as_set(np.stack([rollout.to_counts(a) for a in legal_actions(hand, last)])))
    batch = endgame_mod.generate_legal_moves_batch(np.stack(hands), np.stack(lasts))
    assert batch is not None
    moves, offsets = batch
    for i, want in enumerate(expected):
        rows = moves[offsets[i]:offsets[i + 1]]
        assert _as_set(rows) == want
        assert len(rows) == len(want)


def test_batch_moves_reject_invalid_input() -> None:
    hand = np.zeros((1, 15), dtype=np.int16)
    hand[0, 0] = 5
    with pytest.raises(ValueError):
        endgame_mod.generate_legal_moves_batch(hand, np.zeros((1, 15), dtype=np.int16))


def _assert_same_outcomes(
    state: GameState,
    registry: ModelRegistry,
    policy: str,
    n: int = 4,
    endgame_leaf_max_cards: int = 0,
    endgame_leaf_min_hand: int = 0,
    max_multiplier: int = 0,
) -> None:
    worlds, _ = sample_determinizations(state, n, random.Random(1))
    actions = legal_actions(state.hand, state.last_move)
    candidates = random.Random(2).sample(actions, min(3, len(actions)))
    shared = dict(
        start_pos=state.position, played_cards=state.played_cards, action_seq=state.action_seq,
        last_move=state.last_move, last_move_pos=state.last_move_pos, bomb_count=state.bomb_count,
        landlord_moves_count=state.landlord_moves_count,
        peasant_moves_count=state.peasant_moves_count, registry=registry, rollout_policy=policy,
        endgame_leaf_max_cards=endgame_leaf_max_cards,
        endgame_leaf_min_hand=endgame_leaf_min_hand,
        max_multiplier=max_multiplier,
    )
    games = [(w, a) for w in worlds for a in candidates]
    for firsts in ([a for _, a in games], None):
        got = rollout.simulate_batch(
            worlds=[w for w, _ in games],
            three_landlord_cards=[state.three_landlord_cards] * len(games),
            first_actions=firsts, **shared,
        )
        want = [
            search_mod._simulate_rollout_outcome(
                world=w, three_landlord_cards=state.three_landlord_cards,
                first_action=a if firsts else None, **shared,
            )
            for w, a in games
        ]
        assert got == want


@pytest.mark.parametrize("policy", ["hybrid", "adp", "resnet"])
@pytest.mark.parametrize("seed,plies", STATES[::2])
def test_batch_matches_reference(
    registry: ModelRegistry, seed: int, plies: int, policy: str
) -> None:
    _assert_same_outcomes(_play_random(seed, plies)[0], registry, policy)


def test_batch_matches_reference_without_history(registry: ModelRegistry) -> None:
    """`last_move` given directly, with no action_seq."""
    state, _ = _play_random(1, 1)
    assert state.last_move
    bare = GameState.from_dict({
        "position": state.position, "hand": state.hand, "played_cards": state.played_cards,
        "three_landlord_cards": state.three_landlord_cards,
        "last_move": state.last_move, "last_move_pos": state.last_move_pos,
    })
    assert not bare.action_seq
    _assert_same_outcomes(bare, registry, "adp")


def test_python_move_fallback_matches(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(endgame_mod, "_LIB", None)
    monkeypatch.setattr(endgame_mod, "_candidate_lib_paths", lambda: [])
    monkeypatch.setattr(endgame_mod, "_BATCH_WARNED", False)
    _assert_same_outcomes(_play_random(4, 9)[0], registry, "adp")
    assert sum("batch move generator unavailable" in r.getMessage() for r in caplog.records) == 1


def test_bid_worlds_match_reference(registry: ModelRegistry) -> None:
    """Bidding batches games with different landlords and bottom cards."""
    worlds = []
    for seed in range(6):
        deck = list(FULL_DECK)
        random.Random(seed).shuffle(deck)
        worlds.append({
            "hands17": {i: sorted(deck[i * 17:(i + 1) * 17]) for i in range(3)},
            "bottom": sorted(deck[51:]),
        })
    args = (0, 0.5, [], "score", [0, 1, 2, 3], worlds)
    got = search_mod._eval_bid_world_batch(*args, registry=registry)

    class ReferenceRegistry(ModelRegistry):
        """Not exactly ModelRegistry, so the one-game path is used."""

    assert got == search_mod._eval_bid_world_batch(*args, registry=ReferenceRegistry())
    assert got[1] > len(worlds)


@pytest.mark.parametrize("seed,plies", STATES)
def test_replayed_state_matches_encoders(seed: int, plies: int) -> None:
    """State kept by `play` and `start_turn` encodes the same as one built from the history."""
    state, hands = _play_random(seed, plies)
    dealt = {p: list(cards) for p, cards in hands.items()}
    for p, cards in state.action_seq:
        dealt[p] += cards
    g = rollout._Games(
        [dealt], [state.three_landlord_cards], {}, [], [], None, 0, 0, 0, max_plies=plies + 1
    )
    for i, (p, cards) in enumerate(state.action_seq):
        assert p == rollout.SEATS[i % 3]
        g.play(i % 3, rollout.to_counts(cards)[np.newaxis])
        g.start_turn((i + 1) % 3)

    seat, q = rollout.SEATS.index(state.position), np.array([0])
    np.testing.assert_array_equal(g.last[0], rollout.to_counts(state.last_move))
    assert (g.bombs[0], g.landlord_moves[0], g.peasant_moves[0]) == (
        state.bomb_count, state.landlord_moves_count, state.peasant_moves_count
    )
    actions = legal_actions(state.hand, state.last_move)
    z_ref, x_ref = encode_obs_resnet(state, actions)
    z, x = rollout._encode_resnet(g, seat, q)
    np.testing.assert_array_equal(z[0], z_ref[0, 1:])
    np.testing.assert_array_equal(x, x_ref[0])
    z_ref, x_ref = encode_obs_adp(state, actions)
    z, x = rollout._encode_adp(g, seat, q)
    np.testing.assert_array_equal(z[0], z_ref[0])
    np.testing.assert_array_equal(x[0], x_ref[0, :-54])

    for use_bot in (False, True):
        r_ref, g_ref, a_ref, _ = encode_obs_student(state, actions, use_bottom=use_bot)
        r_bat, g_bat = rollout._encode_student(g, seat, q, use_bottom=use_bot)
        np.testing.assert_array_equal(r_bat[0], r_ref[0])
        np.testing.assert_array_equal(g_bat[0], g_ref[0])
        moves_s = np.stack([rollout.to_counts(a) for a in actions])
        a_bat = encode_student_actions_counts(
            np.repeat(g.hands[0, seat][np.newaxis], len(actions), axis=0), moves_s
        )
        np.testing.assert_array_equal(a_bat, a_ref)


@pytest.mark.parametrize("policy", ["student", "hybrid_student"])
def test_student_batch_matches_reference(registry: ModelRegistry, policy: str) -> None:
    """Distilled Dual-Teacher Rollout Student matches reference single-game rollout bit-for-bit."""
    assert registry.has_student()
    _assert_same_outcomes(_play_random(2, 6)[0], registry, policy, n=3)


def test_resnet_sft_dir_isolation(tmp_path) -> None:
    """`resnet_sft_dir` overrides only present seat checkpoints while keeping `weights/resnet/` immutable."""
    orig = ModelRegistry(resnet_sft_dir="off", student_dir="off")
    m_orig = orig.load_resnet()

    # Real shipped weights/resnet_sft/landlord.ckpt differs from orig landlord while keeping farmers identical.
    cur = ModelRegistry(student_dir="off")
    m_cur = cur.load_resnet()
    assert not torch.equal(m_cur["landlord"].linear4.weight, m_orig["landlord"].linear4.weight)
    assert torch.equal(m_cur["landlord_down"].linear4.weight, m_orig["landlord_down"].linear4.weight)
    assert torch.equal(m_cur["landlord_up"].linear4.weight, m_orig["landlord_up"].linear4.weight)

    # Custom tmp_path override also isolates per seat
    sft_dir = tmp_path / "resnet_sft"
    sft_dir.mkdir()
    sd = {k: v.clone() for k, v in m_orig["landlord"].state_dict().items()}
    sd["linear4.bias"] = sd["linear4.bias"] + 0.123
    torch.save(sd, str(sft_dir / "landlord.ckpt"))

    reg_sft = ModelRegistry(resnet_sft_dir=sft_dir, student_dir="off")
    m_sft = reg_sft.load_resnet()
    assert abs(float((m_sft["landlord"].linear4.bias - m_orig["landlord"].linear4.bias).detach().item()) - 0.123) < 1e-6
    assert torch.equal(m_sft["landlord_down"].linear4.weight, m_orig["landlord_down"].linear4.weight)
    assert torch.equal(m_sft["landlord_up"].linear4.weight, m_orig["landlord_up"].linear4.weight)


def test_simulate_batch_executes_endgame_leaf_batch(registry: ModelRegistry, monkeypatch) -> None:
    """Regression test: `simulate_batch` must invoke batched C++ `solve_endgame_value_batch` on eligible leaves."""
    calls = {"n": 0, "solved": 0}
    orig_fn = endgame_mod.solve_endgame_value_batch

    def _spy(*args, **kwargs):
        calls["n"] += 1
        res = orig_fn(*args, **kwargs)
        if res is not None:
            calls["solved"] += int(res[1].sum())
        return res

    monkeypatch.setattr(endgame_mod, "solve_endgame_value_batch", _spy)
    # 16-card mid-endgame state (min_hand=5, total=16): reaches ply>=3 eligible leaf cleanly.
    world = {
        "landlord": [3, 5, 7, 9, 11, 13],
        "landlord_down": [4, 6, 8, 10, 12],
        "landlord_up": [3, 4, 14, 17, 20],
    }
    played = {"landlord": [5, 6, 7], "landlord_down": [8, 9], "landlord_up": [10, 11]}
    outs = rollout.simulate_batch(
        worlds=[world, world],
        start_pos="landlord",
        three_landlord_cards=[[3, 5, 7], [3, 5, 7]],
        played_cards=played,
        action_seq=[("landlord", [5]), ("landlord_down", [8]), ("landlord_up", [10])],
        last_move=[],
        last_move_pos=None,
        bomb_count=0,
        landlord_moves_count=1,
        peasant_moves_count=2,
        first_actions=[[3], [5]],
        registry=registry,
        rollout_policy="hybrid_student_top8",
        endgame_leaf_max_cards=16,
        endgame_leaf_min_hand=5,
    )
    assert len(outs) == 2
    assert calls["n"] > 0 and calls["solved"] > 0


def test_cpp_student_encoders_bit_exact() -> None:
    """Zero-copy C++ student state & action encoders must match pure NumPy bit-for-bit."""
    from doudizhu_ai.rollout_student import (
        encode_student_actions_counts,
        encode_student_actions_indexed,
        encode_student_state_counts,
    )

    rng = np.random.default_rng(123)
    b = 12
    hand = rng.integers(0, 4, size=(b, 15), dtype=np.int16)
    hand[:, 13:] = rng.integers(0, 2, size=(b, 2))
    played = rng.integers(0, 2, size=(b, 3, 15), dtype=np.int16)
    played[:, :, 13:] = 0
    last = rng.integers(0, 3, size=(b, 15), dtype=np.int16)
    last[:, 13:] = 0
    last_by = rng.integers(0, 2, size=(b, 3, 15), dtype=np.int16)
    last_by[:, :, 13:] = 0
    seq15 = rng.integers(0, 2, size=(b, 15, 15), dtype=np.int16)
    cl = rng.integers(1, 18, size=(b, 3), dtype=np.int16)
    bombs = rng.integers(0, 6, size=(b,), dtype=np.int16)
    bot = rng.integers(0, 2, size=(b, 15), dtype=np.int16)

    for use_bot in (False, True):
        b_arg = bot if use_bot else None
        r_cpp, g_cpp = endgame_mod.encode_student_state_cpp(hand, played, last, last_by, seq15, cl, bombs, bottom=b_arg)
        # Compare against NumPy fallback directly by temporarily shadowing C++ hook:
        orig_fn = endgame_mod.encode_student_state_cpp
        endgame_mod.encode_student_state_cpp = lambda *a, **kw: None  # type: ignore[assignment]
        try:
            r_np, g_np = encode_student_state_counts(hand, played, last, last_by, seq15, cl, bombs, bottom=b_arg)
        finally:
            endgame_mod.encode_student_state_cpp = orig_fn  # type: ignore[assignment]
        np.testing.assert_array_equal(r_cpp, r_np)
        np.testing.assert_array_equal(g_cpp, g_np)

    owner = np.repeat(np.arange(b, dtype=np.int64), 8)
    moves = np.minimum(hand[owner], rng.integers(0, 2, size=(len(owner), 15), dtype=np.int16))
    a_cpp = encode_student_actions_indexed(hand, moves, owner)
    a_np = encode_student_actions_counts(hand[owner], moves)
    np.testing.assert_array_equal(a_cpp, a_np)



