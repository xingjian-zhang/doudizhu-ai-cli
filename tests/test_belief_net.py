"""Tests for the shipped Neural Belief Network (BeliefNetTransformerV2)."""

from __future__ import annotations

from collections import Counter
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.belief_net import (
    build_features_batch_torch,
    build_features_single_np,
    extract_canonical_state_np,
)
from doudizhu_ai.belief_transformer_v2 import (
    BeliefNetTransformerV2,
    FastBeliefNetTransformerV2,
    build_features_v3_batch_torch,
    build_features_v3_single_np,
)
from doudizhu_ai.cards import FULL_DECK, parse_cards
from doudizhu_ai.state import GameState


def _sample_midgame_state() -> GameState:
    my_hand = parse_cards("3 4 5 6 7 8 9 10 J Q K A 2")
    played_landlord = parse_cards("3 3 4 4 5 5 A")
    played_down = parse_cards("6 6 7 7")
    played_up = parse_cards("8 8 9 9")
    return GameState(
        position="landlord_down",
        hand=my_hand,
        three_landlord_cards=[14, 14, 30],
        played_cards={
            "landlord": played_landlord,
            "landlord_down": played_down,
            "landlord_up": played_up,
        },
        action_seq=[
            ("landlord", parse_cards("3 3 4 4 5 5")),
            ("landlord_down", parse_cards("6 6 7 7")),
            ("landlord_up", parse_cards("8 8 9 9")),
            ("landlord", parse_cards("A")),
            ("landlord_down", []),
            ("landlord_up", []),
        ],
        cards_left={"landlord": 13, "landlord_down": 13, "landlord_up": 13},
        last_move=parse_cards("A"),
        last_move_pos="landlord",
        bid_history=[{"pos": "first", "action": 3}],
    )


def test_feature_builder_single_vs_batch_parity() -> None:
    st = _sample_midgame_state()
    c = extract_canonical_state_np(st)
    sx, stx, fp, n0, n1 = build_features_single_np(
        c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
    )
    seq_t, stat_t, fp_t, n0_t, n1_t = build_features_batch_torch(
        torch.tensor([c["seat"]], dtype=torch.long),
        torch.from_numpy(c["my_hand"][None].astype(np.int64)),
        torch.from_numpy(c["played"][None].astype(np.int64)),
        torch.from_numpy(c["bottom"][None].astype(np.int64)),
        torch.from_numpy(c["seq32"][None].astype(np.int64)),
        torch.from_numpy(c["cards_left"][None].astype(np.int64)),
    )
    assert np.allclose(sx, seq_t[0].numpy(), atol=1e-6)
    assert np.allclose(stx, stat_t[0].numpy(), atol=1e-6)
    assert np.array_equal(fp, fp_t[0].numpy())
    assert n0 == int(n0_t[0]) and n1 == int(n1_t[0])


def _tiny_model() -> BeliefNetTransformerV2:
    return BeliefNetTransformerV2(
        t_ch=16, r_ch=16, n_t_layers=2, n_r_layers=2, hidden=32, n_blocks=1, d_ar=16
    ).eval()


def _v3_features(st: GameState):
    c = extract_canonical_state_np(st)
    return c, build_features_v3_single_np(
        c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
    )


def test_zero_temperature_matches_hypergeometric() -> None:
    """With temperature 0 the learned potentials vanish, leaving the exact hypergeometric prior."""
    st = _sample_midgame_state()
    _, (sx40, rx42, gx, fp, n0, _) = _v3_features(st)
    rng = np.random.default_rng(7)
    cards = np.repeat(np.arange(15), fp)
    rng.shuffle(cards)
    k0 = np.bincount(cards[: int(n0)], minlength=15).astype(np.int64)
    tot = int(fp.sum())
    ana = math.log(math.comb(tot, int(n0))) - sum(
        math.log(math.comb(int(fp[r]), int(k0[r]))) for r in range(15)
    )
    m = _tiny_model()
    with torch.inference_mode():
        out = m.forward_teacher_forced(
            torch.from_numpy(sx40[None]),
            torch.from_numpy(rx42[None]),
            torch.from_numpy(gx[None]),
            torch.from_numpy(fp[None].astype(np.int64)),
            torch.from_numpy(k0[None]),
            torch.tensor([int(n0)], dtype=torch.long),
            temperature=0.0,
        )
    assert abs(float(out[0][0]) - ana) < 1e-4


def test_fast_numpy_export_and_hard_constraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = _sample_midgame_state()
    npz_path = tmp_path / "belief_tf_v2.npz"
    c, (sx40, rx42, gx, _, _, _) = _v3_features(st)
    m = _tiny_model()
    m.export_numpy_weights(npz_path, fp16=False)
    fast = FastBeliefNetTransformerV2(npz_path)
    with torch.inference_mode():
        ctx_t, h0_t, _ = m.encode_state(
            torch.from_numpy(sx40[None]), torch.from_numpy(rx42[None]), torch.from_numpy(gx[None])
        )
    ctx_np, h0_np = fast.encode_state_np(sx40, rx42, gx)
    assert np.allclose(ctx_t[0].numpy(), ctx_np, atol=1e-4)
    assert np.allclose(h0_t[0].numpy(), h0_np, atol=1e-4)

    monkeypatch.setenv("DOUDIZHU_BELIEF_PATH", str(npz_path))
    worlds, info = sample_determinizations(st, n=50, rng=random.Random(99))
    assert len(worlds) == 50
    assert info["locked_landlord_cards"] == [14, 30]
    assert info["belief_backend"] == "neural_transformer_ar"
    _assert_worlds_valid(st, worlds)


def test_stratified_sampling_hard_constraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Optional 2-level stratified AR sampling keeps 100% hard constraints (both kwarg & env)."""
    st = _sample_midgame_state()
    npz_path = tmp_path / "belief_tf_strat.npz"
    _tiny_model().export_numpy_weights(npz_path, fp16=False)
    monkeypatch.setenv("DOUDIZHU_BELIEF_PATH", str(npz_path))
    worlds, info = sample_determinizations(st, n=64, rng=random.Random(123), stratified=True)
    assert len(worlds) == 64
    assert info["belief_backend"] == "neural_transformer_ar"
    _assert_worlds_valid(st, worlds)


def test_v3_feature_builder_single_vs_batch_parity() -> None:
    st = _sample_midgame_state()
    c = extract_canonical_state_np(st)
    sx40, rx42, gx, fp, n0, n1 = build_features_v3_single_np(
        c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
    )
    sx_t, rx_t, gx_t, fp_t, n0_t, n1_t = build_features_v3_batch_torch(
        torch.tensor([c["seat"]], dtype=torch.long),
        torch.from_numpy(c["my_hand"][None].astype(np.int64)),
        torch.from_numpy(c["played"][None].astype(np.int64)),
        torch.from_numpy(c["bottom"][None].astype(np.int64)),
        torch.from_numpy(c["seq32"][None].astype(np.int64)),
        torch.from_numpy(c["cards_left"][None].astype(np.int64)),
    )
    assert np.allclose(sx40, sx_t[0].numpy(), atol=1e-6)
    assert np.allclose(rx42, rx_t[0].numpy(), atol=1e-6)
    assert np.allclose(gx, gx_t[0].numpy(), atol=1e-6)
    assert np.array_equal(fp, fp_t[0].numpy())
    assert n0 == int(n0_t[0]) and n1 == int(n1_t[0])


def test_shipped_belief_weights_all_seats_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise shipped weights/belief/belief_v1.npz across all 3 seats plus rule fallbacks."""
    monkeypatch.delenv("DOUDIZHU_BELIEF_PATH", raising=False)
    for my_pos in ("landlord", "landlord_down", "landlord_up"):
        st = _sample_midgame_state()
        st.position = my_pos
        worlds, info = sample_determinizations(st, n=24, rng=random.Random(7))
        assert len(worlds) == 24
        assert info["belief_backend"] == "neural_transformer_ar"
        _assert_worlds_valid(st, worlds)

    # Explicit DOUDIZHU_BELIEF_PATH=off falls back to rule-based sampler
    monkeypatch.setenv("DOUDIZHU_BELIEF_PATH", "off")
    st_off = _sample_midgame_state()
    worlds_off, info_off = sample_determinizations(st_off, n=16, rng=random.Random(11))
    assert len(worlds_off) == 16
    assert info_off["belief_backend"].startswith("rule_")
    _assert_worlds_valid(st_off, worlds_off)

    # Partial synthetic action_seq (<32 entries missing played cards) with soft constraints
    # falls back cleanly to rule-based sampler even when neural weights are enabled.
    monkeypatch.delenv("DOUDIZHU_BELIEF_PATH", raising=False)
    st_partial = _sample_midgame_state()
    st_partial.action_seq = [("landlord", parse_cards("A")), ("landlord_down", []), ("landlord_up", [])]
    worlds_p, info_p = sample_determinizations(st_partial, n=16, rng=random.Random(13))
    assert len(worlds_p) == 16
    assert info_p["belief_backend"].startswith("rule_")
    _assert_worlds_valid(st_partial, worlds_p)


def test_unsupported_checkpoint_is_rejected(tmp_path: Path) -> None:
    from doudizhu_ai.belief_net import load_fast_belief_net

    bad = tmp_path / "old.npz"
    np.savez(bad, meta_arch=np.array([3]))
    with pytest.raises(ValueError, match="unsupported belief checkpoint"):
        load_fast_belief_net(bad)


def _assert_worlds_valid(st: GameState, worlds) -> None:
    deck_counter = Counter(FULL_DECK)
    played_all = (
        st.played_cards["landlord"] + st.played_cards["landlord_down"] + st.played_cards["landlord_up"]
    )
    for w in worlds:
        assert w[st.position] == sorted(st.hand)
        for p in ("landlord", "landlord_down", "landlord_up"):
            assert len(w[p]) == st.cards_left[p]
        if st.position != "landlord":
            lc = Counter(w["landlord"])
            assert lc[14] >= 1 and lc[30] >= 1
        assert Counter(w["landlord"] + w["landlord_down"] + w["landlord_up"] + played_all) == deck_counter
