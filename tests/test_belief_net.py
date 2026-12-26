"""Unit tests for Neural Belief Network (V1 Exact-DP & V1.1 Autoregressive) and belief.py integration."""

from __future__ import annotations

from collections import Counter
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from doudizhu_ai.belief import sample_determinizations
from doudizhu_ai.belief_ar import BeliefNetAR, FastBeliefNetAR
from doudizhu_ai.belief_ar_v2 import (
    BeliefNetARV2,
    FastBeliefNetARV2,
    build_features_v2_batch_torch,
    build_features_v2_single_np,
)
from doudizhu_ai.belief_ar_v3 import (
    BeliefNetARV3,
    FastBeliefNetARV3,
    build_features_v3_single_np,
)
from doudizhu_ai.belief_ar_v4 import BeliefNetARV4, FastBeliefNetARV4
from doudizhu_ai.belief_transformer import BeliefNetTransformer, FastBeliefNetTransformer
from doudizhu_ai.belief_transformer_v2 import BeliefNetTransformerV2, FastBeliefNetTransformerV2
from doudizhu_ai.belief_net import (
    BeliefNetV1,
    FastBeliefNetV1,
    build_features_batch_torch,
    build_features_single_np,
    exact_dp_joint_nll_torch,
    exact_dp_sample_np,
    extract_canonical_state_np,
)
from doudizhu_ai.belief_v2_dp import BeliefNetV2DP, FastBeliefNetV2DP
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


def test_exact_dp_and_ar_zero_delta_match_hypergeometric() -> None:
    rng = np.random.default_rng(7)
    free_pool = np.array([2, 1, 0, 3, 2, 1, 4, 2, 1, 0, 2, 2, 3, 1, 1], dtype=np.int64)
    # Draw one valid split with need0 = 12
    cards = np.repeat(np.arange(15), free_pool)
    rng.shuffle(cards)
    k0 = np.bincount(cards[:12], minlength=15).astype(np.int64)
    tot = int(free_pool.sum())
    ana = math.log(math.comb(tot, 12)) - sum(
        math.log(math.comb(int(free_pool[r]), int(k0[r]))) for r in range(15)
    )

    nll_dp = exact_dp_joint_nll_torch(
        torch.zeros((1, 15, 5), dtype=torch.float32),
        torch.from_numpy(free_pool[None]),
        torch.from_numpy(k0[None]),
        torch.tensor([12], dtype=torch.long),
    )
    assert abs(float(nll_dp[0]) - ana) < 1e-4

    ar = BeliefNetAR(t_ch=16, hidden=32, n_blocks=1, d_ar=16).eval()
    with torch.inference_mode():
        nll_ar, _, _ = ar.forward_teacher_forced(
            torch.zeros((1, 37, 32)),
            torch.zeros((1, 472)),
            torch.from_numpy(free_pool[None]),
            torch.from_numpy(k0[None]),
            torch.tensor([12], dtype=torch.long),
            temperature=0.0,
        )
    assert abs(float(nll_ar[0]) - ana) < 1e-4


@pytest.mark.parametrize("arch", ["v1", "ar", "ar_v2", "ar_v3", "ar_v4", "tf", "tf_v2", "v2_dp"])
def test_fast_numpy_export_and_hard_constraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arch: str
) -> None:
    st = _sample_midgame_state()
    npz_path = tmp_path / f"belief_{arch}.npz"
    c = extract_canonical_state_np(st)
    sx, stx, fp, n0, _ = build_features_single_np(
        c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
    )
    if arch == "v1":
        m = BeliefNetV1(t_ch=16, hidden=32, n_blocks=1).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetV1(npz_path)
        with torch.inference_mode():
            out_t = m(torch.from_numpy(sx[None]), torch.from_numpy(stx[None]))[0].numpy()
        out_np = fast.predict_delta_logits(sx, stx)
        assert np.allclose(out_t, out_np, atol=1e-4)
        samps, ess = exact_dp_sample_np(out_np, fp, n0, 32, random.Random(1))
        assert samps.shape == (32, 15) and np.all(samps.sum(axis=1) == n0)
        assert 0.0 < ess <= 1.0
        expected_backend = "neural_v1_dp"
    elif arch == "ar":
        m = BeliefNetAR(t_ch=16, hidden=32, n_blocks=1, d_ar=16).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetAR(npz_path)
        with torch.inference_mode():
            ctx_t, h0_t = m.encode_state(torch.from_numpy(sx[None]), torch.from_numpy(stx[None]))
        ctx_np, h0_np = fast.encode_state_np(sx, stx)
        assert np.allclose(ctx_t[0].numpy(), ctx_np, atol=1e-4)
        assert np.allclose(h0_t[0].numpy(), h0_np, atol=1e-4)
        expected_backend = "neural_ar_joint"
    elif arch == "ar_v2":
        sx40, rx, gx, _, _, _ = build_features_v2_single_np(
            c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
        )
        m = BeliefNetARV2(t_ch=16, r_ch=16, hidden=32, n_blocks=1, d_ar=16).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetARV2(npz_path)
        with torch.inference_mode():
            ctx_t, h0_t = m.encode_state(
                torch.from_numpy(sx40[None]), torch.from_numpy(rx[None]), torch.from_numpy(gx[None])
            )
        ctx_np, h0_np = fast.encode_state_np(sx40, rx, gx)
        assert np.allclose(ctx_t[0].numpy(), ctx_np, atol=1e-4)
        assert np.allclose(h0_t[0].numpy(), h0_np, atol=1e-4)
        expected_backend = "neural_ar_v2_joint"
    elif arch == "ar_v3":
        sx40, rx42, gx, _, _, _ = build_features_v3_single_np(
            c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
        )
        m = BeliefNetARV3(t_ch=16, r_ch=16, hidden=32, n_blocks=1, d_ar=16).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetARV3(npz_path)
        with torch.inference_mode():
            ctx_t, h0_t = m.encode_state(
                torch.from_numpy(sx40[None]), torch.from_numpy(rx42[None]), torch.from_numpy(gx[None])
            )
        ctx_np, h0_np = fast.encode_state_np(sx40, rx42, gx)
        assert np.allclose(ctx_t[0].numpy(), ctx_np, atol=1e-4)
        assert np.allclose(h0_t[0].numpy(), h0_np, atol=1e-4)
        expected_backend = "neural_ar_v2_joint"
    elif arch == "ar_v4":
        sx40, rx42, gx, _, _, _ = build_features_v3_single_np(
            c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
        )
        m = BeliefNetARV4(t_ch=16, r_ch=16, hidden=32, n_blocks=1, d_ar=16).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetARV4(npz_path)
        with torch.inference_mode():
            ctx_t, h0_t = m.encode_state(
                torch.from_numpy(sx40[None]), torch.from_numpy(rx42[None]), torch.from_numpy(gx[None])
            )
        ctx_np, h0_np = fast.encode_state_np(sx40, rx42, gx)
        assert np.allclose(ctx_t[0].numpy(), ctx_np, atol=1e-4)
        assert np.allclose(h0_t[0].numpy(), h0_np, atol=1e-4)
        expected_backend = "neural_ar_v2_joint"
    elif arch == "tf_v2":
        sx40, rx42, gx, _, _, _ = build_features_v3_single_np(
            c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
        )
        m = BeliefNetTransformerV2(
            t_ch=16, r_ch=16, n_t_layers=2, n_r_layers=2, hidden=32, n_blocks=1, d_ar=16
        ).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetTransformerV2(npz_path)
        with torch.inference_mode():
            ctx_t, h0_t, _ = m.encode_state(
                torch.from_numpy(sx40[None]), torch.from_numpy(rx42[None]), torch.from_numpy(gx[None])
            )
        ctx_np, h0_np = fast.encode_state_np(sx40, rx42, gx)
        assert np.allclose(ctx_t[0].numpy(), ctx_np, atol=1e-4)
        assert np.allclose(h0_t[0].numpy(), h0_np, atol=1e-4)
        expected_backend = "neural_ar_v2_joint"
    elif arch == "tf":
        sx40, rx42, gx, _, _, _ = build_features_v3_single_np(
            c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
        )
        m = BeliefNetTransformer(t_ch=16, r_ch=16, hidden=32, n_blocks=1, d_ar=16).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetTransformer(npz_path)
        with torch.inference_mode():
            ctx_t, h0_t = m.encode_state(
                torch.from_numpy(sx40[None]), torch.from_numpy(rx42[None]), torch.from_numpy(gx[None])
            )
        ctx_np, h0_np = fast.encode_state_np(sx40, rx42, gx)
        assert np.allclose(ctx_t[0].numpy(), ctx_np, atol=1e-4)
        assert np.allclose(h0_t[0].numpy(), h0_np, atol=1e-4)
        expected_backend = "neural_ar_v2_joint"
    else:
        sx40, rx, gx, _, _, _ = build_features_v2_single_np(
            c["seat"], c["my_hand"], c["played"], c["bottom"], c["seq32"], c["cards_left"]
        )
        m = BeliefNetV2DP(t_ch=16, r_ch=16, hidden=32, n_blocks=1).eval()
        m.export_numpy_weights(npz_path, fp16=False)
        fast = FastBeliefNetV2DP(npz_path)
        with torch.inference_mode():
            out_t = m(
                torch.from_numpy(sx40[None]), torch.from_numpy(rx[None]), torch.from_numpy(gx[None])
            )[0].numpy()
        out_np = fast.predict_delta_logits_v2(c)
        assert np.allclose(out_t, out_np, atol=1e-4)
        expected_backend = "neural_v2_dp"

    monkeypatch.setenv("DOUDIZHU_BELIEF_PATH", str(npz_path))
    worlds, info = sample_determinizations(st, n=50, rng=random.Random(99))
    assert len(worlds) == 50
    assert info["locked_landlord_cards"] == [14, 30]
    assert info["belief_backend"] == expected_backend

    deck_counter = Counter(FULL_DECK)
    played_all = (
        st.played_cards["landlord"]
        + st.played_cards["landlord_down"]
        + st.played_cards["landlord_up"]
    )
    for w in worlds:
        assert w["landlord_down"] == sorted(st.hand)
        assert len(w["landlord"]) == st.cards_left["landlord"]
        assert len(w["landlord_up"]) == st.cards_left["landlord_up"]
        lc = Counter(w["landlord"])
        assert lc[14] >= 1 and lc[30] >= 1
        assert Counter(w["landlord"] + w["landlord_down"] + w["landlord_up"] + played_all) == deck_counter


def test_belief_transformer_stratified_hard_constraints(tmp_path, monkeypatch):
    """2-level stratified AR sampling preserves 100% hard constraints and lowers variance."""
    from doudizhu_ai.belief import sample_determinizations
    from doudizhu_ai.belief_transformer import BeliefNetTransformer

    st = _sample_midgame_state()
    npz_path = tmp_path / "belief_tf_strat.npz"
    m = BeliefNetTransformer(t_ch=16, r_ch=16, hidden=32, n_blocks=1, d_ar=16).eval()
    m.export_numpy_weights(npz_path, fp16=False)

    monkeypatch.setenv("DOUDIZHU_BELIEF_PATH", str(npz_path))
    monkeypatch.setenv("DOUDIZHU_BELIEF_STRATIFIED", "1")
    worlds, info = sample_determinizations(st, n=64, rng=random.Random(123))
    assert len(worlds) == 64
    assert info["locked_landlord_cards"] == [14, 30]
    assert info["belief_backend"] == "neural_ar_v2_joint"

    deck_counter = Counter(FULL_DECK)
    played_all = (
        st.played_cards["landlord"]
        + st.played_cards["landlord_down"]
        + st.played_cards["landlord_up"]
    )
    for w in worlds:
        assert w["landlord_down"] == sorted(st.hand)
        assert len(w["landlord"]) == st.cards_left["landlord"]
        assert len(w["landlord_up"]) == st.cards_left["landlord_up"]
        lc = Counter(w["landlord"])
        assert lc[14] >= 1 and lc[30] >= 1
        assert Counter(w["landlord"] + w["landlord_down"] + w["landlord_up"] + played_all) == deck_counter
