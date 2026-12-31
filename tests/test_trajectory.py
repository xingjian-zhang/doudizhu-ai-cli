"""Tests for interactive trajectory saving, opponent hand reveal, and belief shard export."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from doudizhu_ai.belief_transformer_v2 import (
    BeliefNetTransformerV2,
    build_features_v3_batch_torch,
)
from doudizhu_ai.cards import (
    FULL_DECK,
    classify_move,
    format_cards,
    format_compact,
    legal_actions,
)
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.session import InteractiveSession
from doudizhu_ai.simulation import game_from_deal
from doudizhu_ai.state import POSITIONS, GameState
from doudizhu_ai.trajectory import (
    TRAJECTORY_SCHEMA,
    summarize_belief_prediction,
)
from research.export_belief_trajectories import export_directory
from research.train_belief_tf_v2 import load_shards

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "bin" / "doudizhu-ai"


def _smallest_non_pass(actions: list[list[int]]) -> list[int]:
    non_pass = [a for a in actions if a]
    return sorted(non_pass, key=lambda m: (len(m), m))[0] if non_pass else []


def _scripted_play_fn(
    state: GameState,
    registry: ModelRegistry,
    budget_sec: float = 0.0,
    **kwargs: Any,
) -> dict[str, Any]:
    actions = legal_actions(state.hand, state.last_move)
    chosen = _smallest_non_pass(actions)
    combo, _ = classify_move(chosen)
    return {
        "best_action": {
            "cards": list(chosen),
            "cards_str": format_cards(chosen),
            "compact": format_compact(chosen),
            "combo_type": combo,
            "is_pass": len(chosen) == 0,
        },
        "strategy_used": "mock_traj",
        "candidates": [
            {
                "cards": list(chosen),
                "compact": format_compact(chosen),
                "combo_type": combo,
                "base_score": 0.05,
                "search_adp": 0.4,
                "search_wp": 0.58,
                "rollouts": 8,
                "exact_solved": 0,
            }
        ],
        "stats": {
            "elapsed_ms": 1.0,
            "simulations_run": 8,
            "worlds_evaluated": 4,
            "nodes_searched": 0,
        },
    }


def _simulate_full_deal(seed: int) -> tuple[dict[str, list[int]], list[int], list[tuple[str, list[int]]], str, dict[str, list[int]]]:
    """Generate a valid full 54-card game using the deterministic smallest-move policy."""
    rng = random.Random(seed)
    deck = list(FULL_DECK)
    rng.shuffle(deck)
    initial_hands = {
        "landlord": sorted(deck[:20]),
        "landlord_down": sorted(deck[20:37]),
        "landlord_up": sorted(deck[37:54]),
    }
    bottom = sorted(deck[17:20])
    game = game_from_deal({**initial_hands, "three_landlord_cards": bottom})
    history: list[tuple[str, list[int]]] = []
    winner: str | None = None
    while winner is None:
        pos = game.pos
        st = game.to_state()
        chosen = _smallest_non_pass(legal_actions(st.hand, st.last_move))
        history.append((pos, list(chosen)))
        winner = game.step(chosen)
    remaining = {p: sorted(game.hands[p]) for p in POSITIONS}
    return initial_hands, bottom, history, winner, remaining


def _find_deal_with_winner(want_winner: str) -> tuple[dict[str, list[int]], list[int], list[tuple[str, list[int]]], str, dict[str, list[int]]]:
    for seed in range(1, 200):
        res = _simulate_full_deal(seed)
        if res[3] == want_winner:
            return res
    raise AssertionError(f"Could not find simulated deal with winner={want_winner}")


def _replay_deal_in_session(
    sess: InteractiveSession,
    my_pos: str,
    initial_hands: dict[str, list[int]],
    bottom: list[int],
    history: list[tuple[str, list[int]]],
) -> None:
    pos_short = {"landlord": "landlord", "landlord_down": "down", "landlord_up": "up"}[my_pos]
    out, _ = sess.handle_line(
        f"new {pos_short} {format_compact(initial_hands[my_pos])} {format_compact(bottom)}"
    )
    assert not out[0].startswith("ERR"), out

    # Landlord auto-plays ply 0 on `new landlord ...`
    start_idx = 1 if my_pos == "landlord" else 0
    for idx in range(start_idx, len(history)):
        pos, move = history[idx]
        if pos == my_pos:
            # Already played automatically after previous opponent move.
            continue
        tok = format_compact(move) if move else "pass"
        out, _ = sess.handle_line(tok)
        assert not out[0].startswith("ERR"), f"ply={idx} pos={pos} tok={tok} out={out}"


def test_trajectory_disabled_by_default(tmp_path: Path) -> None:
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        games_dir=None,
        trajectory_dir=None,
        play_fn=_scripted_play_fn,
    )
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert sess.last_saved_trajectory is None
    assert list(tmp_path.iterdir()) == []


def test_opponent_win_auto_infers_full_ground_truth(tmp_path: Path) -> None:
    initial_hands, bottom, history, winner, remaining = _find_deal_with_winner("landlord")
    assert winner == "landlord"
    assert remaining["landlord"] == []

    traj_dir = tmp_path / "trajectories"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        games_dir=None,
        trajectory_dir=traj_dir,
        belief_summary_samples=32,
        source="real",
        seed=7,
        play_fn=_scripted_play_fn,
    )
    _replay_deal_in_session(sess, "landlord_down", initial_hands, bottom, history)
    sess.handle_line("result -4")

    files = list(traj_dir.glob("*.json"))
    assert len(files) == 1
    assert "_loss_gt.json" in files[0].name
    rec = json.loads(files[0].read_text(encoding="utf-8"))

    assert rec["schema"] == TRAJECTORY_SCHEMA
    assert rec["source"] == "real"
    assert rec["position"] == "landlord_down"
    assert rec["outcome"]["game_over"] is True
    assert rec["outcome"]["we_won"] is False
    assert rec["table_result"] == {"score": -4.0, "note": ""}
    assert rec["reveal_source"] == "auto_opponent_win"
    assert rec["ground_truth_complete"] is True
    assert rec["initial_hands"] == initial_hands
    assert rec["revealed_remaining"] == remaining
    assert len(rec["steps"]) == len(history)

    # First ply has exact initial hands; my turns have neural belief summaries.
    assert rec["steps"][0]["ground_truth_hands"] == initial_hands
    my_steps = [s for s in rec["steps"] if s["actor"] == "landlord_down"]
    assert my_steps
    for s in my_steps:
        assert s["observation"] is not None
        assert s["belief"] is not None
        assert s["belief"]["backend"] in ("neural_transformer_ar", "deterministic")
        assert abs(sum(s["belief"]["opp0_expected_counts"]) - s["observation"]["cards_left"][s["belief"]["opp0_pos"]]) < 1e-2
        assert abs(sum(s["belief"]["opp1_expected_counts"]) - s["observation"]["cards_left"][s["belief"]["opp1_pos"]]) < 1e-2
    assert rec["steps"][-1]["done"] is True
    assert rec["steps"][-1]["my_reward"] < 0


def test_player_win_manual_reveal_and_undo(tmp_path: Path) -> None:
    initial_hands, bottom, history, winner, remaining = _find_deal_with_winner("landlord")
    assert remaining["landlord"] == []
    assert remaining["landlord_down"] and remaining["landlord_up"]

    traj_dir = tmp_path / "trajectories"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        games_dir=None,
        trajectory_dir=traj_dir,
        belief_summary_samples=16,
        source="real",
        seed=11,
        play_fn=_scripted_play_fn,
    )
    _replay_deal_in_session(sess, "landlord", initial_hands, bottom, history)

    # Before reveal: game over, win, but opponents' leftover hands unknown.
    files = list(traj_dir.glob("*.json"))
    assert len(files) == 1
    assert "_win.json" in files[0].name
    rec_before = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec_before["ground_truth_complete"] is False
    assert rec_before["revealed_remaining"] is None

    # Reveal only `down`'s remaining cards -> `up` is auto-inferred and full deal verified.
    out, _ = sess.handle_line(f"reveal down {format_compact(remaining['landlord_down'])}")
    assert out[0].startswith("OK reveal |")
    assert "full deal verified" in out[0]

    files = list(traj_dir.glob("*.json"))
    assert len(files) == 1
    assert "_win_gt.json" in files[0].name
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["ground_truth_complete"] is True
    assert rec["reveal_source"] == "manual_reveal"
    assert rec["revealed_remaining"] == remaining
    assert rec["initial_hands"] == initial_hands

    # Both opponents supplied explicitly also works.
    out2, _ = sess.handle_line(
        f"reveal d={format_compact(remaining['landlord_down'])} u={format_compact(remaining['landlord_up'])}"
    )
    assert out2[0].startswith("OK reveal |")
    assert "full deal verified" in out2[0]

    # `reveal clear` removes ground truth; `undo` restores it.
    out_clr, _ = sess.handle_line("reveal clear")
    assert out_clr == ["OK reveal cleared"]
    rec_clr = json.loads(list(traj_dir.glob("*.json"))[0].read_text(encoding="utf-8"))
    assert rec_clr["ground_truth_complete"] is False

    sess.handle_line("undo")
    rec_restored = json.loads(list(traj_dir.glob("*.json"))[0].read_text(encoding="utf-8"))
    assert rec_restored["ground_truth_complete"] is True
    assert rec_restored["initial_hands"] == initial_hands


def test_reveal_validation_is_atomic(tmp_path: Path) -> None:
    initial_hands, bottom, history, _, remaining = _find_deal_with_winner("landlord")
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=tmp_path / "traj",
        play_fn=_scripted_play_fn,
    )
    _replay_deal_in_session(sess, "landlord", initial_hands, bottom, history)
    snap_before = sess._state

    # 1) Cannot reveal own seat
    assert sess.handle_line("reveal landlord 0")[0][0].startswith("ERR")
    # 2) Wrong card count
    assert sess.handle_line("reveal down 3")[0][0].startswith("ERR")
    # 3) Missing arguments / bad syntax
    assert sess.handle_line("reveal")[0][0].startswith("ERR")
    assert sess.handle_line("reveal d=3 d=4")[0][0].startswith("ERR")
    # 4) Two opponents whose union mismatches unseen cards (swap one card out)
    bad_down = list(remaining["landlord_down"])
    bad_down[0] = 30 if bad_down[0] != 30 else 3
    assert sess.handle_line(
        f"reveal d={format_compact(bad_down)} u={format_compact(remaining['landlord_up'])}"
    )[0][0].startswith("ERR")

    # State untouched by all rejected reveal attempts
    assert sess._state is snap_before
    assert sess._state is not None
    assert sess._state.revealed_remaining is None

    # 5) Locked landlord bottom card violation when farmer reveals landlord
    sess_f = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        play_fn=_scripted_play_fn,
    )
    # Farmer up holds 17 cards; bottom is X D 2 (all unseen, locked to landlord).
    sess_f.handle_line("new up 33445566778899TTJ XD2")
    # Try revealing landlord with 20 non-joker cards (missing X and D from bottom!)
    unseen_no_jokers = "33445566778899TTJJJQ"
    out = sess_f.handle_line(f"reveal landlord {unseen_no_jokers}")[0]
    assert out[0].startswith("ERR")
    assert "bottom" in out[0].lower() or "not available" in out[0].lower()


def test_summarize_belief_prediction_neural_and_deterministic() -> None:
    # Mid-game state: both opponents have cards left -> neural transformer
    st = GameState.from_dict(
        {
            "position": "landlord",
            "hand": "33445566778899TTJJ22",
            "three_landlord_cards": "JJ2",
            "action_seq": [],
        }
    )
    summary = summarize_belief_prediction(st, n_samples=32, seed=42)
    assert summary is not None
    assert summary["backend"] == "neural_transformer_ar"
    assert summary["opp0_pos"] == "landlord_down"
    assert summary["opp1_pos"] == "landlord_up"
    assert len(summary["opp0_expected_counts"]) == 15
    assert abs(sum(summary["opp0_expected_counts"]) - 17.0) < 1e-2
    assert abs(sum(summary["opp1_expected_counts"]) - 17.0) < 1e-2
    for r in range(15):
        assert abs(
            summary["opp0_expected_counts"][r]
            + summary["opp1_expected_counts"][r]
            - summary["free_pool"][r]
        ) < 1e-2
    assert 0.0 <= summary["opp0_rj_prob"] <= 1.0
    assert 0.0 <= summary["opp0_rocket_prob"] <= 1.0

    # Deterministic split: landlord has only locked bottom cards left (need0 == 0)
    st_det = GameState.from_dict(
        {
            "position": "landlord_up",
            "hand": "345",
            "three_landlord_cards": "XD2",
            "played_cards": {
                "landlord": "33344455566667777",
                "landlord_down": "88889999TTTTJJJJ2",
                "landlord_up": "QQQQKKKKAAAA22",
            },
            "cards_left": {"landlord": 3, "landlord_down": 0, "landlord_up": 3},
        }
    )
    det_summary = summarize_belief_prediction(st_det, n_samples=16, seed=0)
    assert det_summary is not None
    assert det_summary["backend"] == "deterministic"
    assert det_summary["need0"] == 0
    assert det_summary["opp0_rocket_prob"] == 1.0


def test_export_belief_trajectories_trains_with_belief_transformer(tmp_path: Path) -> None:
    traj_dir = tmp_path / "trajectories"
    out_dir = tmp_path / "shards"
    rl_meta_path = tmp_path / "rl_meta.npz"

    # Game 1: opponent wins -> auto ground truth (source="real")
    init1, bot1, hist1, _, _ = _find_deal_with_winner("landlord")
    sess1 = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=16,
        source="real",
        seed=1,
        play_fn=_scripted_play_fn,
    )
    _replay_deal_in_session(sess1, "landlord_down", init1, bot1, hist1)
    sess1.handle_line("result -2")

    # Game 2: we win -> manual reveal (source="real")
    init2, bot2, hist2, _, rem2 = _find_deal_with_winner("landlord")
    sess2 = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=16,
        source="real",
        seed=2,
        play_fn=_scripted_play_fn,
    )
    _replay_deal_in_session(sess2, "landlord", init2, bot2, hist2)
    out = sess2.handle_line(f"reveal up {format_compact(rem2['landlord_up'])}")[0]
    assert out[0].startswith("OK reveal |")
    sess2.handle_line("result 4")

    # Game 3: incomplete (no reveal) -> must be skipped by exporter
    sess3 = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=16,
        source="real",
        play_fn=_scripted_play_fn,
    )
    sess3.handle_line(f"new landlord {format_compact(init2['landlord'])} {format_compact(bot2)}")
    sess3.handle_line("reset")

    summary = export_directory(
        input_dir=traj_dir,
        out_dir=out_dir,
        source="real",
        perspectives="all",
        min_ply=1,
        rl_meta_out=rl_meta_path,
    )
    assert summary["trajectories_found"] == 3
    assert summary["trajectories_exported"] == 2
    assert summary["skipped"].get("incomplete_ground_truth") == 1
    assert summary["total_samples"] > 10
    assert len(summary["shards"]) == 1

    # Load with train_belief_tf_v2.load_shards and run through BeliefNetTransformerV2
    data = load_shards(summary["shards"])
    expected_keys = ("seat", "my_hand", "played", "bottom", "seq32", "cards_left", "opp0", "opp1")
    for k in expected_keys:
        assert k in data
        assert data[k].dtype == torch.uint8

    # Check exact 54-card conservation on every exported sample
    deck_counts = np.array([4] * 13 + [1, 1], dtype=np.int64)
    total_cards = (
        data["my_hand"].numpy().astype(np.int64)
        + data["played"].numpy().astype(np.int64).sum(axis=1)
        + data["opp0"].numpy().astype(np.int64)
        + data["opp1"].numpy().astype(np.int64)
    )
    assert np.all(total_cards == deck_counts[None, :])

    # Run forward_teacher_forced (exact training path from train_belief_tf_v2.py)
    seat = data["seat"].long()
    my_hand = data["my_hand"].long()
    played = data["played"].long()
    bottom = data["bottom"].long()
    seq32 = data["seq32"].long()
    cards_left = data["cards_left"].long()
    opp0 = data["opp0"].long()

    seq_x, rank_x, glob_x, free_pool, need0, need1 = build_features_v3_batch_torch(
        seat, my_hand, played, bottom, seq32, cards_left
    )
    locked0 = torch.where(((seat + 1) % 3 == 0).unsqueeze(1), bottom, torch.zeros_like(bottom))
    free0 = torch.clamp(opp0 - locked0, min=0, max=4)
    assert torch.all(free0 <= free_pool)
    assert torch.all(free0.sum(dim=1) == need0)

    model = BeliefNetTransformerV2(t_ch=32, r_ch=32, n_t_layers=1, n_r_layers=1, hidden=64, d_ar=32)
    nll, _, _, aux_rk, aux_bm = model.forward_teacher_forced(
        seq_x, rank_x, glob_x, free_pool, free0, need0
    )
    assert torch.isfinite(nll).all()
    assert (nll >= 0.0).all()
    assert aux_rk.shape == (seat.shape[0],)
    assert aux_bm.shape == (seat.shape[0],)

    # Check RL metadata alignment
    meta = np.load(rl_meta_path)
    assert meta["ply"].shape[0] == summary["total_samples"]
    assert meta["episode_idx"].shape[0] == summary["total_samples"]
    assert set(meta["episode_idx"].tolist()) == {0, 1}
    assert np.all(np.isfinite(meta["table_score"]))

    # Check `--perspectives my` exports strictly fewer samples than `all`
    out_my = tmp_path / "shards_my"
    summary_my = export_directory(
        input_dir=traj_dir, out_dir=out_my, source="real", perspectives="my", min_ply=1
    )
    assert 0 < summary_my["total_samples"] < summary["total_samples"]


def test_cli_save_trajectory_subprocess(tmp_path: Path) -> None:
    traj_dir = tmp_path / "cli_traj"
    script = "\n".join(
        [
            "new landlord 33445566778899TTJJ22 JJ2",
            "pass pass",
            "quit",
        ]
    ) + "\n"
    proc = subprocess.run(
        [
            str(BIN_PATH),
            "interactive",
            "--budget",
            "0",
            "--no-preload",
            "--no-live",
            "--no-save-games",
            "--save-trajectory",
            "--trajectory-dir",
            str(traj_dir),
            "--source",
            "real",
            "--seed",
            "42",
        ],
        input=script,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    files = list(traj_dir.glob("*.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["schema"] == TRAJECTORY_SCHEMA
    assert rec["source"] == "real"
    assert rec["end_reason"] == "aborted"
    assert len(rec["steps"]) == 4  # L play, D pass, U pass, L play
    assert rec["steps"][0]["belief"] is not None
    assert rec["steps"][0]["belief"]["backend"] == "neural_transformer_ar"
    assert rec["steps"][3]["belief"] is not None

    # Verify exporter CLI entrypoint runs cleanly too
    proc_exp = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "research" / "export_belief_trajectories.py"),
            "--input-dir",
            str(traj_dir),
            "--out-dir",
            str(tmp_path / "cli_shards"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_exp.returncode == 0, proc_exp.stderr
    exp_out = json.loads(proc_exp.stdout)
    assert exp_out["trajectories_found"] == 1
    assert exp_out["trajectories_exported"] == 0


def test_sync_marks_trajectory_unsynced_and_exporter_skips_it(tmp_path: Path) -> None:
    traj_dir = tmp_path / "traj_sync"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=16,
        play_fn=_scripted_play_fn,
    )
    sess.handle_line("new down 3456789TJQKA222XD JJ2")
    sess.handle_line("sync 3456789TJQKA222XD L=1")
    sess.handle_line("J")  # landlord goes out, but sync happened -> must not auto-reconstruct fake initial deal

    files = list(traj_dir.glob("*.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["has_sync"] is True
    assert rec["ground_truth_complete"] is False
    assert rec["initial_hands"] is None

    summary = export_directory(input_dir=traj_dir, out_dir=tmp_path / "out_sync")
    assert summary["trajectories_exported"] == 0
    assert summary["skipped"].get("has_sync") == 1


def test_me_override_and_rethink_keep_trajectory_clean(tmp_path: Path) -> None:
    traj_dir = tmp_path / "traj_override"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=16,
        seed=9,
        play_fn=_scripted_play_fn,
    )
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    sess.handle_line("me 33")
    rec = json.loads(list(traj_dir.glob("*.json"))[0].read_text(encoding="utf-8"))
    assert len(rec["steps"]) == 1
    assert rec["steps"][0]["action_compact"] == "33"
    assert rec["steps"][0]["action_source"] == "me_override"
    assert rec["steps"][0]["belief"] is not None

    sess.handle_line("rethink 0")
    rec2 = json.loads(list(traj_dir.glob("*.json"))[0].read_text(encoding="utf-8"))
    assert len(rec2["steps"]) == 1
    assert rec2["steps"][0]["action_compact"] == "3"
    assert rec2["steps"][0]["action_source"] == "ai"
    assert rec2["steps"][0]["belief"] is not None
