"""Unit and integration tests for opt-in trajectory saving, `reveal`, and belief shard export."""

from __future__ import annotations

import collections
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
from doudizhu_ai.state import POSITIONS, GameState
from doudizhu_ai.trajectory import TRAJECTORY_SCHEMA
from research.export_belief_trajectories import (
    SHARD_KEYS,
    export_trajectories_to_shards,
)
from research.train_belief_tf_v2 import load_shards

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "bin" / "doudizhu-ai"


def _deterministic_play_fn(
    state: GameState,
    registry: ModelRegistry,
    budget_sec: float = 0.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Pick the largest non-pass legal move (finishes deals quickly and deterministically)."""
    actions = legal_actions(state.hand, state.last_move)
    assert actions
    non_pass = [a for a in actions if a]
    chosen = sorted(non_pass, key=lambda m: (-len(m), m))[0] if non_pass else []
    combo, _ = classify_move(chosen)
    return {
        "best_action": {
            "cards": list(chosen),
            "cards_str": format_cards(chosen),
            "compact": format_compact(chosen),
            "combo_type": combo,
            "is_pass": len(chosen) == 0,
        },
        "strategy_used": f"mock_b{budget_sec:g}",
        "candidates": [
            {
                "cards": list(chosen),
                "compact": format_compact(chosen),
                "combo_type": combo,
                "base_score": 0.1,
                "search_adp": 0.4,
                "search_wp": 0.62,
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


def _make_deal(seed: int) -> tuple[dict[str, list[int]], list[int]]:
    rng = random.Random(seed)
    deck = list(FULL_DECK)
    rng.shuffle(deck)
    bottom = sorted(deck[17:20])
    hands = {
        "landlord": sorted(deck[:20]),
        "landlord_down": sorted(deck[20:37]),
        "landlord_up": sorted(deck[37:54]),
    }
    return hands, bottom


def _play_full_deal_through_session(
    sess: InteractiveSession,
    my_pos: str,
    deal_hands: dict[str, list[int]],
    bottom: list[int],
) -> tuple[dict[str, list[int]], str]:
    """Drive a complete 3-player game through `InteractiveSession` using exact legal moves.

    Returns `(remaining_hands_at_end, winning_seat)`.
    """
    rem = {p: list(deal_hands[p]) for p in POSITIONS}
    short_pos = {"landlord": "landlord", "landlord_down": "down", "landlord_up": "up"}[my_pos]
    out, _ = sess.handle_line(
        f"new {short_pos} {format_compact(deal_hands[my_pos])} {format_compact(bottom)}"
    )
    assert not out[0].startswith("ERR"), out
    assert sess._state is not None

    # Sync our own auto-played opening move (if landlord) against `rem`.
    if sess._state.action_seq:
        pos0, mv0 = sess._state.action_seq[0]
        if mv0:
            c = collections.Counter(rem[pos0]) - collections.Counter(mv0)
            rem[pos0] = sorted(c.elements())

    while not sess._state.game_over:
        cur = sess._state.current_turn
        assert cur != my_pos, "InteractiveSession should auto-play on my_pos"
        rival_move, _ = sess._current_rival_move(sess._state)
        actions = legal_actions(rem[cur], rival_move)
        non_pass = [a for a in actions if a]
        chosen = sorted(non_pass, key=lambda m: (-len(m), m))[0] if non_pass else []
        tok = format_compact(chosen) if chosen else "pass"
        prev_len = len(sess._state.action_seq)
        out, _ = sess.handle_line(tok)
        assert not out[0].startswith("ERR"), f"Unexpected error on {cur} playing {tok}: {out}"
        # Apply every newly committed move (opponent's + any auto-played my_pos move) to `rem`.
        for p_done, mv_done in sess._state.action_seq[prev_len:]:
            if mv_done:
                c = collections.Counter(rem[p_done]) - collections.Counter(mv_done)
                rem[p_done] = sorted(c.elements())

    winning_seat = next(p for p in POSITIONS if len(rem[p]) == 0)
    return rem, winning_seat


def _only_json(directory: Path) -> dict[str, Any]:
    files = list(directory.glob("*.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_trajectory_is_opt_in(tmp_path: Path) -> None:
    games_dir = tmp_path / "games"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        games_dir=games_dir,
        trajectory_dir=None,
        play_fn=_deterministic_play_fn,
    )
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert sess.last_saved_trajectory is None
    assert len(list(games_dir.glob("*.json"))) == 1


def test_auto_reveal_when_opponent_wins_and_belief_summary(tmp_path: Path) -> None:
    # Find a deterministic deal/seat where an opponent goes out first.
    chosen_setup = None
    for seed in range(10, 40):
        hands, bottom = _make_deal(seed)
        probe_dir = tmp_path / f"probe_{seed}"
        sess = InteractiveSession(
            registry=ModelRegistry(),
            budget=0.0,
            show_wp=False,
            trajectory_dir=probe_dir,
            belief_summary_samples=16,
            source="real",
            seed=seed,
            play_fn=_deterministic_play_fn,
        )
        rem, winner_seat = _play_full_deal_through_session(sess, "landlord_down", hands, bottom)
        if winner_seat != "landlord_down":
            chosen_setup = (hands, bottom, rem, winner_seat, probe_dir, sess)
            break

    assert chosen_setup is not None, "Expected at least one deal where an opponent wins"
    hands, bottom, rem, winner_seat, traj_dir, sess = chosen_setup
    assert len(rem[winner_seat]) == 0

    sess.handle_line("result -4 doubled")
    rec = _only_json(traj_dir)
    assert rec["schema"] == TRAJECTORY_SCHEMA
    assert rec["source"] == "real"
    assert rec["ground_truth_complete"] is True
    assert rec["reveal_source"] == "auto_opponent_win"
    assert rec["initial_hands"] == hands
    assert rec["revealed_remaining"] == rem
    assert rec["table_result"] == {"score": -4.0, "note": "doubled"}

    steps = rec["steps"]
    assert len(steps) >= 3
    assert steps[-1]["done"] is True
    assert steps[-1]["reward"] == rec["outcome"]["my_score"]
    assert all(st["done"] is False and st["reward"] == 0.0 for st in steps[:-1])
    assert steps[0]["ground_truth_hands"] == hands

    # Verify Belief summary was recorded on our turns with exact card-count conservation.
    my_steps = [st for st in steps if st["actor"] == "landlord_down"]
    assert len(my_steps) >= 1
    for st in my_steps:
        b = st["belief"]
        assert b["opp0_pos"] == "landlord_up"
        assert b["opp1_pos"] == "landlord"
        assert len(b["opp0_expected"]) == 15
        assert len(b["opp1_expected"]) == 15
        assert pytest.approx(sum(b["opp0_expected"]), abs=1e-2) == b["opp0_cards_left"]
        assert pytest.approx(sum(b["opp1_expected"]), abs=1e-2) == b["opp1_cards_left"]
        assert 0.0 <= b["opp0_rocket_prob"] <= 1.0
        assert 0.0 <= b["opp1_bomb_prob"] <= 1.0


def test_manual_reveal_when_local_player_wins_and_undo(tmp_path: Path) -> None:
    # Find a deal where landlord (our seat) wins so both opponents have leftover cards.
    chosen_setup = None
    for seed in range(1, 50):
        hands, bottom = _make_deal(seed)
        probe_dir = tmp_path / f"win_{seed}"
        sess = InteractiveSession(
            registry=ModelRegistry(),
            budget=0.0,
            show_wp=False,
            trajectory_dir=probe_dir,
            belief_summary_samples=16,
            seed=seed,
            play_fn=_deterministic_play_fn,
        )
        rem, winner_seat = _play_full_deal_through_session(sess, "landlord", hands, bottom)
        if winner_seat == "landlord" and rem["landlord_down"] and rem["landlord_up"]:
            chosen_setup = (hands, bottom, rem, probe_dir, sess)
            break

    assert chosen_setup is not None, "Expected at least one deal where landlord wins"
    hands, bottom, rem, traj_dir, sess = chosen_setup

    # Before reveal, ground truth is incomplete because both opponents still have cards.
    rec_before = _only_json(traj_dir)
    assert rec_before["outcome"]["we_won"] is True
    assert rec_before["ground_truth_complete"] is False
    assert rec_before["initial_hands"] is None
    assert "ground_truth_hands" not in rec_before["steps"][0]

    # Single-opponent reveal auto-infers the other opponent and verifies the full 54-card deal!
    out, _ = sess.handle_line(f"reveal down {format_compact(rem['landlord_down'])}")
    assert out[0].startswith("OK reveal |"), out
    assert "full deal verified" in out[0]

    rec_after = _only_json(traj_dir)
    assert rec_after["ground_truth_complete"] is True
    assert rec_after["reveal_source"] == "manual_reveal"
    assert rec_after["initial_hands"] == hands
    assert rec_after["revealed_remaining"] == rem
    assert rec_after["steps"][0]["ground_truth_hands"] == hands

    # Undo reverts the reveal cleanly on disk as well.
    out_undo, _ = sess.handle_line("undo")
    assert out_undo[0].startswith("OK undo 1")
    rec_undone = _only_json(traj_dir)
    assert rec_undone["ground_truth_complete"] is False
    assert rec_undone["revealed_remaining"] is None

    # Two-opponent cross-check reveal also works.
    out_both, _ = sess.handle_line(
        f"reveal d={format_compact(rem['landlord_down'])} u={format_compact(rem['landlord_up'])}"
    )
    assert out_both[0].startswith("OK reveal |"), out_both
    rec_both = _only_json(traj_dir)
    assert rec_both["ground_truth_complete"] is True
    assert rec_both["initial_hands"] == hands


def test_invalid_reveal_rejected_atomically(tmp_path: Path) -> None:
    hands, bottom = _make_deal(7)
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=tmp_path / "traj",
        belief_summary_samples=8,
        play_fn=_deterministic_play_fn,
    )
    sess.handle_line(
        f"new down {format_compact(hands['landlord_down'])} {format_compact(bottom)}"
    )
    snap_before = sess._state
    assert snap_before is not None

    # 1) Cannot reveal own seat
    assert sess.handle_line(f"reveal down {format_compact(hands['landlord_down'])}")[0][0].startswith("ERR")
    assert sess._state is snap_before

    # 2) Wrong card count
    assert sess.handle_line("reveal landlord 345")[0][0].startswith("ERR")
    assert sess._state is snap_before

    # 3) Duplicate seat
    assert sess.handle_line("reveal l=3 l=4")[0][0].startswith("ERR")
    assert sess._state is snap_before

    # 4) Locked landlord bottom card violation: pick a deterministic deal where bottom[0] appears once in landlord hand
    locked_checked = False
    for s_idx in range(1, 30):
        h2, b2 = _make_deal(s_idx)
        cand_card = next((c for c in b2 if h2["landlord"].count(c) == b2.count(c)), None)
        if cand_card is None:
            continue
        sess2 = InteractiveSession(
            registry=ModelRegistry(),
            budget=0.0,
            show_wp=False,
            trajectory_dir=tmp_path / f"traj_lock_{s_idx}",
            belief_summary_samples=8,
            play_fn=_deterministic_play_fn,
        )
        sess2.handle_line(
            f"new down {format_compact(h2['landlord_down'])} {format_compact(b2)}"
        )
        snap2 = sess2._state
        assert snap2 is not None
        fake_up = list(h2["landlord_up"])
        swap_idx = next(i for i, c in enumerate(fake_up) if c != cand_card)
        fake_up[swap_idx] = cand_card
        out = sess2.handle_line(f"reveal up {format_compact(fake_up)}")[0]
        assert out[0].startswith("ERR")
        assert "bottom" in out[0].lower()
        assert sess2._state is snap2
        locked_checked = True
        break
    assert locked_checked


def test_midgame_reveal_updates_on_moves_and_clear(tmp_path: Path) -> None:
    hands, bottom = _make_deal(12)
    traj_dir = tmp_path / "mid_traj"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=8,
        play_fn=_deterministic_play_fn,
    )
    sess.handle_line(
        f"new landlord {format_compact(hands['landlord'])} {format_compact(bottom)} --wait"
    )
    # Reveal mid-game before any moves
    out, _ = sess.handle_line(f"reveal down {format_compact(hands['landlord_down'])}")
    assert "full deal verified" in out[0]

    # Play manually with `me` -> belief summary captured + revealed_remaining updated
    first_card = hands["landlord"][0]
    out_me, _ = sess.handle_line(f"me {format_compact([first_card])}")
    assert out_me[0].startswith("OK me PLAY")
    rec = _only_json(traj_dir)
    assert rec["ground_truth_complete"] is True
    assert rec["steps"][0]["action_source"] == "me_override"
    assert rec["steps"][0]["belief"] is not None

    # Clear reveal
    out_clr, _ = sess.handle_line("reveal clear")
    assert out_clr == ["OK reveal cleared"]
    rec_clr = _only_json(traj_dir)
    assert rec_clr["ground_truth_complete"] is False
    assert rec_clr["revealed_remaining"] is None


def test_synced_game_reveal_and_export_skip(tmp_path: Path) -> None:
    hands, bottom = _make_deal(21)
    traj_dir = tmp_path / "sync_traj"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=8,
        play_fn=_deterministic_play_fn,
    )
    sess.handle_line(
        f"new landlord {format_compact(hands['landlord'])} {format_compact(bottom)} --wait"
    )
    # Sync with same hand (marks game as synced while keeping valid counts)
    out_s, _ = sess.handle_line(f"sync {format_compact(hands['landlord'])}")
    assert out_s[0].startswith("OK sync")
    out_r, _ = sess.handle_line(f"reveal down {format_compact(hands['landlord_down'])}")
    assert "synced game" in out_r[0]

    rec = _only_json(traj_dir)
    assert rec["has_sync"] is True
    assert rec["ground_truth_complete"] is False
    assert rec["initial_hands"] is None
    assert rec["revealed_remaining"] is not None

    summary = export_trajectories_to_shards(input_dir=traj_dir, out_dir=tmp_path / "shards")
    assert summary["games_used"] == 0
    assert summary["skipped"].get("has_sync") == 1


def test_export_belief_shards_and_train_v2_compatibility(tmp_path: Path) -> None:
    traj_dir = tmp_path / "trajectories"
    shard_dir = tmp_path / "shards"
    rl_meta_path = tmp_path / "rl_meta.jsonl"

    # Generate 2 complete trajectories (one auto-inferred opponent win, one manual reveal)
    # plus 1 incomplete trajectory that must be skipped by the exporter.
    got_auto = False
    got_manual = False
    for seed in range(1, 60):
        if got_auto and got_manual:
            break
        hands, bottom = _make_deal(seed)
        if not got_auto:
            sess = InteractiveSession(
                registry=ModelRegistry(),
                budget=0.0,
                show_wp=False,
                trajectory_dir=traj_dir,
                belief_summary_samples=8,
                source="real",
                seed=seed,
                play_fn=_deterministic_play_fn,
            )
            rem, winner_seat = _play_full_deal_through_session(sess, "landlord_down", hands, bottom)
            if winner_seat != "landlord_down":
                sess.handle_line("result -6")
                got_auto = True
                continue
            else:
                # Remove unused trial file
                if sess.last_saved_trajectory:
                    Path(sess.last_saved_trajectory).unlink(missing_ok=True)
        if not got_manual:
            sess = InteractiveSession(
                registry=ModelRegistry(),
                budget=0.0,
                show_wp=False,
                trajectory_dir=traj_dir,
                belief_summary_samples=8,
                source="real",
                seed=seed + 100,
                play_fn=_deterministic_play_fn,
            )
            rem, winner_seat = _play_full_deal_through_session(sess, "landlord", hands, bottom)
            if winner_seat == "landlord" and rem["landlord_down"] and rem["landlord_up"]:
                out, _ = sess.handle_line(f"reveal down {format_compact(rem['landlord_down'])}")
                assert out[0].startswith("OK reveal |")
                sess.handle_line("result 8")
                got_manual = True
            else:
                if sess.last_saved_trajectory:
                    Path(sess.last_saved_trajectory).unlink(missing_ok=True)

    assert got_auto and got_manual

    # Add an incomplete trajectory (no reveal, unfinished) that should be skipped cleanly.
    sess_inc = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.0,
        show_wp=False,
        trajectory_dir=traj_dir,
        belief_summary_samples=8,
        source="real",
        play_fn=_deterministic_play_fn,
    )
    sess_inc.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    sess_inc.handle_line("reset")

    summary = export_trajectories_to_shards(
        input_dir=traj_dir,
        out_dir=shard_dir,
        source="real",
        perspectives="all",
        min_ply=1,
        rl_meta_out=rl_meta_path,
    )
    assert summary["files_scanned"] == 3
    assert summary["games_used"] == 2
    assert summary["skipped"].get("incomplete_ground_truth") == 1
    assert summary["samples_exported"] > 0
    assert len(summary["shards_written"]) == 1

    # Verify shard splitting produces multiple numbered shards cleanly.
    split_dir = tmp_path / "shards_split"
    split_summary = export_trajectories_to_shards(
        input_dir=traj_dir,
        out_dir=split_dir,
        source="real",
        perspectives="all",
        min_ply=1,
        shard_size=5,
        shard_offset=2,
    )
    assert len(split_summary["shards_written"]) >= 2
    assert Path(split_summary["shards_written"][0]).name == "belief_shard_002.npz"

    # Verify exact shard schema, dtypes, shapes, and deck conservation.
    shard_file = summary["shards_written"][0]
    with np.load(shard_file) as d:
        assert set(d.files) == set(SHARD_KEYS)
        n = d["seat"].shape[0]
        assert n == summary["samples_exported"]
        for k in SHARD_KEYS:
            assert d[k].dtype == np.uint8
        assert d["seat"].shape == (n,)
        assert d["my_hand"].shape == (n, 15)
        assert d["played"].shape == (n, 3, 15)
        assert d["bottom"].shape == (n, 15)
        assert d["seq32"].shape == (n, 32, 15)
        assert d["cards_left"].shape == (n, 3)
        assert d["opp0"].shape == (n, 15)
        assert d["opp1"].shape == (n, 15)

        deck_vec = np.array([4] * 13 + [1, 1], dtype=np.int32)
        totals = (
            d["my_hand"].astype(np.int32)
            + d["played"].astype(np.int32).sum(axis=1)
            + d["opp0"].astype(np.int32)
            + d["opp1"].astype(np.int32)
        )
        assert np.all(totals == deck_vec[None, :])

    # Verify RL metadata JSONL aligns 1:1 with shard rows.
    meta_lines = [json.loads(ln) for ln in rl_meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(meta_lines) == summary["samples_exported"]
    assert any(m["is_my_turn"] and m["live_belief"] is not None for m in meta_lines)
    assert all(m["table_score"] in (-6.0, 8.0) for m in meta_lines)

    # Verify `perspectives="my"` exports strictly fewer samples (only local player turns).
    my_only_dir = tmp_path / "shards_my"
    summary_my = export_trajectories_to_shards(
        input_dir=traj_dir,
        out_dir=my_only_dir,
        source="real",
        perspectives="my",
        min_ply=1,
    )
    assert 0 < summary_my["samples_exported"] < summary["samples_exported"]

    # Feed directly into train_belief_tf_v2.load_shards -> build_features_v3_batch_torch -> BeliefNetTransformerV2!
    loaded = load_shards([shard_file])
    seat = loaded["seat"].long()
    my_hand = loaded["my_hand"].long()
    played = loaded["played"].long()
    bottom_t = loaded["bottom"].long()
    seq32 = loaded["seq32"].long()
    cards_left = loaded["cards_left"].long()
    opp0 = loaded["opp0"].long()

    seq_x, rank_x, glob_x, free_pool, need0, need1 = build_features_v3_batch_torch(
        seat, my_hand, played, bottom_t, seq32, cards_left
    )
    locked0 = torch.where(((seat + 1) % 3 == 0).unsqueeze(1), bottom_t, torch.zeros_like(bottom_t))
    free0 = torch.clamp(opp0 - locked0, min=0, max=4)
    assert torch.all(free0 <= free_pool)
    assert torch.all(free0.sum(dim=1) == need0)

    tiny_model = BeliefNetTransformerV2(
        t_ch=16, r_ch=16, n_t_layers=1, n_r_layers=1, hidden=32, n_blocks=1, d_ar=16, dropout=0.0
    )
    nll, _, step0_probs, aux_rk, aux_bm = tiny_model.forward_teacher_forced(
        seq_x, rank_x, glob_x, free_pool, free0, need0
    )
    assert torch.all(torch.isfinite(nll))
    assert torch.all(nll >= 0.0)
    assert torch.all(torch.isfinite(step0_probs))
    assert aux_rk.shape == (seat.shape[0],)
    assert aux_bm.shape == (seat.shape[0],)


def test_cli_save_trajectory_subprocess_end_to_end(tmp_path: Path) -> None:
    traj_dir = tmp_path / "cli_traj"
    script = "\n".join(
        [
            "new landlord 33445566778899TTJJ22 JJ2",
            "pass pass",
            "result 6",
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
        ],
        input=script,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    rec = _only_json(traj_dir)
    assert rec["schema"] == TRAJECTORY_SCHEMA
    assert rec["source"] == "real"
    assert rec["end_reason"] == "aborted"
    assert rec["table_result"] == {"score": 6.0, "note": ""}
    assert len(rec["steps"]) >= 4
    assert rec["steps"][0]["belief"] is not None

    # Also verify export script CLI runs cleanly on the directory.
    out_dir = tmp_path / "cli_shards"
    exp = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "research" / "export_belief_trajectories.py"),
            "--input-dir",
            str(traj_dir),
            "--out-dir",
            str(out_dir),
        ],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert exp.returncode == 0, f"stderr={exp.stderr!r}\nstdout={exp.stdout!r}"
    summary = json.loads(exp.stdout)
    assert summary["files_scanned"] == 1
    assert summary["games_used"] == 0
    assert summary["skipped"]["incomplete_ground_truth"] == 1
