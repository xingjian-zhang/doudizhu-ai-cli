"""Unit and subprocess tests for stateful `doudizhu-ai interactive` mode."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from doudizhu_ai.cards import classify_move, format_cards, format_compact, legal_actions
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.session import (
    InteractiveSession,
    is_move_legal_against,
    parse_move_token,
    parse_position,
)
from doudizhu_ai.state import GameState

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "bin" / "doudizhu-ai"


def _deterministic_play_fn(
    state: GameState,
    registry: ModelRegistry,
    budget_sec: float = 0.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Fast deterministic mock play function picking the first non-pass (or pass) legal move."""
    actions = legal_actions(state.hand, state.last_move)
    assert actions, "Expected at least one legal action"
    non_pass = [a for a in actions if a]
    # Pick smallest non-pass move if available, otherwise pass
    chosen = sorted(non_pass, key=lambda m: (len(m), m))[0] if non_pass else []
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
                "search_adp": 0.5,
                "search_wp": 0.6,
                "rollouts": 10,
                "exact_solved": 0,
            }
        ],
        "stats": {
            "elapsed_ms": 1.2,
            "simulations_run": 10,
            "worlds_evaluated": 5,
            "nodes_searched": 0,
        },
    }


def _mock_bid_fn(hand17: list[int], rule_mode: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "best_action": "call" if rule_mode == "classic" else 3,
        "strategy_used": "mock_bid",
        "sl_score": 0.85,
        "stats": {"elapsed_ms": 2.0, "worlds_evaluated": 12},
    }


def _mock_double_fn(state: GameState, **kwargs: Any) -> dict[str, Any]:
    return {
        "best_action": "super_double",
        "multiplier": 4,
        "strategy_used": "mock_double",
        "stats": {"elapsed_ms": 2.0, "worlds_evaluated": 12},
    }


def _make_session(**kwargs: Any) -> InteractiveSession:
    kwargs.setdefault("show_wp", False)
    return InteractiveSession(
        registry=ModelRegistry(),
        budget=0.5,
        play_fn=_deterministic_play_fn,
        bid_fn=_mock_bid_fn,
        double_fn=_mock_double_fn,
        **kwargs,
    )


def test_parse_helpers_and_legality():
    assert parse_position("landlord") == "landlord"
    assert parse_position("l") == "landlord"
    assert parse_position("down") == "landlord_down"
    assert parse_position("up") == "landlord_up"
    assert parse_position("地主") == "landlord"

    for tok in ("pass", "p", "-", ".", "0", "过", "不要"):
        assert parse_move_token(tok) == []
    assert parse_move_token("1010") == [10, 10]
    assert parse_move_token("TT") == [10, 10]
    assert parse_move_token("XD") == [20, 30]
    assert parse_move_token("BJRJ") == [20, 30]

    assert is_move_legal_against([], [])[0] is False  # cannot pass on free lead
    assert is_move_legal_against([], [3])[0] is True
    assert is_move_legal_against([4], [3])[0] is True
    assert is_move_legal_against([3], [4])[0] is False
    assert is_move_legal_against([5, 5], [4, 4])[0] is True
    assert is_move_legal_against([5, 5], [4])[0] is False
    assert is_move_legal_against([4, 4, 4, 4], [17, 17])[0] is True
    assert is_move_legal_against([20, 30], [17, 17, 17, 17])[0] is True


def test_landlord_full_turn_cycle_and_undo():
    sess = _make_session()
    # 20-card landlord hand
    lines, done = sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert not done
    assert lines == ["PLAY 3"]  # mock picks smallest single (3)
    assert sess._state is not None
    assert sess._state.cards_left == {"landlord": 19, "landlord_down": 17, "landlord_up": 17}

    # Other two players: down passes, up plays 5 -> landlord responds with 6
    lines, _ = sess.handle_line("pass 5")
    assert lines == ["PLAY 6"]
    assert sess._state.cards_left == {"landlord": 18, "landlord_down": 17, "landlord_up": 16}

    # Undo reverts the entire round (both opponent moves and our PLAY 6)
    lines, _ = sess.handle_line("undo")
    assert lines[0].startswith("OK undo 1")
    assert sess._state.cards_left == {"landlord": 19, "landlord_down": 17, "landlord_up": 17}
    assert len(sess._state.action_seq) == 1

    # Re-apply: both pass -> landlord leads freely again with 3
    lines, _ = sess.handle_line("p -")
    assert lines == ["PLAY 3"]
    assert sess._state.cards_left == {"landlord": 18, "landlord_down": 17, "landlord_up": 17}


def test_farmer_down_and_up_opening_turns():
    # As landlord_down: wait for 1 opening move (landlord)
    sess_d = _make_session()
    lines, _ = sess_d.handle_line("new down 3456789TJQKA222XD 345")
    assert lines == ["OK down (17 cards) | waiting: landlord"]

    # Landlord leads 33 -> down can't beat pair 33 with singles, only with 22
    lines, _ = sess_d.handle_line("33")
    assert lines == ["PLAY 22"]
    assert sess_d._state is not None
    assert sess_d._state.cards_left == {"landlord": 18, "landlord_down": 15, "landlord_up": 17}

    # As landlord_up: wait for 2 opening moves (landlord, down)
    sess_u = _make_session()
    lines, _ = sess_u.handle_line("new up 3456789TJQKA222XD")
    assert lines == ["OK up (17 cards) | waiting: landlord down"]

    # Step-by-step single move input also works!
    lines, _ = sess_u.handle_line("3")
    assert lines == ["WAIT down"]
    lines, _ = sess_u.handle_line("pass")
    assert lines == ["PLAY 4"]
    assert sess_u._state is not None
    assert sess_u._state.cards_left == {"landlord": 19, "landlord_down": 17, "landlord_up": 16}


def test_atomic_error_rejection_prevents_state_corruption():
    sess = _make_session()
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert sess._state is not None
    snap_before = (dict(sess._state.cards_left), list(sess._state.action_seq))

    # 1) Non-beating move (down tries to beat 3 with 3) -> rejected atomically
    lines, _ = sess.handle_line("3 pass")
    assert lines[0].startswith("ERR")
    assert (dict(sess._state.cards_left), list(sess._state.action_seq)) == snap_before

    # 2) Deck overflow (landlord already holds two 2s; down cannot play four 2s)
    lines, _ = sess.handle_line("2222 pass")
    assert lines[0].startswith("ERR")
    assert "not available in unseen deck" in lines[0]
    assert (dict(sess._state.cards_left), list(sess._state.action_seq)) == snap_before

    # 3) Leading pass rejected (if down passes on free lead)
    sess_d = _make_session()
    sess_d.handle_line("new down 3456789TJQKA222XD")
    lines, _ = sess_d.handle_line("pass")
    assert lines[0].startswith("ERR")
    assert "cannot pass when leading freely" in lines[0]


def test_me_override_rethink_sync_status_bid_double_reset():
    sess = _make_session(verbose=True)
    # Bid & double before starting a game
    lines, _ = sess.handle_line("bid classic BJRJ2222AAAAKKKQQJJ first")
    assert lines[0] == "BID CALL"
    assert lines[1].startswith("# mock_bid")

    lines, _ = sess.handle_line("double landlord BJRJ2222AAAAKKKQQJJ345 345")
    assert lines[0] == "DOUBLE 4X"

    # Start game with --wait so we can manually choose opening or inspect
    lines, _ = sess.handle_line("new landlord 33445566778899TTJJ22 JJ2 --wait")
    assert lines[0].startswith("OK landlord (20 cards)")

    lines, _ = sess.handle_line("go 2.5")
    assert lines[0] == "PLAY 3"
    assert "mock_b2.5" in lines[1]

    # Override our opening play from 3 to 33
    lines, _ = sess.handle_line("me 33")
    assert lines == ["OK me PLAY 33"]
    assert sess._state is not None
    assert sess._state.cards_left["landlord"] == 18

    # Rethink with 4.0s budget rewinds our `33` and recomputes
    lines, _ = sess.handle_line("rethink 4.0")
    assert lines[0] == "PLAY 3"
    assert "mock_b4" in lines[1]

    # Status shows POS, TREND, LEFT, UNSEEN
    lines, _ = sess.handle_line("status")
    assert len(lines) == 4
    assert "POS: landlord" in lines[0]
    assert "WP: 60.0%" in lines[0]
    assert lines[1].startswith("TREND:")
    assert "LEFT: L=19 D=17 U=17" in lines[2]
    assert "UNSEEN(34):" in lines[3]

    # Sync emergency hand & count correction
    lines, _ = sess.handle_line("sync 445566 D=10 U=12")
    assert lines[0].startswith("OK sync | L=6 D=10 U=12 | HAND(6): 445566")

    # Budget / verbose / wp / reset
    assert sess.handle_line("budget 0.5")[0] == ["OK budget=0.5s"]
    assert sess.handle_line("verbose off")[0] == ["OK verbose=off"]
    assert sess.handle_line("wp on")[0] == ["OK wp=on"]
    assert sess.handle_line("reset")[0] == ["OK reset"]
    assert not sess.active


def test_fancy_win_rate_delta_bar_and_sparkline():
    wp_seq = iter([0.55, 0.72, 0.48])

    def _varying_wp_play(state: GameState, registry: ModelRegistry, **kwargs: Any) -> dict[str, Any]:
        res = _deterministic_play_fn(state, registry, **kwargs)
        wp_val = next(wp_seq)
        res["win_rate"] = wp_val
        res["win_rate_source"] = "pimc_rollout"
        res["candidates"][0]["search_wp"] = wp_val
        return res

    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=1.0,
        show_wp=True,
        use_color=False,
        play_fn=_varying_wp_play,
    )
    # Turn 1: 55.0% (no delta yet)
    lines, _ = sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert lines[0].startswith("PLAY 3   WP 55.0%  [")
    assert "▲" not in lines[0] and "▼" not in lines[0]

    # Turn 2: 72.0% (+17.0% ▲)
    lines, _ = sess.handle_line("pass pass")
    assert "WP 72.0% (+17.0% ▲)" in lines[0]

    # Turn 3: 48.0% (-24.0% ▼)
    lines, _ = sess.handle_line("pass pass")
    assert "WP 48.0% (-24.0% ▼)" in lines[0]

    # `trend` / `wp` shows full sparkline history
    lines, _ = sess.handle_line("trend")
    assert "WP 48.0% (-24.0% ▼)" in lines[0]
    assert lines[1].startswith("TREND: ")
    assert "(55% -> 72% -> 48%)" in lines[1]

    # `undo` reverts wp_history cleanly back to 2 turns
    sess.handle_line("undo")
    assert sess._state is not None
    assert sess._state.wp_history == [0.55, 0.72]

    # `wp off` switches back to minimal output
    assert sess.handle_line("wp off")[0] == ["OK wp=off"]


@pytest.mark.parametrize("line", ["Q pass", "q pass", "Q"])
def test_single_queen_is_a_move_not_quit(line: str) -> None:
    sess = InteractiveSession(registry=ModelRegistry(), play_fn=_deterministic_play_fn)
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2 --wait")
    sess.handle_line("me 3")

    out, should_exit = sess.handle_line(line)

    assert not should_exit
    assert not out[0].startswith("ERR"), out
    assert sess._state is not None
    assert sess._state.played_cards["landlord_down"] == [12]
    assert sess._state.cards_left["landlord_down"] == 16


def test_quit_commands() -> None:
    sess = InteractiveSession(registry=ModelRegistry(), play_fn=_deterministic_play_fn)
    assert sess.handle_line("q") == (["BYE"], True)  # no active game
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2 --wait")
    assert sess.handle_line("quit") == (["BYE"], True)
    assert sess.handle_line("exit") == (["BYE"], True)


def test_real_subprocess_interactive_end_to_end():
    """End-to-end subprocess test against real DouZero_ResNet weights (`--budget 0`)."""
    script = "\n".join(
        [
            "bid classic BJRJ2222AAAAKKKQQJJ first",
            "new landlord 33445566778899TTJJ22 JJ2",
            "pass pass",
            "status",
            "wp",
            "undo",
            "quit",
        ]
    ) + "\n"

    proc = subprocess.run(
        [str(BIN_PATH), "interactive", "--budget", "0", "--no-preload", "--no-live", "--no-save-games"],
        input=script,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert out_lines[0].startswith("READY budget=0s")
    assert out_lines[1].startswith("BID ") and "WP ~" in out_lines[1]
    assert out_lines[2].startswith("PLAY ") and "WP ~" in out_lines[2]
    assert out_lines[3].startswith("PLAY ") and "WP ~" in out_lines[3]
    assert any(ln.startswith("POS: landlord") and "WP:" in ln for ln in out_lines)
    assert any(ln.startswith("TREND:") for ln in out_lines)
    assert any(ln.startswith("UNSEEN(") for ln in out_lines)
    assert any(ln.startswith("OK undo 1") for ln in out_lines)
    assert out_lines[-1] == "BYE"

    # Also verify `--plain` emits bare `PLAY <cards>` with zero WP decoration
    proc_plain = subprocess.run(
        [str(BIN_PATH), "interactive", "--budget", "0", "--no-preload", "--plain", "--no-live", "--no-save-games"],
        input="new landlord 33445566778899TTJJ22 JJ2\nquit\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc_plain.returncode == 0
    plain_lines = [ln.strip() for ln in proc_plain.stdout.splitlines() if ln.strip()]
    assert plain_lines[1].startswith("PLAY ") and "WP" not in plain_lines[1]


def test_live_file_and_watch_dashboard(tmp_path: Path) -> None:
    import json
    from rich.console import Console
    from doudizhu_ai.ui import build_watch_dashboard

    live_path = tmp_path / "live.json"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.5,
        show_wp=False,
        live_file=live_path,
        play_fn=_deterministic_play_fn,
        bid_fn=_mock_bid_fn,
    )
    # Bid updates live.json
    out, _ = sess.handle_line("bid classic BJRJ2222AAAAKKKQQJJ first")
    assert out == ["BID CALL"]
    assert live_path.exists()
    data = json.loads(live_path.read_text(encoding="utf-8"))
    assert data["event"] == "bid"
    assert data["last_bid"]["label"] == "CALL"

    # New landlord game updates live.json with play + unseen cards + wp_history
    out, _ = sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert out == ["PLAY 3"]
    data = json.loads(live_path.read_text(encoding="utf-8"))
    assert data["active"] is True
    assert data["event"] == "play"
    assert data["last_play"]["move"] == [3]
    assert len(data["unseen"]) == 34

    # Render watch dashboard cleanly (both idle None and active payload with multi-turn curve)
    data["wp_history"] = [0.52, 0.38, 0.61, 0.84]
    console = Console(width=78, no_color=True, record=True)
    console.print(build_watch_dashboard(None, live_file=live_path))
    console.print(build_watch_dashboard(data, live_file=live_path))
    rendered = console.export_text()
    assert "Waiting for Agent session" in rendered
    assert "DOUDIZHU AI" in rendered
    assert "Win-Rate Curve" in rendered
    assert "Card Counter" in rendered
    assert "PLAY" in rendered


def test_interactive_bid_and_double_default_instant_when_nets_present() -> None:
    seen_budgets: dict[str, float] = {}

    def _cap_bid(**kwargs: Any) -> dict[str, Any]:
        seen_budgets["bid"] = float(kwargs["budget_sec"])
        return _mock_bid_fn(**kwargs)

    def _cap_double(**kwargs: Any) -> dict[str, Any]:
        seen_budgets["double"] = float(kwargs["budget_sec"])
        return _mock_double_fn(**kwargs)

    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=1.5,
        show_wp=False,
        play_fn=_deterministic_play_fn,
        bid_fn=_cap_bid,
        double_fn=_cap_double,
    )
    sess.handle_line("bid classic BJRJ2222AAAAKKKQQJJ first")
    sess.handle_line("double landlord BJRJ2222AAAAKKKQQJJ345 345")
    assert seen_budgets["bid"] == 0.0
    assert seen_budgets["double"] == 0.0


def test_auto_save_completed_and_aborted_games(tmp_path: Path) -> None:
    import json

    games_dir = tmp_path / "games"
    sess = InteractiveSession(
        registry=ModelRegistry(),
        budget=0.5,
        show_wp=False,
        games_dir=games_dir,
        play_fn=_deterministic_play_fn,
        bid_fn=_mock_bid_fn,
        double_fn=_mock_double_fn,
    )
    sess.handle_line("bid classic BJRJ2222AAAAKKKQQJJ first")
    sess.handle_line("double landlord BJRJ2222AAAAKKKQQJJ345 345")
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    sess.handle_line("pass pass")
    # Reset mid-game -> saves aborted replay automatically
    sess.handle_line("reset")
    saved = list(games_dir.glob("*.json"))
    assert len(saved) == 1
    rec = json.loads(saved[0].read_text(encoding="utf-8"))
    assert rec["schema"] == "doudizhu_game_log.v1"
    assert rec["search"]["root_blend"] is False
    assert rec["end_reason"] == "aborted"
    assert rec["position"] == "landlord"
    assert len(rec["bids"]) == 1
    assert rec["double"]["decision"] == "4X"
    assert len(rec["turns"]) >= 4
    assert rec["turns"][0]["source"] == "ai"
    assert "candidates" in rec["turns"][0]


def _logging_session(games_dir: Path, **kwargs: Any) -> InteractiveSession:
    return InteractiveSession(
        registry=ModelRegistry(),
        budget=0.5,
        show_wp=False,
        games_dir=games_dir,
        play_fn=_deterministic_play_fn,
        **kwargs,
    )


def _only_record(games_dir: Path) -> dict[str, Any]:
    import json

    files = list(games_dir.iterdir())
    assert len(files) == 1, files
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_game_is_on_disk_before_it_ends(tmp_path: Path) -> None:
    sess = _logging_session(tmp_path, source="real")
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    # No quit, reset or end of input: this is what survives a killed process.
    rec = _only_record(tmp_path)
    assert rec["end_reason"] == "in_progress"
    assert rec["source"] == "real"
    assert rec["engine"]
    assert rec["search"]["mode"] == "auto"
    assert rec["outcome"]["we_won"] is None


def test_undo_after_the_last_move_corrects_the_saved_game(tmp_path: Path) -> None:
    sess = _logging_session(tmp_path)
    sess.handle_line("new down 3456789TJQKA222XD JJ2")
    sess.handle_line("sync 3456789TJQKA222XD L=1")
    out, _ = sess.handle_line("J")
    assert "landlord" in out[0].lower()
    rec = _only_record(tmp_path)
    assert rec["end_reason"] == "completed"
    assert rec["outcome"]["we_won"] is False

    sess.handle_line("undo")
    rec = _only_record(tmp_path)
    assert rec["outcome"]["we_won"] is None
    sess.handle_line("reset")
    assert _only_record(tmp_path)["end_reason"] == "aborted"


def test_result_records_the_table_score(tmp_path: Path) -> None:
    sess = _logging_session(tmp_path)
    assert sess.handle_line("result 12")[0][0].startswith("ERR ")
    sess.handle_line("new down 3456789TJQKA222XD JJ2")
    sess.handle_line("sync 3456789TJQKA222XD L=1")
    sess.handle_line("J")
    assert sess.handle_line("result nan")[0][0].startswith("ERR ")
    assert sess.handle_line("result -12 doubled twice")[0] == ["OK result -12"]
    assert _only_record(tmp_path)["table_result"] == {"score": -12.0, "note": "doubled twice"}
    # The score belongs to that game only.
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert len(list(tmp_path.iterdir())) == 2
    assert sess._game_result is None


def test_save_failure_is_reported(tmp_path: Path, capsys: Any) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("not a directory", encoding="utf-8")
    sess = _logging_session(blocked)
    out, _ = sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    assert out[0].startswith("PLAY")
    assert "could not save game replay" in capsys.readouterr().err


def test_real_games_summary(tmp_path: Path) -> None:
    import json
    import sys

    sess = _logging_session(tmp_path, source="real")
    for score in ("-2", "-4"):
        sess.handle_line("new down 3456789TJQKA222XD JJ2")
        sess.handle_line("sync 3456789TJQKA222XD L=1")
        sess.handle_line("J")
        sess.handle_line(f"result {score}")
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")  # last move never entered, score known
    sess.handle_line("result 6")
    sess.handle_line("new landlord 33445566778899TTJJ22 JJ2")  # unfinished: must not count
    script = Path(__file__).resolve().parent.parent / "research" / "real_games.py"
    cmd = [sys.executable, str(script), "--games-dir", str(tmp_path), "--source"]
    report = json.loads(subprocess.run([*cmd, "real"], capture_output=True, text=True, check=True).stdout)
    summary = report["farmer"]
    assert report["unfinished_games"] == 1
    assert report["by_root_blend"] == {"off": 3}
    blended = subprocess.run([*cmd, "real", "--root-blend", "on"], capture_output=True, text=True, check=True)
    assert json.loads(blended.stdout)["all"]["games"] == 0
    assert (report["landlord"]["games"], report["landlord"]["wins"]) == (1, 1)
    assert report["won_from_score_only"] == 1
    assert json.loads(subprocess.run([*cmd, "test"], capture_output=True, text=True, check=True).stdout)["all"]["games"] == 0
    assert (summary["games"], summary["wins"]) == (2, 0)
    assert summary["mean_score"] == -3.0
    assert summary["score_se"] == 1.0


def test_invalid_sync_and_budget_leave_session_unchanged(tmp_path):
    session = _logging_session(tmp_path)
    session.handle_line("new landlord 33445566778899TTJJ22 JJ2 --wait")
    state = session._state
    assert state is not None
    for cmd in ("sync D=18", "sync L=2", "budget nan", "go inf", "rethink -1"):
        assert session.handle_line(cmd)[0][0].startswith("ERR")
        assert session._state is state
        assert session.budget == 0.5


def test_score_only_survives_reset(tmp_path):
    session = _logging_session(tmp_path)
    session.handle_line("new landlord 33445566778899TTJJ22 JJ2 --wait")
    session.handle_line("result 12")
    session.handle_line("reset")
    record = _only_record(tmp_path)
    assert record["table_result"]["score"] == 12
    assert record["turns"] == []


def test_replay_keeps_override_and_only_committed_events(tmp_path):
    from research.real_games import game_budget

    session = _logging_session(tmp_path)
    session.handle_line("new landlord 33445566778899TTJJ22 JJ2 --wait")
    session.handle_line("sync L=99")
    session.handle_line("go 0")
    session.handle_line("budget 3")
    record = _only_record(tmp_path)
    assert record["events"] == []
    assert record["turns"][0]["budget_override_sec"] == 0
    assert game_budget(record) == "0.0"
    del record["turns"][0]["budget_sec"]
    assert game_budget(record) == "unknown"


def test_farmer_cannot_spend_the_landlords_locked_joker(tmp_path):
    session = _logging_session(tmp_path)
    session.handle_line("new up 334456789TJQKA222 XJ2")
    before = session._state
    assert before is not None
    assert session.handle_line("3 X")[0][0].startswith("ERR")
    assert session._state is before and not before.action_seq


def test_full_landlord_resync_must_keep_unplayed_bottom(tmp_path):
    session = _logging_session(tmp_path)
    session.handle_line("new landlord 33445566778899TTJJ22 JJ2 --wait")
    assert session.handle_line("sync 33445566778899TTQQ22")[0][0].startswith("ERR")
