"""Stateful interactive REPL session for vision/GUI agents (e.g. Skydive) and humans.

Maintains full Classic Dou Dizhu game state (hand, played cards, card counts,
action sequence, bombs, spring/anti-spring flags, and undo history) so the caller
only enters the other two players' latest moves each turn and receives a crisp
single-line action (e.g. ``PLAY 667788`` or ``PASS``).
"""

from __future__ import annotations

import collections
import copy
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, TextIO

from doudizhu_ai.cards import (
    CARD_TO_STR,
    TYPE_15_WRONG,
    compute_unseen_cards,
    format_cards,
    format_compact,
    get_move_type,
    is_bomb_or_rocket,
    legal_actions,
    parse_cards,
)
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.state import (
    INITIAL_HAND_SIZES,
    NEXT_POS,
    POSITIONS,
    GameState,
    _infer_last_move,
    classic_terminal_score,
    validate_budget,
    validate_visible_cards,
)
from doudizhu_ai.trajectory import (
    DEFAULT_BELIEF_SUMMARY_SAMPLES,
    auto_infer_remaining_hands,
    build_trajectory_record,
    reconstruct_initial_hands,
    resolve_revealed_remaining,
    summarize_belief_prediction,
    write_trajectory_atomic,
)

PASS_TOKENS: frozenset[str] = frozenset(
    {"pass", "p", "-", ".", "0", "none", "过", "不要", "不出", "要不起"}
)

POSITION_ALIASES: dict[str, str] = {
    "landlord": "landlord",
    "l": "landlord",
    "dz": "landlord",
    "地主": "landlord",
    "landlord_down": "landlord_down",
    "down": "landlord_down",
    "d": "landlord_down",
    "ld": "landlord_down",
    "下家": "landlord_down",
    "农民下家": "landlord_down",
    "landlord_up": "landlord_up",
    "up": "landlord_up",
    "u": "landlord_up",
    "lu": "landlord_up",
    "上家": "landlord_up",
    "农民上家": "landlord_up",
}

SHORT_POS: dict[str, str] = {
    "landlord": "L",
    "landlord_down": "D",
    "landlord_up": "U",
}

SHORT_POS_NAME: dict[str, str] = {
    "landlord": "landlord",
    "landlord_down": "down",
    "landlord_up": "up",
}

BID_SEAT_ALIASES: dict[str, str] = {
    "first": "first",
    "1": "first",
    "1st": "first",
    "second": "second",
    "2": "second",
    "2nd": "second",
    "third": "third",
    "3": "third",
    "3rd": "third",
}

BID_ACTION_MAP: dict[str, str] = {
    "call": "CALL",
    "rob": "ROB",
    "pass": "PASS",
    "0": "0",
    "1": "1",
    "2": "2",
    "3": "3",
}

DOUBLE_ACTION_MAP: dict[str, str] = {
    "no_double": "NO",
    "double": "2X",
    "super_double": "4X",
}


def parse_position(token: str) -> str:
    key = token.strip().lower()
    if key in POSITION_ALIASES:
        return POSITION_ALIASES[key]
    raise ValueError(
        f"Unknown position {token!r}. Use landlord (l), down (d), or up (u)."
    )


def parse_move_token(token: str) -> list[int]:
    """Parse a single move token (compact cards or pass alias) into sorted int codes."""
    raw = token.strip()
    if not raw or raw.lower() in PASS_TOKENS:
        return []
    return parse_cards(raw)


def format_play_line(cards: list[int], card_format: str = "compact") -> str:
    """Format a move as a single crisp output line ('PASS' or 'PLAY <cards>')."""
    if not cards:
        return "PASS"
    if card_format == "spaced":
        return "PLAY " + " ".join(format_cards(cards))
    return "PLAY " + format_compact(cards)


def is_move_legal_against(move: list[int], rival_move: list[int]) -> tuple[bool, str]:
    """Check whether `move` is legally playable against `rival_move`."""
    sorted_move = sorted(move)
    sorted_rival = sorted(rival_move)
    if not sorted_move:
        if not sorted_rival:
            return False, "cannot pass when leading freely (did you miss a pass?)"
        return True, ""

    mtype = get_move_type(sorted_move)["type"]
    if mtype == TYPE_15_WRONG:
        return False, f"invalid card combination {format_compact(sorted_move)!r}"

    if not sorted_rival:
        return True, ""

    # Exact 14-type check: `sorted_move` beats `sorted_rival` iff it appears in legal_actions(sorted_move, sorted_rival).
    valid_moves = legal_actions(sorted_move, sorted_rival)
    if sorted_move not in valid_moves:
        return (
            False,
            f"{format_compact(sorted_move)} does not beat {format_compact(sorted_rival)}",
        )
    return True, ""


def _remove_cards(hand: list[int], move: list[int]) -> list[int]:
    """Remove `move` multiset from `hand`; raises ValueError if any card is missing."""
    rem = collections.Counter(hand)
    for c in move:
        if rem[c] <= 0:
            raise ValueError(
                f"card {CARD_TO_STR.get(c, str(c))} not in hand ({format_compact(hand)})"
            )
        rem[c] -= 1
    out: list[int] = []
    for c in sorted(rem):
        out.extend([c] * rem[c])
    return out


_SPARK_CHARS = "▁▂▃▄▅▆▇█"

_ANSI_RESET = "\033[0m"
_ANSI_BOLD = "\033[1m"
_ANSI_DIM = "\033[2m"
_ANSI_RED = "\033[31m"
_ANSI_GREEN = "\033[32m"
_ANSI_YELLOW = "\033[33m"
_ANSI_CYAN = "\033[36m"
_ANSI_BOLD_CYAN = "\033[1;36m"
_ANSI_BOLD_GREEN = "\033[1;32m"
_ANSI_BOLD_YELLOW = "\033[1;33m"
_ANSI_BOLD_RED = "\033[1;31m"
_ANSI_MAGENTA = "\033[35m"


def _style(text: str, code: str, use_color: bool) -> str:
    if not use_color or not code:
        return text
    return f"{code}{text}{_ANSI_RESET}"


def _wp_color(wp: float) -> str:
    if wp >= 0.60:
        return _ANSI_BOLD_GREEN
    if wp >= 0.40:
        return _ANSI_BOLD_YELLOW
    return _ANSI_BOLD_RED


def _render_wp_bar(wp: float, width: int = 10, use_color: bool = False) -> str:
    clamped = max(0.0, min(1.0, float(wp)))
    filled = int(round(clamped * width))
    bar = "█" * filled + "░" * (width - filled)
    return "[" + _style(bar, _wp_color(clamped), use_color) + "]"


def _render_sparkline(history: list[float]) -> str:
    if not history:
        return ""
    out: list[str] = []
    for v in history:
        clamped = max(0.0, min(1.0, float(v)))
        idx = min(len(_SPARK_CHARS) - 1, int(clamped * len(_SPARK_CHARS)))
        out.append(_SPARK_CHARS[idx])
    return "".join(out)


def _extract_wp(result: dict[str, Any]) -> tuple[float | None, str]:
    """Extract (win_rate, source) from any search_play/search_bid/search_double result."""
    if isinstance(result.get("win_rate"), (int, float)):
        return float(result["win_rate"]), str(result.get("win_rate_source") or result.get("strategy_used") or "")
    cands = result.get("candidates") or []
    if cands:
        c0 = cands[0]
        if isinstance(c0.get("search_wp"), (int, float)):
            return float(c0["search_wp"]), str(result.get("strategy_used") or "search")
        if isinstance(c0.get("win_rate"), (int, float)):
            return float(c0["win_rate"]), str(result.get("strategy_used") or "search")
        if isinstance(c0.get("est_wp"), (int, float)):
            return float(c0["est_wp"]), "resnet_est"
        if isinstance(c0.get("base_score"), (int, float)):
            s = max(-1.0, min(1.0, float(c0["base_score"])))
            return round(1.0 / (1.0 + math.exp(-12.0 * s)), 4), "resnet_est"
    stats = result.get("stats") or {}
    if isinstance(stats.get("win_rate"), (int, float)):
        return float(stats["win_rate"]), str(result.get("strategy_used") or "search")
    return None, ""


def _format_delta(wp: float, prev_wp: float | None, use_color: bool) -> str:
    if prev_wp is None:
        return ""
    diff_pp = (wp - prev_wp) * 100.0
    if diff_pp >= 0.05:
        return " " + _style(f"(+{diff_pp:.1f}% ▲)", _ANSI_GREEN, use_color)
    if diff_pp <= -0.05:
        return " " + _style(f"({diff_pp:.1f}% ▼)", _ANSI_RED, use_color)
    return " " + _style("(±0.0%)", _ANSI_DIM, use_color)


def _format_wp_badge(
    wp: float | None,
    prev_wp: float | None,
    source: str,
    use_color: bool,
) -> str:
    if wp is None:
        return ""
    pct = wp * 100.0
    prefix = "~" if source.endswith("_est") else ""
    wp_str = _style(f"WP {prefix}{pct:.1f}%", _wp_color(wp), use_color)
    exact_tag = " " + _style("★exact", _ANSI_MAGENTA, use_color) if source == "endgame_exact" else ""
    delta_str = _format_delta(wp, prev_wp, use_color)
    bar_str = _render_wp_bar(wp, width=10, use_color=use_color)
    return f"{wp_str}{exact_tag}{delta_str}  {bar_str}"


def _format_telemetry_tag(result: dict[str, Any], use_color: bool) -> str:
    strat = str(result.get("strategy_used", ""))
    stats = result.get("stats", {}) or {}
    ms = stats.get("elapsed_ms")
    worlds = stats.get("worlds_evaluated", 0)
    short_strat = {
        "pimc_rollout": "pimc",
        "endgame_exact": "endgame",
        "base_resnet": "resnet",
        "forced_single_legal": "forced",
        "mc_bid_rollout": "mc_bid",
        "bid17_net_fast": "bid17",
        "sl_fast": "sl",
        "mc_double_rollout": "mc_double",
        "double20_net_fast": "double20",
        "fast_heuristic": "fast",
    }.get(strat, strat)
    parts: list[str] = []
    if short_strat:
        parts.append(short_strat)
    if worlds:
        parts.append(f"{worlds}w")
    if isinstance(ms, (int, float)):
        parts.append(f"{ms:.0f}ms")
    if not parts:
        return ""
    return _style(" · ".join(parts), _ANSI_DIM, use_color)


@dataclass
class _SessionSnapshot:
    my_pos: str
    hand: list[int]
    three_landlord_cards: list[int]
    played_cards: dict[str, list[int]]
    action_seq: list[tuple[str, list[int]]]
    cards_left: dict[str, int]
    current_turn: str
    bomb_count: int
    base_score: int
    multipliers: dict[str, int]
    max_multiplier: int | None
    landlord_moves_count: int
    peasant_moves_count: int
    game_over: bool
    winner: str | None
    last_ai_result: dict[str, Any] | None
    wp_history: list[float] = field(default_factory=list)
    initial_hand: list[int] = field(default_factory=list)
    ai_turn_details: dict[int, dict[str, Any]] = field(default_factory=dict)
    belief_turn_details: dict[int, dict[str, Any]] = field(default_factory=dict)
    ply_observations: dict[int, dict[str, Any]] = field(default_factory=dict)
    revealed_remaining: dict[str, list[int]] | None = None
    reveal_source: str | None = None

    def terminal_result(self) -> tuple[float, str]:
        """Use the same seat score and spring tag in the HUD, terminal and replay."""
        assert self.winner is not None
        scores = classic_terminal_score(
            winner=self.winner, bomb_count=self.bomb_count, landlord_moves=self.landlord_moves_count,
            peasant_moves=self.peasant_moves_count, base_score=self.base_score,
            multipliers=self.multipliers, max_multiplier=self.max_multiplier,
        )
        tag = ""
        if self.winner == "landlord" and self.peasant_moves_count == 0:
            tag = "SPRING"
        elif self.winner == "peasants" and self.landlord_moves_count == 1:
            tag = "ANTI-SPRING"
        return scores[self.my_pos], tag


_ENGINE_VERSION: str | None = None


def _engine_version() -> str:
    """Git description of the running code, so a saved game can be traced to an engine version."""
    global _ENGINE_VERSION
    if _ENGINE_VERSION is None:
        import subprocess
        from pathlib import Path as _Path

        try:
            _ENGINE_VERSION = subprocess.run(
                ["git", "describe", "--tags", "--always", "--dirty"],
                cwd=_Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        except Exception:
            _ENGINE_VERSION = "unknown"
    return _ENGINE_VERSION


class InteractiveSession:
    """Stateful Dou Dizhu session supporting concise turn-by-turn terminal play."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        budget: float = 1.0,
        workers: int = 4,
        top_k: int = 6,
        mode: str = "auto",
        rollout_policy: str = "adp",
        verbose: bool = False,
        show_wp: bool = True,
        use_color: bool = False,
        card_format: str = "compact",
        live_file: Any = None,
        games_dir: Any = None,
        trajectory_dir: Any = None,
        belief_summary_samples: int = DEFAULT_BELIEF_SUMMARY_SAMPLES,
        belief_summary_fn: Callable[[GameState], dict[str, Any] | None] | None = None,
        source: str | None = None,
        seed: int | None = None,
        play_fn: Callable[..., dict[str, Any]] | None = None,
        bid_fn: Callable[..., dict[str, Any]] | None = None,
        double_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        from pathlib import Path as _Path

        self.registry = registry
        self.budget = validate_budget(budget)
        self.workers = int(workers)
        self.top_k = int(top_k)
        self.mode = str(mode)
        self.rollout_policy = str(rollout_policy)
        self.verbose = bool(verbose)
        self.show_wp = bool(show_wp)
        self.use_color = bool(use_color)
        self.card_format = str(card_format)
        self.live_file = _Path(live_file).expanduser() if live_file is not None else None
        self.games_dir = _Path(games_dir).expanduser() if games_dir is not None else None
        self.trajectory_dir = (
            _Path(trajectory_dir).expanduser() if trajectory_dir is not None else None
        )
        self.belief_summary_samples = int(belief_summary_samples)
        self._belief_summary_fn = belief_summary_fn
        self.source = source
        self.seed = seed
        self._play_fn = play_fn
        self._bid_fn = bid_fn
        self._double_fn = double_fn

        self._active: bool = False
        self._state: _SessionSnapshot | None = None
        self._history: list[_SessionSnapshot] = []
        self._last_event: str = "idle"
        self._last_play_meta: dict[str, Any] | None = None
        self._last_bid_meta: dict[str, Any] | None = None
        self._last_double_meta: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._pending_bids: list[dict[str, Any]] = []
        self._pending_double: dict[str, Any] | None = None
        self._game_bids: list[dict[str, Any]] = []
        self._game_double: dict[str, Any] | None = None
        self._game_events: list[dict[str, Any]] = []
        self._game_started_at: float | None = None
        self._game_saved: bool = False
        self._game_path: Any = None
        self._trajectory_path: Any = None
        self._game_result: dict[str, Any] | None = None
        self._save_warned: bool = False
        self._trajectory_save_warned: bool = False
        self.last_saved_game: Any = None
        self.last_saved_trajectory: Any = None

    def export_live_payload(self) -> dict[str, Any]:
        """Build a JSON-serializable snapshot for `doudizhu-ai watch`."""
        import time as _time

        payload: dict[str, Any] = {
            "updated_at": _time.time(),
            "event": self._last_event,
            "active": self.active,
            "budget": self.budget,
            "root_blend": self.registry.root_student is not None,
            "workers": self.workers,
            "last_play": self._last_play_meta,
            "last_bid": self._last_bid_meta,
            "last_double": self._last_double_meta,
            "last_error": self._last_error,
        }
        if self.active and self._state is not None:
            s = self._state
            last_move, last_pos = _infer_last_move(s.action_seq, s.current_turn)
            waiting = [SHORT_POS_NAME[p] for p in self._seats_until_my_turn(s)]
            turn_status = (
                f"game over ({s.winner})"
                if s.game_over
                else (f"waiting: {', '.join(waiting)}" if waiting else "your turn")
            )
            unseen = compute_unseen_cards(s.hand, s.played_cards)
            payload.update(
                {
                    "my_pos": SHORT_POS_NAME[s.my_pos],
                    "turn_status": turn_status,
                    "cards_left": dict(s.cards_left),
                    "hand": list(s.hand),
                    "unseen": list(unseen),
                    "three_landlord_cards": list(s.three_landlord_cards),
                    "bomb_count": s.bomb_count,
                    "base_score": s.base_score,
                    "last_move": list(last_move),
                    "last_move_pos": SHORT_POS_NAME[last_pos] if last_pos else None,
                    "wp_history": list(s.wp_history),
                    "game_over": s.game_over,
                    "winner": s.winner,
                }
            )
            if s.game_over and s.winner is not None:
                payload["my_score"], payload["spring_tag"] = s.terminal_result()
        return payload

    def _publish_live(self) -> None:
        if self.live_file is None:
            return
        try:
            from doudizhu_ai.ui import write_live_snapshot

            write_live_snapshot(self.live_file, self.export_live_payload())
        except Exception:
            pass

    def _save_current_game(self, end_reason: str = "completed") -> Any:
        """Persist the current round as a replay JSON for failure-mode analysis.

        Each game owns one file. Later saves replace it, so an `undo` after the last move or a
        late `result` corrects the record instead of leaving a stale one.
        """
        if self.games_dir is None or self._state is None:
            return None
        s = self._state
        if not s.action_seq and self._game_path is None and self._game_result is None and end_reason != "completed":
            return None
        try:
            import datetime as _dt
            import json as _json
            import time as _time

            self.games_dir.mkdir(parents=True, exist_ok=True)
            now = _dt.datetime.now()
            my_score: float | None = None
            we_won: bool | None = None
            spring_tag = ""
            if s.game_over and s.winner is not None:
                my_score, spring_tag = s.terminal_result()
                we_won = my_score > 0.0
                outcome_tag = "win" if we_won else "loss"
            else:
                outcome_tag = "in_progress" if end_reason == "in_progress" else "aborted"

            turns = []
            for idx, (pos, move) in enumerate(s.action_seq):
                entry: dict[str, Any] = {
                    "ply": idx + 1,
                    "pos": SHORT_POS_NAME[pos],
                    "cards": list(move),
                    "compact": format_compact(move) if move else "PASS",
                    "source": "opponent" if pos != s.my_pos else "me_override",
                }
                ai_det = s.ai_turn_details.get(idx)
                if ai_det is not None:
                    entry["source"] = "ai"
                    entry.update(ai_det)
                turns.append(entry)

            record = {
                "schema": "doudizhu_game_log.v1",
                "started_at": self._game_started_at,
                "saved_at": _time.time(),
                "saved_iso": now.isoformat(timespec="seconds"),
                "end_reason": end_reason,
                "source": self.source,
                "engine": _engine_version(),
                "budget_sec": self.budget,
                "search": {
                    "mode": self.mode,
                    "workers": self.workers,
                    "top_k": self.top_k,
                    "rollout_policy": self.rollout_policy,
                    "root_blend": self.registry.root_student is not None,
                    "seed": self.seed,
                },
                "position": SHORT_POS_NAME[s.my_pos],
                "initial_hand": list(s.initial_hand),
                "initial_hand_compact": format_compact(s.initial_hand),
                "three_landlord_cards": list(s.three_landlord_cards),
                "three_landlord_cards_compact": format_compact(s.three_landlord_cards),
                "bids": list(self._game_bids),
                "double": self._game_double,
                "outcome": {
                    "game_over": s.game_over,
                    "winner": s.winner,
                    "we_won": we_won,
                    "my_score": my_score,
                    "bombs": s.bomb_count,
                    "spring_tag": spring_tag,
                    "cards_left": {SHORT_POS_NAME[p]: s.cards_left[p] for p in POSITIONS},
                    "total_plies": len(s.action_seq),
                },
                "table_result": self._game_result,
                "wp_history": list(s.wp_history),
                "turns": turns,
                "events": list(self._game_events),
            }
            started = _dt.datetime.fromtimestamp(self._game_started_at or _time.time())
            stamp = started.strftime("%Y%m%d_%H%M%S")
            base_name = f"{stamp}_{SHORT_POS_NAME[s.my_pos]}_{outcome_tag}"
            old_path = self._game_path
            path = self.games_dir / f"{base_name}.json"
            seq_i = 1
            while path != old_path and path.exists():
                path = self.games_dir / f"{base_name}_{seq_i}.json"
                seq_i += 1
            tmp = path.with_suffix(".tmp")
            tmp.write_text(_json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
            self._game_path = path
            if old_path is not None and old_path != path:
                old_path.unlink(missing_ok=True)
            self._game_saved = end_reason != "in_progress"
            self.last_saved_game = path
            return path
        except Exception as exc:
            if not self._save_warned:
                self._save_warned = True
                print(f"WARNING: could not save game replay to {self.games_dir}: {exc}", file=sys.stderr)
            return None

    def _save_current_trajectory(self, end_reason: str = "completed") -> Any:
        """Persist the current round as a `doudizhu_trajectory.v1` JSON file when enabled."""
        if self.trajectory_dir is None or self._state is None:
            return None
        s = self._state
        if (
            not s.action_seq
            and self._trajectory_path is None
            and self._game_result is None
            and s.revealed_remaining is None
            and end_reason != "completed"
        ):
            return None
        try:
            record = build_trajectory_record(
                my_pos=s.my_pos,
                initial_hand=s.initial_hand,
                three_landlord_cards=s.three_landlord_cards,
                played_cards=s.played_cards,
                action_seq=s.action_seq,
                cards_left=s.cards_left,
                bomb_count=s.bomb_count,
                base_score=s.base_score,
                multipliers=s.multipliers,
                max_multiplier=s.max_multiplier,
                landlord_moves_count=s.landlord_moves_count,
                peasant_moves_count=s.peasant_moves_count,
                game_over=s.game_over,
                winner=s.winner,
                wp_history=s.wp_history,
                ai_turn_details=s.ai_turn_details,
                belief_turn_details=s.belief_turn_details,
                ply_observations=s.ply_observations,
                revealed_remaining=s.revealed_remaining,
                reveal_source=s.reveal_source,
                bids=self._game_bids,
                double=self._game_double,
                events=self._game_events,
                table_result=self._game_result,
                started_at=self._game_started_at,
                end_reason=end_reason,
                source=self.source,
                engine_version=_engine_version(),
                budget_sec=self.budget,
                search_config={
                    "mode": self.mode,
                    "workers": self.workers,
                    "top_k": self.top_k,
                    "rollout_policy": self.rollout_policy,
                    "root_blend": self.registry.root_student is not None,
                    "seed": self.seed,
                },
            )
            path = write_trajectory_atomic(
                record,
                trajectory_dir=self.trajectory_dir,
                old_path=self._trajectory_path,
            )
            self._trajectory_path = path
            self.last_saved_trajectory = path
            if self.games_dir is None:
                self._game_saved = end_reason != "in_progress"
            return path
        except Exception as exc:
            if not self._trajectory_save_warned:
                self._trajectory_save_warned = True
                print(
                    f"WARNING: could not save trajectory to {self.trajectory_dir}: {exc}",
                    file=sys.stderr,
                )
            return None

    def _save_outputs(self, end_reason: str = "completed") -> None:
        self._save_current_game(end_reason)
        self._save_current_trajectory(end_reason)

    def _autosave(self) -> None:
        """Save after every command, so an interrupted process loses at most the current command."""
        if self._state is None:
            return
        finished = self._state.game_over and self._state.winner is not None
        self._save_outputs("completed" if finished else "in_progress")

    def _cmd_result(self, tokens: list[str]) -> list[str]:
        """Record the real table score, which includes the bidding and doubling multipliers."""
        if self._state is None:
            return ["ERR no game to score. Enter 'result' before 'reset' or the next 'new'."]
        if not tokens:
            return ["ERR usage: result <score> [note]"]
        try:
            score = float(tokens[0])
        except ValueError:
            return [f"ERR invalid score: {tokens[0]!r}"]
        if not math.isfinite(score):
            return [f"ERR invalid score: {tokens[0]!r}"]
        self._game_result = {"score": score, "note": " ".join(tokens[1:])}
        return [f"OK result {score:+g}"]

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active and self._state is not None

    def _push_history(self) -> None:
        if self._state is not None:
            self._history.append(copy.deepcopy(self._state))

    def _current_rival_move(self, snap: _SessionSnapshot) -> tuple[list[int], str | None]:
        return _infer_last_move(snap.action_seq, snap.current_turn)

    def _build_game_state(self, snap: _SessionSnapshot) -> GameState:
        last_move, last_move_pos = _infer_last_move(snap.action_seq, snap.my_pos)
        return GameState(
            position=snap.my_pos,
            hand=list(snap.hand),
            three_landlord_cards=list(snap.three_landlord_cards),
            played_cards={p: list(snap.played_cards[p]) for p in POSITIONS},
            action_seq=[(p, list(a)) for p, a in snap.action_seq],
            cards_left=dict(snap.cards_left),
            last_move=last_move,
            last_move_pos=last_move_pos,
            bomb_count=snap.bomb_count,
            base_score=snap.base_score,
            multipliers=dict(snap.multipliers),
            bid_history=[],
            max_multiplier=snap.max_multiplier,
            landlord_moves_count=snap.landlord_moves_count,
            peasant_moves_count=snap.peasant_moves_count,
        )

    def _seats_until_my_turn(self, snap: _SessionSnapshot) -> list[str]:
        seats: list[str] = []
        pos = snap.current_turn
        while pos != snap.my_pos:
            seats.append(pos)
            pos = NEXT_POS[pos]
            if len(seats) >= 3:
                break
        return seats

    def _apply_move_to_snap(self, snap: _SessionSnapshot, pos: str, move: list[int]) -> None:
        """Validate and apply a single move for `pos` onto `snap` in place."""
        if snap.game_over:
            raise ValueError(f"Game is already over ({snap.winner} won). Use 'new' or 'undo'.")
        if pos != snap.current_turn:
            raise ValueError(
                f"Expected move for {SHORT_POS_NAME[snap.current_turn]}, not {SHORT_POS_NAME[pos]}"
            )

        sorted_move = sorted(move)
        rival_move, _ = self._current_rival_move(snap)
        ok, reason = is_move_legal_against(sorted_move, rival_move)
        if not ok:
            raise ValueError(f"[{SHORT_POS_NAME[pos]}] {reason}")

        if pos == snap.my_pos:
            if sorted_move:
                snap.hand = _remove_cards(snap.hand, sorted_move)
                snap.cards_left[pos] = len(snap.hand)
        else:
            if len(sorted_move) > snap.cards_left[pos]:
                raise ValueError(
                    f"[{SHORT_POS_NAME[pos]}] played {len(sorted_move)} cards "
                    f"but only has {snap.cards_left[pos]} left"
                )
            if sorted_move:
                # Verify opponent's played cards exist in the remaining unseen card pool.
                unseen_counts = collections.Counter(
                    compute_unseen_cards(snap.hand, snap.played_cards)
                )
                for c in sorted_move:
                    if unseen_counts[c] <= 0:
                        raise ValueError(
                            f"[{SHORT_POS_NAME[pos]}] card {CARD_TO_STR[c]} is not available "
                            f"in unseen deck (deck overflow / misread)"
                        )
                    unseen_counts[c] -= 1
                snap.cards_left[pos] -= len(sorted_move)

        if sorted_move:
            snap.played_cards[pos].extend(sorted_move)
            if is_bomb_or_rocket(sorted_move):
                snap.bomb_count += 1
            if pos == "landlord":
                snap.landlord_moves_count += 1
            else:
                snap.peasant_moves_count += 1

        if sorted_move and pos != snap.my_pos and "landlord" not in (pos, snap.my_pos):
            validate_visible_cards(snap.my_pos, snap.hand, snap.three_landlord_cards,
                                   snap.played_cards, snap.cards_left)
        snap.action_seq.append((pos, sorted_move))
        snap.revealed_remaining = None
        snap.reveal_source = None

        # Check terminal
        if snap.cards_left[pos] == 0:
            snap.game_over = True
            snap.winner = "landlord" if pos == "landlord" else "peasants"
        else:
            snap.current_turn = NEXT_POS[pos]

    def _record_pre_move_trajectory(self, snap: _SessionSnapshot, pos: str) -> None:
        """Capture pre-move observation and belief summary for trajectory saving."""
        if self.trajectory_dir is None:
            return
        ply_idx = len(snap.action_seq)
        last_move, last_pos = _infer_last_move(snap.action_seq, snap.current_turn)
        rem_bottom = (
            sorted(
                (
                    collections.Counter(snap.three_landlord_cards)
                    - collections.Counter(snap.played_cards["landlord"])
                ).elements()
            )
            if snap.three_landlord_cards
            else []
        )
        snap.ply_observations[ply_idx] = {
            "my_hand": list(snap.hand),
            "played_cards": {p: list(snap.played_cards[p]) for p in POSITIONS},
            "cards_left": dict(snap.cards_left),
            "last_move": list(last_move),
            "last_move_pos": last_pos,
            "remaining_bottom": rem_bottom,
            "bomb_count": snap.bomb_count,
        }
        if pos == snap.my_pos:
            state = self._build_game_state(snap)
            if self._belief_summary_fn is not None:
                summary = self._belief_summary_fn(state)
            else:
                turn_seed = (
                    (int(self.seed) + ply_idx * 1009)
                    if self.seed is not None
                    else None
                )
                summary = summarize_belief_prediction(
                    state,
                    n_samples=self.belief_summary_samples,
                    seed=turn_seed,
                )
            if summary is not None:
                snap.belief_turn_details[ply_idx] = summary

    def _maybe_auto_infer_reveal(self, snap: _SessionSnapshot) -> None:
        """Auto-populate revealed opponent hands when an opponent wins with 0 cards left."""
        if not snap.game_over or snap.revealed_remaining is not None:
            return
        has_sync = any(e.get("cmd") == "sync" for e in self._game_events)
        inferred = auto_infer_remaining_hands(
            my_pos=snap.my_pos,
            my_hand=snap.hand,
            three_landlord_cards=snap.three_landlord_cards,
            played_cards=snap.played_cards,
            cards_left=snap.cards_left,
            has_sync=has_sync,
        )
        if inferred is not None:
            snap.revealed_remaining = inferred
            snap.reveal_source = "auto_opponent_win"

    def _run_ai_play(self, snap: _SessionSnapshot, budget_override: float | None = None) -> dict[str, Any]:
        state = self._build_game_state(snap)
        budget = self.budget if budget_override is None else float(budget_override)
        search_play = self._play_fn
        if search_play is None:
            from doudizhu_ai.search import search_play

        return search_play(
            state=state,
            registry=self.registry,
            budget_sec=budget,
            top_k=self.top_k,
            workers=self.workers,
            mode=self.mode,
            rollout_policy=self.rollout_policy,
            seed=self.seed,
        )

    def _bid_double_budget(self, override: float | None) -> float:
        """Prefer instant Bid17Net and Double20Net decisions unless a budget was specified."""
        if override is not None:
            return float(override)
        if hasattr(self.registry, "has_bid_double") and self.registry.has_bid_double():
            return 0.0
        return self.budget

    def _run_ai_bid(
        self,
        hand17: list[int],
        seat: str,
        bid_history: list[dict[str, Any]],
        rule_mode: str,
        budget_override: float | None = None,
    ) -> dict[str, Any]:
        budget = self._bid_double_budget(budget_override)
        search_bid = self._bid_fn
        if search_bid is None:
            from doudizhu_ai.search import search_bid

        return search_bid(
            hand17=hand17,
            position=seat,
            bid_history=bid_history,
            rule_mode=rule_mode,
            registry=self.registry,
            budget_sec=budget,
            workers=self.workers,
            seed=self.seed,
        )

    def _run_ai_double(self, state: GameState, budget_override: float | None = None) -> dict[str, Any]:
        budget = self._bid_double_budget(budget_override)
        search_double = self._double_fn
        if search_double is None:
            from doudizhu_ai.search import search_double

        return search_double(
            state=state,
            registry=self.registry,
            budget_sec=budget,
            workers=self.workers,
            seed=self.seed,
        )

    def _format_verbose_play(self, result: dict[str, Any]) -> str:
        strat = result.get("strategy_used", "?")
        stats = result.get("stats", {}) or {}
        ms = stats.get("elapsed_ms", 0.0)
        sims = stats.get("simulations_run", 0)
        worlds = stats.get("worlds_evaluated", 0)
        nodes = stats.get("nodes_searched", 0)
        cands = result.get("candidates", []) or []
        top_parts: list[str] = []
        for c in cands[:3]:
            lbl = c.get("compact") or "PASS"
            adp = c.get("search_adp")
            adp_s = f"{adp:+.2f}" if isinstance(adp, (int, float)) else "?"
            c_wp = c.get("search_wp") if isinstance(c.get("search_wp"), (int, float)) else c.get("est_wp")
            if isinstance(c_wp, (int, float)):
                top_parts.append(f"{lbl}({c_wp * 100:.0f}% {adp_s})")
            else:
                top_parts.append(f"{lbl}({adp_s})")
        extra = f"nodes={nodes}" if nodes else f"sims={sims} w={worlds}"
        line = f"# {strat} {ms:.0f}ms {extra} | top: {' '.join(top_parts)}"
        return _style(line, _ANSI_DIM, self.use_color)

    def _format_game_over(self, snap: _SessionSnapshot) -> str:
        my_score, tag = snap.terminal_result()
        spring_tag = f" {tag}" if tag else ""
        color = _ANSI_BOLD_GREEN if my_score > 0 else _ANSI_BOLD_RED
        text = (
            f"GAME OVER {snap.winner} win{spring_tag} "
            f"(bombs={snap.bomb_count} my_score={my_score:+.0f})"
        )
        return _style(text, color, self.use_color)

    def _compute_and_apply_my_turn(
        self,
        snap: _SessionSnapshot,
        budget_override: float | None = None,
    ) -> list[str]:
        result = self._run_ai_play(snap, budget_override=budget_override)
        best = result["best_action"]
        move = list(best["cards"]) if isinstance(best.get("cards"), list) and (
            not best["cards"] or isinstance(best["cards"][0], int)
        ) else parse_cards(best.get("compact", best.get("cards", [])))

        prev_wp = snap.wp_history[-1] if snap.wp_history else None
        wp, wp_src = _extract_wp(result)
        if wp is not None:
            snap.wp_history.append(wp)

        ply_idx = len(snap.action_seq)
        self._record_pre_move_trajectory(snap, snap.my_pos)
        self._apply_move_to_snap(snap, snap.my_pos, move)
        self._maybe_auto_infer_reveal(snap)
        stats = result.get("stats", {}) or {}
        cands_summary = [
            {
                "compact": c.get("compact") or (format_compact(c.get("cards", [])) if c.get("cards") else "PASS"),
                "base_score": c.get("base_score"),
                "resnet_score": c.get("resnet_score"),
                "search_adp": c.get("search_adp"),
                "search_wp": c.get("search_wp"),
            }
            for c in (result.get("candidates") or [])[:4]
        ]
        snap.ai_turn_details[ply_idx] = {
            "budget_sec": self.budget if budget_override is None else budget_override,
            "budget_override_sec": budget_override,
            "strategy": result.get("strategy_used", ""),
            "wp": wp,
            "wp_source": wp_src,
            "elapsed_ms": stats.get("elapsed_ms"),
            "worlds_evaluated": stats.get("worlds_evaluated", 0),
            "simulations_run": stats.get("simulations_run", 0),
            "candidates": cands_summary,
        }
        snap.last_ai_result = result
        self._last_event = "play"
        self._last_play_meta = {
            "move": list(move),
            "wp": wp,
            "prev_wp": prev_wp,
            "wp_source": wp_src,
            "result": result,
        }

        raw_play = format_play_line(move, self.card_format)
        play_styled = _style(
            raw_play,
            _ANSI_BOLD_CYAN if move else _ANSI_BOLD_YELLOW,
            self.use_color,
        )
        if self.show_wp and wp is not None:
            badge = _format_wp_badge(wp, prev_wp, wp_src, self.use_color)
            tele = _format_telemetry_tag(result, self.use_color)
            suffix = f"   {badge}" + (f"  {tele}" if tele else "")
            main_line = play_styled + suffix
        else:
            main_line = play_styled

        lines = [main_line]
        if self.verbose:
            lines.append(self._format_verbose_play(result))
        if snap.game_over:
            self._save_outputs("completed")
            lines.append(self._format_game_over(snap))
        return lines

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------
    def _cmd_new(self, tokens: list[str]) -> list[str]:
        # Syntax: new <pos> <hand> [bottom3] [--wait]
        wait_only = False
        args: list[str] = []
        for tok in tokens:
            if tok in ("--wait", "wait"):
                wait_only = True
            else:
                args.append(tok)

        if len(args) < 2 or len(args) > 3:
            return ["ERR usage: new <landlord|down|up> <hand> [bottom3] [--wait]"]

        pos = parse_position(args[0])
        hand = parse_cards(args[1])
        bottom3 = parse_cards(args[2]) if len(args) == 3 else []

        expected_n = INITIAL_HAND_SIZES[pos]
        if len(hand) != expected_n:
            return [
                f"ERR {SHORT_POS_NAME[pos]} hand must have {expected_n} cards, got {len(hand)}"
            ]

        if bottom3 and len(bottom3) != 3:
            return [f"ERR bottom3 must have 3 cards, got {len(bottom3)}"]
        validate_visible_cards(pos, hand, bottom3, {p: [] for p in POSITIONS}, INITIAL_HAND_SIZES)

        if self._state is not None and not self._game_saved:
            self._save_outputs("aborted")

        import time as _time

        snap = _SessionSnapshot(
            my_pos=pos,
            hand=hand,
            three_landlord_cards=bottom3,
            played_cards={p: [] for p in POSITIONS},
            action_seq=[],
            cards_left=dict(INITIAL_HAND_SIZES),
            current_turn="landlord",
            bomb_count=0,
            base_score=1,
            multipliers={p: 1 for p in POSITIONS},
            max_multiplier=None,
            landlord_moves_count=0,
            peasant_moves_count=0,
            game_over=False,
            winner=None,
            last_ai_result=None,
            initial_hand=list(hand),
        )

        self._history.clear()
        self._state = snap
        self._active = True
        self._game_started_at = _time.time()
        self._game_saved = False
        self._game_path = None
        self._trajectory_path = None
        self._game_result = None
        self._game_bids = list(self._pending_bids)
        self._game_double = self._pending_double
        self._pending_bids.clear()
        self._pending_double = None
        self._game_events = []

        if pos == "landlord" and not wait_only:
            self._push_history()
            return self._compute_and_apply_my_turn(snap)

        waiting = " ".join(SHORT_POS_NAME[s] for s in self._seats_until_my_turn(snap))
        if not waiting:
            return [f"OK {SHORT_POS_NAME[pos]} ({len(hand)} cards) | ready (type 'go' or 'double')"]
        return [f"OK {SHORT_POS_NAME[pos]} ({len(hand)} cards) | waiting: {waiting}"]

    def _cmd_opponent_moves(self, tokens: list[str]) -> list[str]:
        if not self.active or self._state is None:
            return ["ERR no active game. Start with: new <landlord|down|up> <hand> [bottom3]"]
        if self._state.game_over:
            return [f"ERR game over ({self._state.winner} won). Start a new game with 'new' or 'undo'."]

        if self._state.current_turn == self._state.my_pos:
            return ["ERR it is already your turn. Type 'go' to play or 'me <cards>' to play manually."]

        seats_needed = self._seats_until_my_turn(self._state)
        if len(tokens) > len(seats_needed):
            need_str = " ".join(SHORT_POS_NAME[s] for s in seats_needed)
            return [
                f"ERR expected at most {len(seats_needed)} move(s) ({need_str}), got {len(tokens)}"
            ]

        # Atomic transaction on a candidate copy so any error leaves state untouched.
        candidate = copy.deepcopy(self._state)
        for tok in tokens:
            move = parse_move_token(tok)
            self._record_pre_move_trajectory(candidate, candidate.current_turn)
            self._apply_move_to_snap(candidate, candidate.current_turn, move)
            if candidate.game_over:
                self._maybe_auto_infer_reveal(candidate)
                self._push_history()
                self._state = candidate
                self._save_outputs("completed")
                return [self._format_game_over(candidate)]

        # Commit opponent moves (save pre-turn snapshot so `undo` reverts the entire round).
        self._push_history()
        self._state = candidate

        if candidate.current_turn == candidate.my_pos:
            return self._compute_and_apply_my_turn(candidate)

        remaining = " ".join(SHORT_POS_NAME[s] for s in self._seats_until_my_turn(candidate))
        return [f"WAIT {remaining}"]

    def _cmd_go(self, tokens: list[str]) -> list[str]:
        if not self.active or self._state is None:
            return ["ERR no active game."]
        if self._state.game_over:
            return [f"ERR game over ({self._state.winner} won)."]
        budget_override = validate_budget(tokens[0]) if tokens else None
        if self._state.current_turn != self._state.my_pos:
            waiting = " ".join(SHORT_POS_NAME[s] for s in self._seats_until_my_turn(self._state))
            return [f"ERR not your turn (waiting for: {waiting}). Use 'rethink' to recompute last move."]
        self._push_history()
        return self._compute_and_apply_my_turn(self._state, budget_override=budget_override)

    def _cmd_rethink(self, tokens: list[str]) -> list[str]:
        if not self.active or self._state is None:
            return ["ERR no active game."]
        budget_override = validate_budget(tokens[0]) if tokens else None

        # If it's currently our turn, just compute.
        if self._state.current_turn == self._state.my_pos and not self._state.game_over:
            self._push_history()
            return self._compute_and_apply_my_turn(self._state, budget_override=budget_override)

        # Otherwise rewind our last auto-applied move and re-search with new budget.
        if not self._state.action_seq or self._state.action_seq[-1][0] != self._state.my_pos:
            return ["ERR cannot rethink: last move was not yours (use 'undo' first)."]

        rewound = self._rewind_last_action(copy.deepcopy(self._state))
        self._push_history()
        self._state = rewound
        return self._compute_and_apply_my_turn(self._state, budget_override=budget_override)

    def _rewind_last_action(self, snap: _SessionSnapshot) -> _SessionSnapshot:
        """Undo a single action from `snap.action_seq`."""
        ply_idx = len(snap.action_seq) - 1
        snap.ai_turn_details.pop(ply_idx, None)
        snap.belief_turn_details.pop(ply_idx, None)
        snap.ply_observations.pop(ply_idx, None)
        snap.revealed_remaining = None
        snap.reveal_source = None
        pos, move = snap.action_seq.pop()
        if move:
            # Remove from end of played_cards[pos]
            played = snap.played_cards[pos]
            del played[len(played) - len(move) :]
            if is_bomb_or_rocket(move):
                snap.bomb_count = max(0, snap.bomb_count - 1)
            if pos == "landlord":
                snap.landlord_moves_count = max(0, snap.landlord_moves_count - 1)
            else:
                snap.peasant_moves_count = max(0, snap.peasant_moves_count - 1)
            if pos == snap.my_pos:
                snap.hand = sorted(snap.hand + move)
                snap.cards_left[pos] = len(snap.hand)
            else:
                snap.cards_left[pos] += len(move)
        if pos == snap.my_pos and snap.wp_history:
            snap.wp_history.pop()
        snap.current_turn = pos
        snap.game_over = False
        snap.winner = None
        return snap

    def _cmd_me(self, tokens: list[str]) -> list[str]:
        """Override our last auto-played move (or play manually when it is our turn)."""
        if not self.active or self._state is None:
            return ["ERR no active game."]
        if not tokens:
            return ["ERR usage: me <cards|pass>"]

        move = parse_move_token(" ".join(tokens))
        candidate = copy.deepcopy(self._state)

        if candidate.current_turn == candidate.my_pos and not candidate.game_over:
            pass
        elif candidate.action_seq and candidate.action_seq[-1][0] == candidate.my_pos:
            candidate = self._rewind_last_action(candidate)
        else:
            return ["ERR cannot override: not your turn and last action was not yours."]

        self._record_pre_move_trajectory(candidate, candidate.my_pos)
        self._apply_move_to_snap(candidate, candidate.my_pos, move)
        self._maybe_auto_infer_reveal(candidate)
        self._push_history()
        self._state = candidate
        lines = [f"OK me {format_play_line(move, self.card_format)}"]
        if candidate.game_over:
            lines.append(self._format_game_over(candidate))
        return lines

    def _cmd_undo(self, tokens: list[str]) -> list[str]:
        if not self.active or self._state is None:
            return ["ERR no active game."]
        steps = 1
        if tokens:
            try:
                steps = int(tokens[0])
            except ValueError:
                return [f"ERR invalid undo count: {tokens[0]!r}"]
            if steps < 1:
                return ["ERR undo count must be >= 1"]

        if not self._history:
            return ["ERR nothing to undo"]

        actual = min(steps, len(self._history))
        for _ in range(actual):
            self._state = self._history.pop()

        assert self._state is not None
        waiting = " ".join(SHORT_POS_NAME[s] for s in self._seats_until_my_turn(self._state))
        turn_note = f"waiting: {waiting}" if waiting else "your turn (type 'go' or 'me <cards>')"
        return [
            f"OK undo {actual} | {turn_note} | "
            f"L={self._state.cards_left['landlord']} "
            f"D={self._state.cards_left['landlord_down']} "
            f"U={self._state.cards_left['landlord_up']} | "
            f"HAND({len(self._state.hand)}): {format_compact(self._state.hand)}"
        ]

    def _cmd_sync(self, tokens: list[str]) -> list[str]:
        """Emergency state resync: sync <my_hand> [L=n] [D=n] [U=n] [last=<pos>:<cards>|lead]"""
        if not self.active or self._state is None:
            return ["ERR no active game."]
        if not tokens:
            return ["ERR usage: sync <my_hand> [L=n] [D=n] [U=n] [lead]"]

        candidate = copy.deepcopy(self._state)
        for tok in tokens:
            low = tok.lower()
            if low == "lead":
                if not self._current_rival_move(candidate)[0]:
                    continue
                candidate.action_seq.append((NEXT_POS[candidate.current_turn], []))
                candidate.action_seq.append((NEXT_POS[NEXT_POS[candidate.current_turn]], []))
            elif "=" in tok:
                k, v = tok.split("=", 1)
                pos = parse_position(k)
                cnt = int(v)
                if cnt < 0 or cnt > INITIAL_HAND_SIZES[pos]:
                    return [f"ERR invalid card count {k}={v}"]
                candidate.cards_left[pos] = cnt
            else:
                candidate.hand = parse_cards(tok)
                candidate.cards_left[candidate.my_pos] = len(candidate.hand)

        validate_visible_cards(candidate.my_pos, candidate.hand, candidate.three_landlord_cards,
                               candidate.played_cards, candidate.cards_left)
        candidate.game_over = any(candidate.cards_left[p] == 0 for p in POSITIONS)
        if not candidate.game_over:
            candidate.winner = None
        candidate.revealed_remaining = None
        candidate.reveal_source = None

        self._push_history()
        self._state = candidate
        return [
            f"OK sync | L={candidate.cards_left['landlord']} "
            f"D={candidate.cards_left['landlord_down']} "
            f"U={candidate.cards_left['landlord_up']} | "
            f"HAND({len(candidate.hand)}): {format_compact(candidate.hand)}"
        ]

    def _format_trend_line(self, history: list[float]) -> str:
        spark = _render_sparkline(history)
        pcts = " -> ".join(f"{v * 100:.0f}%" for v in history[-10:])
        prefix = "... -> " if len(history) > 10 else ""
        return f"TREND: {spark}  ({prefix}{pcts})"

    def _cmd_status(self) -> list[str]:
        if not self.active or self._state is None:
            return [
                f"NO ACTIVE GAME | budget={self.budget:g}s workers={self.workers} "
                f"wp={'on' if self.show_wp else 'off'} verbose={'on' if self.verbose else 'off'}"
            ]
        s = self._state
        last_move, last_pos = _infer_last_move(s.action_seq, s.current_turn)
        last_str = (
            f"{SHORT_POS_NAME[last_pos]} {format_compact(last_move)}"
            if last_pos and last_move
            else "FREE LEAD"
        )
        waiting = " ".join(SHORT_POS_NAME[p] for p in self._seats_until_my_turn(s))
        turn_str = f"GAME OVER ({s.winner})" if s.game_over else (
            f"need: {waiting}" if waiting else "YOUR TURN"
        )
        unseen = compute_unseen_cards(s.hand, s.played_cards)

        wp_part = ""
        if s.wp_history:
            cur_wp = s.wp_history[-1]
            prev_wp = s.wp_history[-2] if len(s.wp_history) >= 2 else None
            wp_part = " | " + _style(f"WP: {cur_wp * 100:.1f}%", _wp_color(cur_wp), self.use_color)
            wp_part += _format_delta(cur_wp, prev_wp, self.use_color)

        lines = [
            f"POS: {SHORT_POS_NAME[s.my_pos]} | {turn_str} | BUDGET: {self.budget:g}s | BOMBS: {s.bomb_count}{wp_part}",
        ]
        if s.wp_history:
            lines.append(self._format_trend_line(s.wp_history))
        lines.extend(
            [
                f"LEFT: L={s.cards_left['landlord']} D={s.cards_left['landlord_down']} U={s.cards_left['landlord_up']} "
                f"| LAST: {last_str} | HAND({len(s.hand)}): {format_compact(s.hand)}",
                f"UNSEEN({len(unseen)}): {format_compact(unseen)}",
            ]
        )
        return lines

    def _cmd_wp(self, tokens: list[str]) -> list[str]:
        if tokens:
            val = tokens[0].lower()
            if val in ("on", "1", "true", "yes"):
                self.show_wp = True
                return ["OK wp=on"]
            if val in ("off", "0", "false", "no"):
                self.show_wp = False
                return ["OK wp=off"]
            return ["ERR usage: wp [on|off]"]

        if not self.active or self._state is None or not self._state.wp_history:
            return [f"WP: no turns evaluated yet (display={'on' if self.show_wp else 'off'})"]

        hist = self._state.wp_history
        cur_wp = hist[-1]
        prev_wp = hist[-2] if len(hist) >= 2 else None
        badge = _format_wp_badge(cur_wp, prev_wp, "", self.use_color)
        return [badge, self._format_trend_line(hist)]

    def _cmd_bid(self, tokens: list[str]) -> list[str]:
        # Syntax: bid [classic|score] <hand17> [first|second|third] [hist_actions...]
        if not tokens:
            return ["ERR usage: bid [classic|score] <17-card-hand> [first|second|third] [history...]"]

        idx = 0
        rule_mode = "classic"
        if tokens[idx].lower() in ("classic", "score"):
            rule_mode = tokens[idx].lower()
            idx += 1

        if idx >= len(tokens):
            return ["ERR missing 17-card hand for bid"]
        hand17 = parse_cards(tokens[idx])
        idx += 1
        if len(hand17) != 17:
            return [f"ERR bid hand must have 17 cards, got {len(hand17)}"]

        seat = "first"
        if idx < len(tokens) and tokens[idx].lower() in BID_SEAT_ALIASES:
            seat = BID_SEAT_ALIASES[tokens[idx].lower()]
            idx += 1

        seat_order = ("first", "second", "third", "first")
        bid_history: list[dict[str, Any]] = []
        for i, h_tok in enumerate(tokens[idx:]):
            if ":" in h_tok:
                sp, act = h_tok.split(":", 1)
                s_name = BID_SEAT_ALIASES.get(sp.lower(), sp.lower())
            else:
                s_name = seat_order[i % len(seat_order)]
                act = h_tok
            act_low = act.lower()
            if act_low in PASS_TOKENS:
                act_val: Any = 0 if rule_mode == "score" else "pass"
            elif rule_mode == "score" and act_low in ("0", "1", "2", "3"):
                act_val = int(act_low)
            else:
                act_val = act_low
            bid_history.append({"position": s_name, "action": act_val})

        result = self._run_ai_bid(hand17, seat, bid_history, rule_mode)
        raw_act = str(result.get("best_action", "pass")).lower()
        label = BID_ACTION_MAP.get(raw_act, raw_act.upper())
        head = _style(f"BID {label}", _ANSI_BOLD_CYAN, self.use_color)
        wp, wp_src = _extract_wp(result)
        self._last_event = "bid"
        self._last_bid_meta = {
            "label": label,
            "wp": wp,
            "wp_source": wp_src,
            "result": result,
        }
        self._pending_bids.append({
            "rule": rule_mode,
            "budget_sec": self._bid_double_budget(None),
            "seat": seat,
            "hand": format_compact(hand17),
            "decision": label,
            "wp": wp,
            "strategy": result.get("strategy_used", ""),
        })
        if self.show_wp and wp is not None:
            badge = _format_wp_badge(wp, None, wp_src, self.use_color)
            tele = _format_telemetry_tag(result, self.use_color)
            main_line = f"{head}   {badge}" + (f"  {tele}" if tele else "")
        else:
            main_line = head
        lines = [main_line]
        if self.verbose:
            stats = result.get("stats", {}) or {}
            lines.append(
                _style(
                    f"# {result.get('strategy_used', '?')} {stats.get('elapsed_ms', 0):.0f}ms "
                    f"sl={result.get('sl_score', 0):+.3f} worlds={stats.get('worlds_evaluated', 0)}",
                    _ANSI_DIM,
                    self.use_color,
                )
            )
        return lines

    def _cmd_double(self, tokens: list[str]) -> list[str]:
        # Syntax: double [<pos> <hand> [bottom3]]
        if not tokens:
            if not self.active or self._state is None:
                return ["ERR usage: double [<landlord|down|up> <hand> [bottom3]]"]
            state = self._build_game_state(self._state)
        else:
            if len(tokens) < 2 or len(tokens) > 3:
                return ["ERR usage: double [<landlord|down|up> <hand> [bottom3]]"]
            pos = parse_position(tokens[0])
            hand = parse_cards(tokens[1])
            bottom3 = parse_cards(tokens[2]) if len(tokens) == 3 else []
            state = GameState.from_dict(
                {
                    "position": pos,
                    "hand": hand,
                    "three_landlord_cards": bottom3,
                }
            )

        result = self._run_ai_double(state)
        raw_act = str(result.get("best_action", "no_double")).lower()
        label = DOUBLE_ACTION_MAP.get(raw_act, raw_act.upper())
        head = _style(f"DOUBLE {label}", _ANSI_BOLD_CYAN, self.use_color)
        wp, wp_src = _extract_wp(result)
        self._last_event = "double"
        self._last_double_meta = {
            "label": label,
            "wp": wp,
            "wp_source": wp_src,
            "result": result,
        }
        dbl_rec = {
            "budget_sec": self._bid_double_budget(None),
            "pos": SHORT_POS_NAME[state.position],
            "decision": label,
            "multiplier": result.get("multiplier", 1),
            "wp": wp,
            "strategy": result.get("strategy_used", ""),
        }
        if self._active and self._state is not None and not self._state.action_seq:
            self._game_double = dbl_rec
        else:
            self._pending_double = dbl_rec
        if self.show_wp and wp is not None:
            badge = _format_wp_badge(wp, None, wp_src, self.use_color)
            tele = _format_telemetry_tag(result, self.use_color)
            main_line = f"{head}   {badge}" + (f"  {tele}" if tele else "")
        else:
            main_line = head
        lines = [main_line]
        if self.verbose:
            stats = result.get("stats", {}) or {}
            lines.append(
                _style(
                    f"# {result.get('strategy_used', '?')} {stats.get('elapsed_ms', 0):.0f}ms "
                    f"worlds={stats.get('worlds_evaluated', 0)} mult={result.get('multiplier', 1)}x",
                    _ANSI_DIM,
                    self.use_color,
                )
            )
        return lines

    def _cmd_budget(self, tokens: list[str]) -> list[str]:
        if not tokens:
            return [f"BUDGET {self.budget:g}s"]
        self.budget = validate_budget(tokens[0])
        return [f"OK budget={self.budget:g}s"]

    def _cmd_verbose(self, tokens: list[str]) -> list[str]:
        if not tokens:
            self.verbose = not self.verbose
        else:
            val = tokens[0].lower()
            if val in ("on", "1", "true", "yes"):
                self.verbose = True
            elif val in ("off", "0", "false", "no"):
                self.verbose = False
            else:
                return ["ERR usage: verbose [on|off]"]
        return [f"OK verbose={'on' if self.verbose else 'off'}"]

    def _cmd_reveal(self, tokens: list[str]) -> list[str]:
        """Record opponents' remaining cards to complete ground-truth deal reconstruction.

        Syntax:
            reveal <pos> <cards>
            reveal <pos1>=<cards1> [<pos2>=<cards2>]
            reveal clear
        """
        if not self.active or self._state is None:
            return ["ERR no active game."]
        if not tokens:
            return [
                "ERR usage: reveal <pos> <cards> | reveal <pos1>=<cards1> [<pos2>=<cards2>] | reveal clear"
            ]

        if len(tokens) == 1 and tokens[0].lower() == "clear":
            candidate = copy.deepcopy(self._state)
            candidate.revealed_remaining = None
            candidate.reveal_source = None
            self._push_history()
            self._state = candidate
            return ["OK reveal cleared"]

        def _parse_remaining_cards(raw: str) -> list[int]:
            low = raw.strip().lower()
            if not low or low in ("0", "none", "empty", "-", "pass", "p"):
                return []
            return parse_cards(raw)

        revealed_inputs: dict[str, list[int]] = {}
        if any("=" in tok for tok in tokens):
            if not all("=" in tok for tok in tokens) or len(tokens) > 2:
                return [
                    "ERR usage: reveal <pos> <cards> | reveal <pos1>=<cards1> [<pos2>=<cards2>] | reveal clear"
                ]
            for tok in tokens:
                k, v = tok.split("=", 1)
                pos = parse_position(k)
                if pos in revealed_inputs:
                    return [f"ERR duplicate seat in reveal: {SHORT_POS_NAME[pos]}"]
                revealed_inputs[pos] = _parse_remaining_cards(v)
        elif len(tokens) == 2:
            pos = parse_position(tokens[0])
            revealed_inputs[pos] = _parse_remaining_cards(tokens[1])
        else:
            return [
                "ERR usage: reveal <pos> <cards> | reveal <pos1>=<cards1> [<pos2>=<cards2>] | reveal clear"
            ]

        candidate = copy.deepcopy(self._state)
        resolved = resolve_revealed_remaining(
            my_pos=candidate.my_pos,
            my_hand=candidate.hand,
            three_landlord_cards=candidate.three_landlord_cards,
            played_cards=candidate.played_cards,
            cards_left=candidate.cards_left,
            revealed_inputs=revealed_inputs,
        )
        candidate.revealed_remaining = resolved
        candidate.reveal_source = "manual_reveal"
        self._push_history()
        self._state = candidate

        has_sync = any(e.get("cmd") == "sync" for e in self._game_events)
        full_init = (
            None
            if has_sync
            else reconstruct_initial_hands(
                played_cards=candidate.played_cards,
                remaining_by_pos=resolved,
                three_landlord_cards=candidate.three_landlord_cards,
            )
        )
        opp_parts = []
        for p in POSITIONS:
            if p != candidate.my_pos:
                label = SHORT_POS[p]
                cards_str = format_compact(resolved[p]) if resolved[p] else "EMPTY"
                opp_parts.append(f"{label}={cards_str}")
        status_note = (
            "full deal verified"
            if full_init is not None
            else "remaining recorded; full deal unavailable"
        )
        return [f"OK reveal | {' '.join(opp_parts)} ({status_note})"]

    def _cmd_reset(self) -> list[str]:
        if self._state is not None and not self._game_saved:
            self._save_outputs("aborted")
        self._active = False
        self._state = None
        self._history.clear()
        self._last_event = "idle"
        self._last_play_meta = None
        self._last_bid_meta = None
        self._last_double_meta = None
        self._last_error = None
        self._pending_bids.clear()
        self._pending_double = None
        self._game_saved = False
        self._game_path = None
        self._trajectory_path = None
        self._game_result = None
        return ["OK reset"]

    def _cmd_help(self) -> list[str]:
        return [
            "Commands:",
            "  new <landlord|down|up> <hand> [bottom3] [--wait]  Start game (landlord auto-plays)",
            "  <move1> <move2>                                   Enter other two players' moves in turn order",
            "  <move1>                                           Enter one opponent move (e.g. landlord opening)",
            "  me <cards|pass>                                   Override our last move (or play manually)",
            "  go [budget] / rethink [budget]                    Play now / re-search last move with custom budget",
            "  bid [classic|score] <hand17> [first|2nd|3rd] [h]  Recommend call/rob/pass or 0/1/2/3",
            "  double [<pos> <hand> [bottom3]]                   Recommend NO / 2X / 4X doubling",
            "  undo [n]                                          Revert last n turns",
            "  sync <my_hand> [L=n] [D=n] [U=n] [lead]           Resync hand / remaining counts",
            "  reveal <pos> <cards> | <pos1>=<c1> [<pos2>=<c2>]  Record opponents' remaining cards at game end",
            "  result <score> [note]                             Record the real table score of this game",
            "  wp [on|off] / trend                               Show win-rate trend sparkline or toggle display",
            "  status | budget [sec] | verbose [on|off] | reset | quit",
            "Pass aliases: pass, p, -, 0, 过, 不要",
        ]

    # ------------------------------------------------------------------
    # Line dispatcher
    # ------------------------------------------------------------------
    def handle_line(self, raw_line: str) -> tuple[list[str], bool]:
        """Process one input line. Returns ``(output_lines, should_exit)``."""
        line = raw_line.strip()
        if not line or line.startswith("#"):
            return [], False

        tokens = line.split()
        cmd = tokens[0].lower()
        rest = tokens[1:]

        self._last_error = None
        should_exit = False
        try:
            # During a game "Q" is a Queen, so the "q" shortcut only quits when none is active.
            if cmd in ("quit", "exit") or (cmd == "q" and not self.active):
                if self._state is not None and not self._game_saved:
                    self._save_outputs("aborted")
                out_lines, should_exit = ["BYE"], True
            elif cmd in ("help", "?"):
                out_lines = self._cmd_help()
            elif cmd == "new":
                self._last_play_meta = None
                self._last_event = "waiting"
                out_lines = self._cmd_new(rest)
            elif cmd == "go":
                out_lines = self._cmd_go(rest)
            elif cmd == "rethink":
                out_lines = self._cmd_rethink(rest)
            elif cmd in ("me", "override", "undo", "sync", "reveal"):
                event = "me" if cmd == "override" else cmd
                ply = len(self._state.action_seq) if self._state else 0
                handlers = {
                    "me": self._cmd_me,
                    "undo": self._cmd_undo,
                    "sync": self._cmd_sync,
                    "reveal": self._cmd_reveal,
                }
                out_lines = handlers[event](rest)
                if not any(line.startswith("ERR") for line in out_lines):
                    self._game_events.append({"cmd": event, "args": " ".join(rest), "ply": ply})
            elif cmd in ("status", "st"):
                out_lines = self._cmd_status()
            elif cmd in ("wp", "trend"):
                out_lines = self._cmd_wp(rest)
            elif cmd == "bid":
                out_lines = self._cmd_bid(rest)
            elif cmd == "double":
                out_lines = self._cmd_double(rest)
            elif cmd == "budget":
                out_lines = self._cmd_budget(rest)
            elif cmd == "verbose":
                out_lines = self._cmd_verbose(rest)
            elif cmd == "result":
                out_lines = self._cmd_result(rest)
            elif cmd == "reset":
                out_lines = self._cmd_reset()
            else:
                # Default: treat the entire line as opponent move(s) in turn order.
                out_lines = self._cmd_opponent_moves(tokens)
        except Exception as exc:
            self._last_error = str(exc)
            out_lines = [_style(f"ERR {exc}", _ANSI_BOLD_RED, self.use_color)]

        if out_lines and out_lines[0].startswith("ERR "):
            self._last_error = out_lines[0][4:]
        if not should_exit:
            self._autosave()
        self._publish_live()
        return out_lines, should_exit


def run_interactive_repl(
    session: InteractiveSession,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    show_prompt: bool | None = None,
    use_color: bool | None = None,
    preload: bool = True,
) -> int:
    """Run the stateful interactive REPL loop."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout

    is_tty = hasattr(out_stream, "isatty") and out_stream.isatty()
    if show_prompt is None:
        show_prompt = hasattr(in_stream, "isatty") and in_stream.isatty()
    if use_color is not None:
        session.use_color = bool(use_color)
    else:
        session.use_color = is_tty

    if preload:
        session.registry.preload()

    session._publish_live()

    banner = (
        f"READY budget={session.budget:g}s workers={session.workers} "
        f"(type 'help' for commands)"
    )
    out_stream.write(_style(banner, _ANSI_DIM, session.use_color) + "\n")
    out_stream.flush()

    while True:
        if show_prompt:
            out_stream.write(_style("> ", _ANSI_CYAN, session.use_color))
            out_stream.flush()
        raw_line = in_stream.readline()
        if not raw_line:
            break
        lines, should_exit = session.handle_line(raw_line)
        for out_line in lines:
            out_stream.write(out_line + "\n")
        out_stream.flush()
        if should_exit:
            break

    if session._state is not None and not session._game_saved:
        session._save_outputs("aborted")
    return 0
