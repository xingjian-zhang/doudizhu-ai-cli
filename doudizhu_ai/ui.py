"""Live Rich spectator HUD (`doudizhu-ai watch`) for human viewing alongside an Agent CLI.

Watches the JSON state file written atomically by `doudizhu-ai interactive`
(default: ``~/.doudizhu_ai/live.json``) and renders a single, fixed, in-place
updating terminal dashboard — keeping the Agent's own terminal clean and minimal.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from rich import box
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from doudizhu_ai.cards import CARD_TO_STR, classify_move

DEFAULT_LIVE_FILE = Path.home() / ".doudizhu_ai" / "live.json"

_SPARK_CHARS = "▁▂▃▄▅▆▇█"
_COUNTER_RANKS: tuple[int, ...] = (30, 20, 17, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3)

_COMBO_LABELS: dict[str, tuple[str, str]] = {
    "rocket": ("ROCKET", "bold white on red"),
    "bomb": ("BOMB", "bold black on yellow"),
    "airplane": ("AIRPLANE", "bold cyan"),
    "airplane_single": ("AIRPLANE+1", "bold cyan"),
    "airplane_pair": ("AIRPLANE+2", "bold cyan"),
    "pair_chain": ("PAIR CHAIN", "cyan"),
    "straight": ("STRAIGHT", "cyan"),
    "four_two_singles": ("4+2", "magenta"),
    "four_two_pairs": ("4+22", "magenta"),
    "triple_pair": ("3+2", "blue"),
    "triple_single": ("3+1", "blue"),
    "triple": ("TRIPLE", "blue"),
    "pair": ("PAIR", "dim"),
    "single": ("SINGLE", "dim"),
    "pass": ("PASS", "bold yellow"),
}

_SHORT_STRAT: dict[str, str] = {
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
}


def write_live_snapshot(live_file: Path, payload: dict[str, Any]) -> None:
    """Atomically write live session snapshot so `doudizhu-ai watch` never reads partial JSON."""
    live_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = live_file.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, live_file)


def _wp_style(wp: float) -> str:
    if wp >= 0.60:
        return "bold bright_green"
    if wp >= 0.40:
        return "bold bright_yellow"
    return "bold bright_red"


def _card_style(code: int) -> str:
    if code == 30:
        return "bold bright_red"
    if code == 20:
        return "bold bright_cyan"
    if code == 17:
        return "bold bright_yellow"
    if code in (13, 14):
        return "bold white"
    return "white"


def format_rich_cards(cards: Sequence[int]) -> Text:
    txt = Text()
    if not cards:
        txt.append("PASS", style="bold yellow")
        return txt

    sorted_cards = sorted(int(c) for c in cards)
    i, n = 0, len(sorted_cards)
    first = True
    while i < n:
        c = sorted_cards[i]
        j = i + 1
        while j < n and sorted_cards[j] == c:
            j += 1
        cnt = j - i
        if not first:
            txt.append(" ")
        first = False
        label = CARD_TO_STR.get(c, str(c))
        chunk = " ".join([label] * cnt) if (len(label) > 1 and cnt > 1) else (label * cnt)
        style = "bold bright_yellow" if cnt == 4 else _card_style(c)
        txt.append(chunk, style=style)
        i = j
    return txt


def _build_wp_bar(wp: float, width: int = 20) -> Text:
    clamped = max(0.0, min(1.0, float(wp)))
    filled = int(round(clamped * width))
    txt = Text()
    txt.append("━" * filled, style=_wp_style(clamped))
    txt.append("─" * (width - filled), style="dim")
    return txt


def _build_delta_text(wp: float, prev_wp: float | None) -> Text:
    txt = Text()
    if prev_wp is None:
        return txt
    diff_pp = (wp - prev_wp) * 100.0
    if diff_pp >= 0.05:
        txt.append(f" (+{diff_pp:.1f}% ▲)", style="bold green")
    elif diff_pp <= -0.05:
        txt.append(f" ({diff_pp:.1f}% ▼)", style="bold red")
    else:
        txt.append(" (±0.0%)", style="dim")
    return txt


_BLOCKS = " ▁▂▃▄▅▆▇█"


def _wp_dim_style(wp: float) -> str:
    if wp >= 0.60:
        return "dim green"
    if wp >= 0.40:
        return "dim yellow"
    return "dim red"


def _build_winrate_curve(
    history: Sequence[float],
    *,
    width: int = 56,
    height: int = 6,
) -> Group:
    """Render a 48-level vertical-resolution monospace-safe win-rate area curve."""
    vals = [max(0.0, min(1.0, float(v))) for v in history]
    n = len(vals)

    hdr = Text()
    hdr.append("Win-Rate Curve", style="bold white")
    if vals:
        hi = max(vals) * 100.0
        lo = min(vals) * 100.0
        hdr.append(f"  ({n} turns · Peak {hi:.0f}% · Low {lo:.0f}%)", style="dim")

    # Linearly interpolate win-rate across every column for a smooth curve
    col_vals: list[float] = []
    if n == 0:
        col_vals = []
    elif n == 1:
        col_vals = [vals[0]] * width
    else:
        for col in range(width):
            pos = col * (n - 1) / max(1, width - 1)
            i0 = int(pos)
            i1 = min(n - 1, i0 + 1)
            t = pos - i0
            col_vals.append(vals[i0] * (1.0 - t) + vals[i1] * t)

    mid_row = height // 2  # row representing ~50% boundary (row 3 of 0..5 -> 50% line sits between rows 2 and 3)
    chart_lines: list[RenderableType] = [hdr]

    for row in range(height):
        # Row 0 = top (83%..100%), Row height-1 = bottom (0%..17%)
        row_low = (height - 1 - row) / height
        row_high = (height - row) / height

        line = Text()
        if row == 0:
            line.append("100% │", style="dim")
        elif row == mid_row - 1:
            line.append(" 50% │", style="dim")
        elif row == height - 1:
            line.append("  0% │", style="dim")
        else:
            line.append("     │", style="dim")

        for col in range(width):
            if not col_vals:
                line.append("·" if (row == mid_row - 1 and col % 2 == 0) else " ", style="dim")
                continue

            v = col_vals[col]
            if v >= row_high:
                # Below the crest: soft shaded area fill
                line.append("░", style=_wp_dim_style(v))
            elif v > row_low:
                # Curve crest passes through this cell: 8-level crisp sub-block
                frac = (v - row_low) / (row_high - row_low)
                idx = max(1, min(8, int(round(frac * 8))))
                line.append(_BLOCKS[idx], style=_wp_style(v))
            elif row == mid_row - 1 and col % 2 == 0:
                line.append("·", style="dim")
            else:
                line.append(" ")
        chart_lines.append(line)

    axis = Text()
    axis.append("     └" + "─" * width, style="dim")
    chart_lines.append(axis)

    if n >= 1:
        ticks = [" "] * width
        labels: list[tuple[int, str]] = [(0, "T1")]
        if n >= 3:
            mid_i = (n - 1) // 2
            mid_col = int(round(mid_i * (width - 1) / (n - 1)))
            labels.append((mid_col, f"T{mid_i + 1}"))
        if n >= 2:
            end_lbl = f"T{n}"
            labels.append((max(0, width - len(end_lbl)), end_lbl))
        for pos, lbl in labels:
            for k, ch in enumerate(lbl):
                if 0 <= pos + k < width:
                    ticks[pos + k] = ch
        chart_lines.append(Text("      " + "".join(ticks), style="dim"))

    return Group(*chart_lines)


def _build_trend_line(history: Sequence[float]) -> Text:
    txt = Text()
    txt.append("Trend  ", style="dim")
    for v in history:
        clamped = max(0.0, min(1.0, float(v)))
        idx = min(len(_SPARK_CHARS) - 1, int(clamped * len(_SPARK_CHARS)))
        txt.append(_SPARK_CHARS[idx], style=_wp_style(clamped))
    recent = history[-10:]
    pcts = " → ".join(f"{v * 100:.0f}%" for v in recent)
    prefix = "… → " if len(history) > 10 else ""
    txt.append(f"  ({prefix}{pcts})", style="dim")
    return txt


def _build_telemetry(result: dict[str, Any] | None) -> Text:
    if not result:
        return Text()
    strat = str(result.get("strategy_used", ""))
    stats = result.get("stats", {}) or {}
    ms = stats.get("elapsed_ms")
    worlds = stats.get("worlds_evaluated", 0)
    nodes = stats.get("nodes_searched", 0)
    parts: list[str] = []
    short = _SHORT_STRAT.get(strat, strat)
    if short:
        parts.append(short)
    if worlds:
        parts.append(f"{worlds}w")
    if nodes:
        if nodes >= 1_000_000:
            parts.append(f"{nodes / 1_000_000:.1f}M nodes")
        elif nodes >= 1_000:
            parts.append(f"{nodes / 1_000:.0f}k nodes")
        else:
            parts.append(f"{nodes} nodes")
    if isinstance(ms, (int, float)):
        parts.append(f"{ms:.0f}ms")
    return Text(" · ".join(parts), style="dim")


def _build_card_counter(unseen_cards: Sequence[int]) -> Table:
    counts = collections.Counter(int(c) for c in unseen_cards)
    tbl = Table(
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
        collapse_padding=True,
    )
    for r in _COUNTER_RANKS:
        tbl.add_column(CARD_TO_STR[r], justify="center", header_style=_card_style(r), no_wrap=True)

    cells: list[Text] = []
    for r in _COUNTER_RANKS:
        cnt = counts.get(r, 0)
        if cnt == 0:
            cells.append(Text("·", style="dim"))
        elif cnt == 4:
            cells.append(Text("4", style="bold bright_red"))
        elif r in (20, 30):
            cells.append(Text(str(cnt), style="bold magenta"))
        elif r == 17:
            cells.append(Text(str(cnt), style="bold bright_yellow"))
        else:
            cells.append(Text(str(cnt), style="white"))
    tbl.add_row(*cells)
    return tbl


def build_watch_dashboard(payload: dict[str, Any] | None, *, live_file: Path | None = None) -> Panel:
    """Build the single-screen Rich HUD Panel from a live snapshot payload."""
    title = Text()
    title.append("♠ ", style="bold white")
    title.append("♥ ", style="bold red")
    title.append("♣ ", style="bold white")
    title.append("♦ ", style="bold red")
    title.append("DOUDIZHU AI", style="bold bright_cyan")
    title.append(" · LIVE HUD", style="dim")

    if not payload:
        body = Text()
        body.append("Waiting for Agent session...\n\n", style="bold yellow")
        body.append("Start the Agent CLI in another terminal:\n", style="dim")
        body.append("  ./bin/doudizhu-ai interactive --plain --budget 1.0\n", style="bold white")
        if live_file is not None:
            body.append(f"\nWatching: {live_file}", style="dim")
        return Panel(body, title=title, title_align="left", border_style="cyan", box=box.ROUNDED, padding=(1, 2))

    event = str(payload.get("event", "idle"))
    active = bool(payload.get("active", False))
    budget = payload.get("budget", 1.0)
    my_pos = str(payload.get("my_pos") or "—")
    wp_history: list[float] = [float(x) for x in (payload.get("wp_history") or [])]

    items: list[RenderableType] = []

    # 1. Header meta strip
    meta = Text()
    meta.append("Seat: ", style="dim")
    meta.append(my_pos.upper(), style="bold cyan")
    meta.append("  │  ", style="dim")
    meta.append(f"Budget: {budget:g}s", style="white")
    meta.append("  │  ", style="dim")
    bombs = int(payload.get("bomb_count", 0))
    meta.append(f"Bombs: {bombs}", style="bold yellow" if bombs > 0 else "dim")
    turn_label = str(payload.get("turn_status") or ("active" if active else "idle"))
    meta.append("  │  ", style="dim")
    meta.append(turn_label, style="cyan")
    items.append(meta)
    items.append(Text(""))

    # 2. Latest recommendation (Bid / Double / Play / Game Over)
    border = "cyan"
    if event == "bid" and payload.get("last_bid"):
        b = payload["last_bid"]
        label = str(b.get("label", "PASS"))
        wp = b.get("wp")
        wp_src = str(b.get("wp_source", ""))
        head = Text()
        head.append("BID   ", style="bold bright_cyan")
        head.append(label, style="bold bright_green" if label not in ("PASS", "0") else "bold yellow")
        sl = (b.get("result") or {}).get("sl_score")
        if isinstance(sl, (int, float)):
            head.append(f"   (hand strength {sl:+.2f})", style="dim")
        items.append(head)
        if isinstance(wp, (int, float)):
            wp_line = Text()
            prefix = "~" if wp_src.endswith("_est") else ""
            wp_line.append(f"WP {prefix}{wp * 100:.1f}%", style=_wp_style(wp))
            wp_line.append("  ")
            wp_line.append_text(_build_wp_bar(wp, width=20))
            tele = _build_telemetry(b.get("result"))
            if tele.plain:
                wp_line.append("  ")
                wp_line.append_text(tele)
            items.append(wp_line)
        border = "bright_blue"

    elif event == "double" and payload.get("last_double"):
        d = payload["last_double"]
        label = str(d.get("label", "NO"))
        wp = d.get("wp")
        wp_src = str(d.get("wp_source", ""))
        head = Text()
        head.append("DOUBLE  ", style="bold bright_cyan")
        head.append(label, style="bold bright_green" if label != "NO" else "bold yellow")
        items.append(head)
        if isinstance(wp, (int, float)):
            wp_line = Text()
            prefix = "~" if wp_src.endswith("_est") else ""
            wp_line.append(f"WP {prefix}{wp * 100:.1f}%", style=_wp_style(wp))
            wp_line.append("  ")
            wp_line.append_text(_build_wp_bar(wp, width=20))
            tele = _build_telemetry(d.get("result"))
            if tele.plain:
                wp_line.append("  ")
                wp_line.append_text(tele)
            items.append(wp_line)
        border = "magenta"

    elif payload.get("last_play"):
        lp = payload["last_play"]
        move = [int(c) for c in (lp.get("move") or [])]
        combo_type, _ = classify_move(move)
        combo_label, combo_style = _COMBO_LABELS.get(combo_type, (combo_type.upper(), "dim"))

        act = Text()
        if move:
            act.append("PLAY  ", style="bold bright_cyan")
            act.append_text(format_rich_cards(move))
            act.append("   ")
            act.append(f" {combo_label} ", style=combo_style)
        else:
            act.append("PASS", style="bold bright_yellow")
        items.append(act)

        wp = lp.get("wp")
        prev_wp = lp.get("prev_wp")
        wp_src = str(lp.get("wp_source", ""))
        if isinstance(wp, (int, float)):
            wp_line = Text()
            prefix = "~" if wp_src.endswith("_est") else ""
            wp_line.append(f"WP {prefix}{wp * 100:.1f}%", style=_wp_style(wp))
            if wp_src == "endgame_exact":
                wp_line.append(" ★EXACT", style="bold magenta")
            wp_line.append_text(_build_delta_text(wp, prev_wp if isinstance(prev_wp, (int, float)) else None))
            wp_line.append("  ")
            wp_line.append_text(_build_wp_bar(wp, width=20))
            tele = _build_telemetry(lp.get("result"))
            if tele.plain:
                wp_line.append("  ")
                wp_line.append_text(tele)
            items.append(wp_line)
            if wp >= 0.65:
                border = "bright_green"
            elif wp < 0.35:
                border = "red"

        if wp_history:
            items.append(Text(""))
            items.append(_build_winrate_curve(wp_history, width=56, height=6))

        # Top-4 candidates table
        cands = (lp.get("result") or {}).get("candidates") or []
        if cands:
            tbl = Table(box=box.SIMPLE, show_edge=False, pad_edge=False, padding=(0, 1), header_style="dim")
            tbl.add_column("Candidates", style="bold")
            tbl.add_column("Type", style="dim")
            tbl.add_column("WP", justify="right")
            tbl.add_column("ADP", justify="right")
            tbl.add_column("Prior", justify="right", style="dim")
            tbl.add_column("Eval", justify="right", style="dim")
            for idx, c in enumerate(cands[:4]):
                c_lbl = c.get("compact") or "PASS"
                c_type = str(c.get("combo_type") or "")
                c_wp = c.get("search_wp") if isinstance(c.get("search_wp"), (int, float)) else c.get("est_wp")
                wp_cell = Text(f"{c_wp * 100:.1f}%", style=_wp_style(c_wp)) if isinstance(c_wp, (int, float)) else Text("—", style="dim")
                adp = c.get("search_adp")
                adp_cell = f"{adp:+.2f}" if isinstance(adp, (int, float)) else "—"
                prior = c.get("base_score")
                prior_cell = f"{prior:+.3f}" if isinstance(prior, (int, float)) else "—"
                ex = c.get("exact_solved", 0)
                rl = c.get("rollouts", 0)
                ev_cell = f"{ex}★" if ex else (f"{rl}r" if rl else "prior")
                move_cell = Text(f"▸ {c_lbl}" if idx == 0 else f"  {c_lbl}", style="bold cyan" if idx == 0 else "white")
                tbl.add_row(move_cell, c_type, wp_cell, adp_cell, prior_cell, ev_cell)
            items.append(tbl)
    else:
        items.append(Text("Ready — waiting for next move...", style="dim"))

    # 3. Game over banner if ended
    if payload.get("game_over"):
        winner = str(payload.get("winner", "")).upper()
        my_score = float(payload.get("my_score", 0.0))
        spring = str(payload.get("spring_tag", "")).strip()
        go = Text()
        go.append("🏆 VICTORY  " if my_score > 0 else "💀 DEFEAT  ", style="bold bright_green" if my_score > 0 else "bold bright_red")
        go.append(f"{winner} WIN", style="bold white")
        if spring:
            go.append(f" · {spring}", style="bold yellow")
        go.append(f"  │  Score: {my_score:+.0f}", style="white")
        items.append(go)
        border = "bright_green" if my_score > 0 else "bright_red"

    # 4. Active game state + Hand + Visual Card Counter
    if active:
        cards_left = payload.get("cards_left") or {}
        hand = [int(c) for c in (payload.get("hand") or [])]
        unseen = [int(c) for c in (payload.get("unseen") or [])]
        last_move = [int(c) for c in (payload.get("last_move") or [])]
        last_pos = payload.get("last_move_pos")

        items.append(Text(""))
        state_row = Text()
        state_row.append("Left   ", style="dim")
        state_row.append(f"L:{cards_left.get('landlord', '?')}  ", style="bold white" if my_pos == "landlord" else "white")
        state_row.append(f"D:{cards_left.get('landlord_down', '?')}  ", style="bold white" if my_pos == "down" else "white")
        state_row.append(f"U:{cards_left.get('landlord_up', '?')}", style="bold white" if my_pos == "up" else "white")
        state_row.append("   │   Last: ", style="dim")
        if last_pos and last_move:
            state_row.append(f"{last_pos} ", style="cyan")
            state_row.append_text(format_rich_cards(last_move))
        else:
            state_row.append("FREE LEAD", style="green")
        items.append(state_row)

        hand_row = Text()
        hand_row.append(f"Hand ({len(hand)}): ", style="dim")
        if hand:
            hand_row.append_text(format_rich_cards(hand))
        else:
            hand_row.append("EMPTY!", style="bold bright_green")
        items.append(hand_row)

        items.append(Text(f"\nCard Counter · Unseen ({len(unseen)} cards, red 4 = potential bomb):", style="dim"))
        items.append(_build_card_counter(unseen))

    # 5. Last error notice (if agent mistyped an illegal move)
    if payload.get("last_error"):
        err = Text()
        err.append("\n✖ Last input error: ", style="bold bright_red")
        err.append(str(payload["last_error"]), style="red")
        items.append(err)

    return Panel(
        Group(*items),
        title=title,
        title_align="left",
        border_style=border,
        box=box.ROUNDED,
        padding=(0, 1),
    )


def run_watch(live_file: Path = DEFAULT_LIVE_FILE, *, poll_sec: float = 0.15) -> int:
    """Run the live-updating Rich spectator HUD watching `live_file`."""
    console = Console()
    last_mtime_ns: int = -1
    payload: dict[str, Any] | None = None

    def _try_load() -> tuple[dict[str, Any] | None, int]:
        try:
            st = live_file.stat()
            if st.st_mtime_ns == last_mtime_ns:
                return payload, last_mtime_ns
            data = json.loads(live_file.read_text(encoding="utf-8"))
            return (data if isinstance(data, dict) else payload), st.st_mtime_ns
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return payload, last_mtime_ns

    payload, last_mtime_ns = _try_load()
    try:
        with Live(
            build_watch_dashboard(payload, live_file=live_file),
            console=console,
            refresh_per_second=8,
            auto_refresh=False,
        ) as live:
            while True:
                new_payload, new_mtime = _try_load()
                if new_mtime != last_mtime_ns:
                    payload = new_payload
                    last_mtime_ns = new_mtime
                    live.update(build_watch_dashboard(payload, live_file=live_file), refresh=True)
                time.sleep(poll_sec)
    except KeyboardInterrupt:
        return 0
