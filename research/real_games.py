#!/usr/bin/env python3
"""Summarise replays saved by `doudizhu-ai interactive` for the technical report.

    .venv/bin/python research/real_games.py --source real
    .venv/bin/python research/real_games.py --source real --latex

A game counts once it has an outcome: the last move was entered, or `result <score>` gives the real table
score. The score decides who won if the last move is missing. Games without a score still count towards
the win rate. Overridden moves are reported because those games are not pure engine
play. Mixed engine versions, modes or budgets are listed so they are not pooled by accident.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = wins / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def load(games_dir: Path) -> list[dict[str, Any]]:
    games = []
    for path in sorted(games_dir.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"skipped {path.name}: {exc}", file=sys.stderr)
            continue
        if rec.get("schema") == "doudizhu_game_log.v1":
            games.append(rec)
    return games


def won(game: dict[str, Any]) -> bool | None:
    """Outcome of a game, or None if it is unknown. A zero table score does not decide it."""
    if game["outcome"]["we_won"] is not None:
        return bool(game["outcome"]["we_won"])
    score = (game.get("table_result") or {}).get("score")
    return score > 0 if score else None


def summarise(games: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(games)
    wins = sum(bool(won(g)) for g in games)
    scores = [g["table_result"]["score"] for g in games if g.get("table_result")]
    out: dict[str, Any] = {"games": n, "wins": wins, "scored_games": len(scores)}
    if n:
        out["win_rate"] = round(wins / n, 4)
        out["win_rate_ci95"] = [round(x, 4) for x in wilson(wins, n)]
    if scores:
        out["mean_score"] = round(statistics.mean(scores), 3)
    if len(scores) > 1:
        out["score_se"] = round(statistics.stdev(scores) / math.sqrt(len(scores)), 3)
    return out


def latex_row(name: str, s: dict[str, Any]) -> str:
    if not s["games"]:
        return f"{name} & 0 & -- & -- \\\\"
    lo, hi = s["win_rate_ci95"]
    wp = f"{100 * s['win_rate']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
    score = "--"
    if "mean_score" in s:
        score = f"${s['mean_score']:+.2f}" + (f" \\pm {s['score_se']:.2f}$" if "score_se" in s else "$")
    return f"{name} & {s['games']} & {wp} & {score} \\\\"


def root_blend_mode(game: dict[str, Any]) -> str:
    enabled = (game.get("search") or {}).get("root_blend")
    if enabled is None:
        return "unknown"
    return "on" if enabled else "off"


def game_budget(game: dict[str, Any]) -> str:
    """The final session default in older replays cannot identify individual moves."""
    values = {str(t.get("budget_sec", "unknown")) for t in game["turns"] if t["source"] == "ai"}
    return ", ".join(sorted(values)) or "unknown"


def configuration(game: dict[str, Any]) -> tuple[str, ...]:
    return (game.get("engine") or "unknown", (game.get("search") or {}).get("mode", "unknown"),
            root_blend_mode(game), game_budget(game))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", default="~/.doudizhu_ai/games")
    ap.add_argument("--source", default=None, help="only games saved with this --source label")
    ap.add_argument("--mode", default=None, help="only games played in this search mode, e.g. fast")
    ap.add_argument("--root-blend", choices=("on", "off", "unknown"), help="filter by recorded root policy")
    ap.add_argument("--latex", action="store_true", help="print table rows instead of JSON")
    args = ap.parse_args()

    games = load(Path(args.games_dir).expanduser())
    unlabelled = sum(g.get("source") is None and won(g) is not None for g in games)
    if args.source is not None:
        games = [g for g in games if g.get("source") == args.source]
    if args.mode is not None:
        games = [g for g in games if (g.get("search") or {}).get("mode") == args.mode]
    if args.root_blend:
        games = [g for g in games if root_blend_mode(g) == args.root_blend]
    done = [g for g in games if won(g) is not None]
    groups = {
        "landlord": [g for g in done if g["position"] == "landlord"],
        "farmer": [g for g in done if g["position"] != "landlord"],
        "all": done,
    }
    if args.source is not None and unlabelled:
        print(f"note: {unlabelled} finished games have no --source label and are not included", file=sys.stderr)
    configs: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for game in done:
        configs.setdefault(configuration(game), []).append(game)
    if args.latex:
        if len(configs) > 1:
            ap.error("Mixed engine, mode, root policy or budget. See JSON by_configuration before exporting.")
        for name, group in groups.items():
            print(latex_row(name, summarise(group)))
        return 0

    def tally(key: Any) -> dict[str, int]:
        return dict(Counter(str(key(g)) for g in done))

    print(json.dumps({
        **{name: summarise(group) for name, group in groups.items()},
        "unfinished_games": len(games) - len(done),
        "won_from_score_only": sum(g["outcome"]["we_won"] is None for g in done),
        "games_with_overridden_moves": sum(any(t["source"] == "me_override" for t in g["turns"]) for g in done),
        "games_with_sync": sum(any(e["cmd"] == "sync" for e in g["events"]) for g in done),
        "by_source": tally(lambda g: g.get("source")),
        "by_engine": tally(lambda g: g.get("engine")),
        "by_root_blend": tally(root_blend_mode),
        "by_mode": tally(lambda g: (g.get("search") or {}).get("mode")),
        "by_budget_sec": tally(game_budget),
        "by_configuration": [
            dict(engine=engine, mode=mode, root_blend=root, budget_sec=budget, **summarise(group))
            for (engine, mode, root, budget), group in configs.items()
        ],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
