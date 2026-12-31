#!/usr/bin/env python3
"""Export saved `doudizhu_trajectory.v1` games into `belief_shard_*.npz` for offline training.

Produces shards matching `research/gen_resnet_belief_data.py` and directly consumable by
`research/train_belief_tf_v2.py`:
    seat, my_hand, played, bottom, seq32, cards_left, opp0, opp1 (all uint8)

Usage:
    .venv/bin/python research/export_belief_trajectories.py \
        --input-dir ~/.doudizhu_ai/trajectories \
        --out-dir build/real_belief_shards \
        --source real
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.belief_net import _counts_from_cards, extract_canonical_state_np
from doudizhu_ai.state import POSITIONS, GameState
from doudizhu_ai.trajectory import (
    DEFAULT_TRAJECTORY_DIR,
    TRAJECTORY_SCHEMA,
    reconstruct_hands_per_ply,
    reconstruct_initial_hands,
)


def _load_trajectories(input_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    records: list[tuple[Path, dict[str, Any]]] = []
    if not input_dir.exists():
        return records
    for path in sorted(input_dir.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"skipped {path.name}: {exc}", file=sys.stderr)
            continue
        if rec.get("schema") == TRAJECTORY_SCHEMA:
            records.append((path, rec))
    return records


def extract_samples_from_trajectory(
    record: dict[str, Any],
    *,
    perspectives: str = "all",
    min_ply: int = 1,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """Extract canonical Belief Transformer arrays and RL metadata from one complete trajectory.

    Returns `(belief_arrays, rl_meta)` or `None` if the trajectory lacks verified full-deal
    ground truth (or was resynced with `sync`).
    """
    if record.get("has_sync"):
        return None
    if not record.get("ground_truth_complete"):
        return None

    steps = record.get("steps") or []
    if not steps:
        return None

    action_seq: list[tuple[str, list[int]]] = [
        (str(s["actor"]), [int(c) for c in (s.get("action") or [])]) for s in steps
    ]
    three_landlord_cards = [int(c) for c in (record.get("three_landlord_cards") or [])]

    initial_hands_raw = record.get("initial_hands")
    if not isinstance(initial_hands_raw, dict):
        return None
    initial_hands = {p: sorted(int(c) for c in initial_hands_raw[p]) for p in POSITIONS}

    # Re-verify full deck and replay consistency from scratch so corrupt files are rejected.
    played_final: dict[str, list[int]] = {p: [] for p in POSITIONS}
    for pos, move in action_seq:
        if move:
            played_final[pos].extend(move)
    revealed_raw = record.get("revealed_remaining")
    if not isinstance(revealed_raw, dict):
        return None
    revealed_remaining = {p: sorted(int(c) for c in revealed_raw[p]) for p in POSITIONS}
    verified_init = reconstruct_initial_hands(
        played_cards=played_final,
        remaining_by_pos=revealed_remaining,
        three_landlord_cards=three_landlord_cards,
    )
    if verified_init != initial_hands:
        return None

    per_ply_hands = reconstruct_hands_per_ply(initial_hands, action_seq)
    if per_ply_hands is None:
        return None

    my_pos = str(record["position"])
    outcome = record.get("outcome") or {}
    terminal_scores = outcome.get("terminal_scores") or {}
    my_final_score = outcome.get("my_score")
    we_won = outcome.get("we_won")
    table_score = (record.get("table_result") or {}).get("score")

    b_seat: list[int] = []
    b_my_hand: list[np.ndarray] = []
    b_played: list[np.ndarray] = []
    b_bottom: list[np.ndarray] = []
    b_seq32: list[np.ndarray] = []
    b_cards_left: list[np.ndarray] = []
    b_opp0: list[np.ndarray] = []
    b_opp1: list[np.ndarray] = []

    m_ply: list[int] = []
    m_is_my_turn: list[bool] = []
    m_actor_reward: list[float] = []
    m_my_reward: list[float] = []
    m_table_score: list[float] = []
    m_we_won: list[int] = []

    played_so_far: dict[str, list[int]] = {p: [] for p in POSITIONS}
    history_so_far: list[tuple[str, list[int]]] = []

    for ply_idx, (actor, move) in enumerate(action_seq):
        hands_now = per_ply_hands[ply_idx]
        if ply_idx >= min_ply and (perspectives == "all" or actor == my_pos):
            seat_idx = POSITIONS.index(actor)
            opp0_pos = POSITIONS[(seat_idx + 1) % 3]
            opp1_pos = POSITIONS[(seat_idx + 2) % 3]
            if hands_now[opp0_pos] and hands_now[opp1_pos]:
                state = GameState(
                    position=actor,
                    hand=list(hands_now[actor]),
                    three_landlord_cards=list(three_landlord_cards),
                    played_cards={p: list(played_so_far[p]) for p in POSITIONS},
                    action_seq=[(p, list(m)) for p, m in history_so_far],
                    cards_left={p: len(hands_now[p]) for p in POSITIONS},
                )
                canon = extract_canonical_state_np(state)
                b_seat.append(int(canon["seat"]))
                b_my_hand.append(canon["my_hand"].astype(np.uint8))
                b_played.append(canon["played"].astype(np.uint8))
                b_bottom.append(canon["bottom"].astype(np.uint8))
                b_seq32.append(canon["seq32"].astype(np.uint8))
                b_cards_left.append(canon["cards_left"].astype(np.uint8))
                b_opp0.append(_counts_from_cards(hands_now[opp0_pos]).astype(np.uint8))
                b_opp1.append(_counts_from_cards(hands_now[opp1_pos]).astype(np.uint8))

                m_ply.append(ply_idx)
                m_is_my_turn.append(actor == my_pos)
                act_rew = terminal_scores.get(actor)
                m_actor_reward.append(float(act_rew) if act_rew is not None else float("nan"))
                m_my_reward.append(
                    float(my_final_score) if my_final_score is not None else float("nan")
                )
                m_table_score.append(
                    float(table_score) if table_score is not None else float("nan")
                )
                m_we_won.append(-1 if we_won is None else int(bool(we_won)))

        if move:
            played_so_far[actor].extend(move)
        history_so_far.append((actor, move))

    if not b_seat:
        return None

    belief_arrays = {
        "seat": np.asarray(b_seat, dtype=np.uint8),
        "my_hand": np.stack(b_my_hand, axis=0),
        "played": np.stack(b_played, axis=0),
        "bottom": np.stack(b_bottom, axis=0),
        "seq32": np.stack(b_seq32, axis=0),
        "cards_left": np.stack(b_cards_left, axis=0),
        "opp0": np.stack(b_opp0, axis=0),
        "opp1": np.stack(b_opp1, axis=0),
    }
    rl_meta = {
        "ply": np.asarray(m_ply, dtype=np.int32),
        "is_my_turn": np.asarray(m_is_my_turn, dtype=np.bool_),
        "actor_reward": np.asarray(m_actor_reward, dtype=np.float32),
        "my_reward": np.asarray(m_my_reward, dtype=np.float32),
        "table_score": np.asarray(m_table_score, dtype=np.float32),
        "we_won": np.asarray(m_we_won, dtype=np.int8),
    }
    return belief_arrays, rl_meta


def export_directory(
    *,
    input_dir: Path,
    out_dir: Path,
    source: str | None = None,
    perspectives: str = "all",
    min_ply: int = 1,
    shard_size: int = 50_000,
    shard_offset: int = 0,
    rl_meta_out: Path | None = None,
) -> dict[str, Any]:
    """Export all verified complete trajectories in `input_dir` into `belief_shard_*.npz`."""
    loaded = _load_trajectories(input_dir)
    belief_keys = ("seat", "my_hand", "played", "bottom", "seq32", "cards_left", "opp0", "opp1")
    meta_keys = ("ply", "is_my_turn", "actor_reward", "my_reward", "table_score", "we_won")

    belief_bufs: dict[str, list[np.ndarray]] = {k: [] for k in belief_keys}
    meta_bufs: dict[str, list[np.ndarray]] = {k: [] for k in meta_keys}
    ep_idx_buf: list[np.ndarray] = []
    episode_files: list[str] = []

    skipped: collections.Counter[str] = collections.Counter()
    used_games = 0

    for path, rec in loaded:
        if source is not None and rec.get("source") != source:
            skipped["source_mismatch"] += 1
            continue
        if rec.get("has_sync"):
            skipped["has_sync"] += 1
            continue
        if not rec.get("ground_truth_complete"):
            skipped["incomplete_ground_truth"] += 1
            continue

        extracted = extract_samples_from_trajectory(
            rec, perspectives=perspectives, min_ply=min_ply
        )
        if extracted is None:
            skipped["no_valid_samples"] += 1
            continue

        b_arr, m_arr = extracted
        n_samp = int(b_arr["seat"].shape[0])
        ep_id = used_games
        used_games += 1
        episode_files.append(path.name)
        for k in belief_keys:
            belief_bufs[k].append(b_arr[k])
        for k in meta_keys:
            meta_bufs[k].append(m_arr[k])
        ep_idx_buf.append(np.full(n_samp, ep_id, dtype=np.int32))

    out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: list[str] = []
    total_samples = 0

    if used_games > 0:
        all_belief = {k: np.concatenate(belief_bufs[k], axis=0) for k in belief_keys}
        total_samples = int(all_belief["seat"].shape[0])
        n_shards = max(1, math.ceil(total_samples / max(1, shard_size)))
        for s_i in range(n_shards):
            start = s_i * shard_size
            end = min(total_samples, start + shard_size)
            shard_path = out_dir / f"belief_shard_{shard_offset + s_i:03d}.npz"
            np.savez_compressed(
                shard_path, **{k: all_belief[k][start:end] for k in belief_keys}
            )
            shard_paths.append(str(shard_path))

        if rl_meta_out is not None:
            rl_meta_out.parent.mkdir(parents=True, exist_ok=True)
            all_meta = {k: np.concatenate(meta_bufs[k], axis=0) for k in meta_keys}
            all_meta["episode_idx"] = np.concatenate(ep_idx_buf, axis=0)
            all_meta["episode_files"] = np.asarray(episode_files)
            np.savez_compressed(rl_meta_out, **all_meta)

    return {
        "input_dir": str(input_dir),
        "out_dir": str(out_dir),
        "source_filter": source,
        "perspectives": perspectives,
        "min_ply": min_ply,
        "trajectories_found": len(loaded),
        "trajectories_exported": used_games,
        "skipped": dict(skipped),
        "total_samples": total_samples,
        "shards": shard_paths,
        "rl_meta_out": str(rl_meta_out) if (rl_meta_out is not None and used_games > 0) else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(DEFAULT_TRAJECTORY_DIR),
        help="Directory containing `doudizhu_trajectory.v1` JSON files",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for `belief_shard_*.npz` files",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Only export trajectories recorded with this `--source` label (e.g. 'real')",
    )
    parser.add_argument(
        "--perspectives",
        choices=("all", "my"),
        default="all",
        help="Extract belief samples from all 3 seats ('all') or only the local player ('my')",
    )
    parser.add_argument(
        "--min-ply",
        type=int,
        default=1,
        help="Minimum ply index to include (default: 1, matching self-play data generators)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=50_000,
        help="Maximum samples per output shard (default: 50000)",
    )
    parser.add_argument(
        "--shard-offset",
        type=int,
        default=0,
        help="Starting shard index for `belief_shard_<idx>.npz`",
    )
    parser.add_argument(
        "--rl-meta-out",
        type=str,
        default=None,
        help="Optional `.npz` path for aligned offline-RL episode/reward metadata",
    )
    args = parser.parse_args(argv)

    summary = export_directory(
        input_dir=Path(args.input_dir).expanduser(),
        out_dir=Path(args.out_dir).expanduser(),
        source=args.source,
        perspectives=args.perspectives,
        min_ply=max(0, int(args.min_ply)),
        shard_size=max(1, int(args.shard_size)),
        shard_offset=max(0, int(args.shard_offset)),
        rl_meta_out=Path(args.rl_meta_out).expanduser() if args.rl_meta_out else None,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
