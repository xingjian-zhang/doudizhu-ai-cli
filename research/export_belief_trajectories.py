#!/usr/bin/env python3
"""Export saved `doudizhu_trajectory.v1` games into `belief_shard_*.npz` shards.

The exported `.npz` files use the exact keys, shapes, and `uint8` dtypes produced
by `research/gen_resnet_belief_data.py` and consumed by `research/train_belief_tf_v2.py`:
    seat (N,), my_hand (N,15), played (N,3,15), bottom (N,15),
    seq32 (N,32,15), cards_left (N,3), opp0 (N,15), opp1 (N,15).

Optionally writes an aligned JSONL sidecar (`--rl-meta-out`) with episode-level
outcomes, table scores, per-ply rewards, and live belief prediction summaries
for offline RL and post-hoc belief evaluation.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from doudizhu_ai.belief_net import _POS_TO_SEAT, _counts_from_cards, extract_canonical_state_np
from doudizhu_ai.cards import FULL_DECK_COUNTS
from doudizhu_ai.state import INITIAL_HAND_SIZES, POSITIONS, GameState
from doudizhu_ai.trajectory import (
    DEFAULT_TRAJECTORY_DIR,
    TRAJECTORY_SCHEMA,
    reconstruct_hands_per_ply,
)

SHARD_KEYS: tuple[str, ...] = (
    "seat",
    "my_hand",
    "played",
    "bottom",
    "seq32",
    "cards_left",
    "opp0",
    "opp1",
)


def _validate_initial_hands(
    initial_hands: dict[str, list[int]],
    bottom: list[int],
) -> bool:
    """Verify 54-card deck conservation, 20/17/17 hand sizes, and bottom inclusion."""
    if not isinstance(initial_hands, dict):
        return False
    deck = collections.Counter()
    for pos in POSITIONS:
        cards = initial_hands.get(pos)
        if not isinstance(cards, list) or len(cards) != INITIAL_HAND_SIZES[pos]:
            return False
        deck.update(cards)
    if deck != FULL_DECK_COUNTS:
        return False
    if bottom and (collections.Counter(bottom) - collections.Counter(initial_hands["landlord"])):
        return False
    return True


def extract_belief_samples_from_trajectory(
    record: dict[str, Any],
    *,
    perspectives: str = "all",
    min_ply: int = 1,
    allow_missing_bottom: bool = False,
    episode_id: str = "",
) -> tuple[dict[str, np.ndarray] | None, list[dict[str, Any]], str | None]:
    """Extract canonical Belief Transformer training samples from one trajectory dict.

    Args:
        record: Loaded `doudizhu_trajectory.v1` JSON object.
        perspectives: `"all"` extracts from every acting seat's view; `"my"`
            extracts only from `record["position"]`'s turns.
        min_ply: Zero-based minimum ply index to include (default 1, skipping
            the blind opening move where no plays have been observed yet).
        allow_missing_bottom: If False (default), skip games missing the 3
            landlord bottom cards to avoid misleading zero-bottom features.
        episode_id: Identifier recorded in offline-RL metadata rows.

    Returns:
        `(arrays_dict, rl_meta_rows, skip_reason)`. If skipped, `arrays_dict` is
        `None` and `skip_reason` is a short tag.
    """
    if record.get("schema") != TRAJECTORY_SCHEMA:
        return None, [], "wrong_schema"
    if record.get("has_sync"):
        return None, [], "has_sync"
    if not record.get("ground_truth_complete"):
        return None, [], "incomplete_ground_truth"

    bottom = [int(c) for c in (record.get("three_landlord_cards") or [])]
    if not allow_missing_bottom and len(bottom) != 3:
        return None, [], "missing_bottom"

    raw_init = record.get("initial_hands")
    if not isinstance(raw_init, dict):
        return None, [], "missing_initial_hands"
    initial_hands = {pos: sorted(int(c) for c in raw_init.get(pos, [])) for pos in POSITIONS}
    if not _validate_initial_hands(initial_hands, bottom):
        return None, [], "invalid_initial_hands"

    steps = record.get("steps") or []
    if not steps:
        return None, [], "no_steps"

    action_seq: list[tuple[str, list[int]]] = [
        (str(st["actor"]), sorted(int(c) for c in (st.get("action") or []))) for st in steps
    ]
    try:
        hands_per_ply = reconstruct_hands_per_ply(initial_hands, action_seq)
    except ValueError:
        return None, [], "inconsistent_action_seq"

    my_pos = str(record.get("position", ""))
    outcome = record.get("outcome") or {}
    terminal_scores = outcome.get("terminal_scores") or {}
    table_score = (record.get("table_result") or {}).get("score")

    played: dict[str, list[int]] = {pos: [] for pos in POSITIONS}
    prefix_seq: list[tuple[str, list[int]]] = []

    bufs: dict[str, list[Any]] = {k: [] for k in SHARD_KEYS}
    meta_rows: list[dict[str, Any]] = []

    for ply_idx, (st, (actor, move)) in enumerate(zip(steps, action_seq)):
        hands_now = hands_per_ply[ply_idx]
        cards_left = {pos: len(hands_now[pos]) for pos in POSITIONS}

        include_seat = perspectives == "all" or actor == my_pos
        if include_seat and ply_idx >= min_ply:
            seat = _POS_TO_SEAT[actor]
            opp0_pos = POSITIONS[(seat + 1) % 3]
            opp1_pos = POSITIONS[(seat + 2) % 3]
            if cards_left[opp0_pos] > 0 and cards_left[opp1_pos] > 0:
                state = GameState(
                    position=actor,
                    hand=list(hands_now[actor]),
                    three_landlord_cards=list(bottom),
                    played_cards={p: list(played[p]) for p in POSITIONS},
                    action_seq=list(prefix_seq),
                    cards_left=dict(cards_left),
                )
                canon = extract_canonical_state_np(state)
                opp0_cnt = _counts_from_cards(hands_now[opp0_pos])
                opp1_cnt = _counts_from_cards(hands_now[opp1_pos])

                bufs["seat"].append(np.uint8(canon["seat"]))
                bufs["my_hand"].append(canon["my_hand"].astype(np.uint8))
                bufs["played"].append(canon["played"].astype(np.uint8))
                bufs["bottom"].append(canon["bottom"].astype(np.uint8))
                bufs["seq32"].append(canon["seq32"].astype(np.uint8))
                bufs["cards_left"].append(canon["cards_left"].astype(np.uint8))
                bufs["opp0"].append(opp0_cnt.astype(np.uint8))
                bufs["opp1"].append(opp1_cnt.astype(np.uint8))

                meta_rows.append(
                    {
                        "episode_id": episode_id,
                        "ply": ply_idx + 1,
                        "actor": actor,
                        "seat": int(seat),
                        "is_my_turn": actor == my_pos,
                        "my_pos": my_pos,
                        "action": list(move),
                        "action_source": st.get("action_source"),
                        "source": record.get("source"),
                        "we_won": outcome.get("we_won"),
                        "my_score": outcome.get("my_score"),
                        "actor_terminal_score": terminal_scores.get(actor),
                        "table_score": table_score,
                        "step_reward": st.get("reward", 0.0),
                        "live_belief": st.get("belief"),
                    }
                )

        if move:
            played[actor].extend(move)
        prefix_seq.append((actor, move))

    if not bufs["seat"]:
        return None, [], "no_valid_samples"

    arrays = {
        "seat": np.asarray(bufs["seat"], dtype=np.uint8),
        "my_hand": np.stack(bufs["my_hand"], axis=0).astype(np.uint8),
        "played": np.stack(bufs["played"], axis=0).astype(np.uint8),
        "bottom": np.stack(bufs["bottom"], axis=0).astype(np.uint8),
        "seq32": np.stack(bufs["seq32"], axis=0).astype(np.uint8),
        "cards_left": np.stack(bufs["cards_left"], axis=0).astype(np.uint8),
        "opp0": np.stack(bufs["opp0"], axis=0).astype(np.uint8),
        "opp1": np.stack(bufs["opp1"], axis=0).astype(np.uint8),
    }
    return arrays, meta_rows, None


def export_trajectories_to_shards(
    *,
    input_dir: Path,
    out_dir: Path,
    source: str | None = None,
    perspectives: str = "all",
    min_ply: int = 1,
    allow_missing_bottom: bool = False,
    shard_size: int = 50_000,
    shard_offset: int = 0,
    rl_meta_out: Path | None = None,
) -> dict[str, Any]:
    """Convert all matching trajectory JSON files in `input_dir` to `.npz` shards."""
    if shard_size < 1:
        raise ValueError("shard_size must be >= 1")

    files = sorted(input_dir.glob("*.json")) if input_dir.exists() else []
    skip_counts: dict[str, int] = collections.Counter()
    games_used = 0
    all_arrays: dict[str, list[np.ndarray]] = {k: [] for k in SHARD_KEYS}
    all_meta: list[dict[str, Any]] = []

    for path in files:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skip_counts["unreadable_json"] += 1
            continue
        if source is not None and record.get("source") != source:
            skip_counts["source_filtered"] += 1
            continue

        arrays, meta_rows, skip_reason = extract_belief_samples_from_trajectory(
            record,
            perspectives=perspectives,
            min_ply=min_ply,
            allow_missing_bottom=allow_missing_bottom,
            episode_id=path.name,
        )
        if arrays is None:
            skip_counts[skip_reason or "skipped"] += 1
            continue

        games_used += 1
        for k in SHARD_KEYS:
            all_arrays[k].append(arrays[k])
        all_meta.extend(meta_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    shards_written: list[str] = []
    total_samples = 0

    if games_used > 0:
        merged = {k: np.concatenate(all_arrays[k], axis=0) for k in SHARD_KEYS}
        total_samples = int(merged["seat"].shape[0])
        for idx, start in enumerate(range(0, total_samples, shard_size)):
            end = min(total_samples, start + shard_size)
            shard_id = shard_offset + idx
            shard_path = out_dir / f"belief_shard_{shard_id:03d}.npz"
            np.savez_compressed(shard_path, **{k: merged[k][start:end] for k in SHARD_KEYS})
            shards_written.append(str(shard_path))

    if rl_meta_out is not None:
        rl_meta_out.parent.mkdir(parents=True, exist_ok=True)
        with rl_meta_out.open("w", encoding="utf-8") as fh:
            for row in all_meta:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "input_dir": str(input_dir),
        "out_dir": str(out_dir),
        "files_scanned": len(files),
        "games_used": games_used,
        "samples_exported": total_samples,
        "shards_written": shards_written,
        "skipped": dict(skip_counts),
        "rl_meta_out": str(rl_meta_out) if rl_meta_out is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--input-dir",
        type=str,
        default=str(DEFAULT_TRAJECTORY_DIR),
        help="Directory containing doudizhu_trajectory.v1 JSON files (default: ~/.doudizhu_ai/trajectories)",
    )
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for belief_shard_*.npz files")
    ap.add_argument("--source", type=str, default=None, help="Only include trajectories with this --source label")
    ap.add_argument(
        "--perspectives",
        choices=("all", "my"),
        default="all",
        help="Extract belief samples from all 3 acting seats or only the local player's turns (default: all)",
    )
    ap.add_argument(
        "--min-ply",
        type=int,
        default=1,
        help="Zero-based minimum ply index to export (default: 1, skipping blind opening)",
    )
    ap.add_argument(
        "--allow-missing-bottom",
        action="store_true",
        help="Include trajectories where three_landlord_cards was not recorded",
    )
    ap.add_argument("--shard-size", type=int, default=50_000, help="Max samples per belief_shard_*.npz file")
    ap.add_argument("--shard-offset", type=int, default=0, help="Starting shard index (default: 0)")
    ap.add_argument(
        "--rl-meta-out",
        type=str,
        default=None,
        help="Optional JSONL path for aligned per-sample offline-RL metadata and live belief summaries",
    )
    args = ap.parse_args(argv)

    summary = export_trajectories_to_shards(
        input_dir=Path(args.input_dir).expanduser(),
        out_dir=Path(args.out_dir).expanduser(),
        source=args.source,
        perspectives=args.perspectives,
        min_ply=args.min_ply,
        allow_missing_bottom=args.allow_missing_bottom,
        shard_size=args.shard_size,
        shard_offset=args.shard_offset,
        rl_meta_out=Path(args.rl_meta_out).expanduser() if args.rl_meta_out else None,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
