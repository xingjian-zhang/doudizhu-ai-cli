"""Stable logical shards for generators and content-checked training splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.provenance import digest, write_json


def shard_sizes(total: int, shards: int, offset: int = 0) -> list[tuple[int, int]]:
    if total < 1 or shards < 1 or offset < 0:
        raise ValueError("Expected positive work and shard counts and a nonnegative offset")
    size, extra = divmod(total, shards)
    return [(offset + i, size + int(i < extra)) for i in range(min(total, shards))]


def plan_shards(args: argparse.Namespace, total: int, prefixes: tuple[str, ...]) -> list[tuple[int, int]]:
    if args.procs < 1 or getattr(args, "batch_size", 1) < 1:
        raise ValueError("Process and batch sizes must be positive")
    plan = shard_sizes(total, args.shards if args.shards is not None else args.procs, args.shard_offset)
    for index, _ in plan:
        for prefix in prefixes:
            path = Path(args.out_dir) / f"{prefix}_shard_{index:03d}.npz"
            if path.exists():
                raise FileExistsError(f"{path} already exists. Choose a new directory or shard offset.")
    return plan


def record_shard(args, script: str, result: dict[str, int], target: int, seed: int) -> None:
    name = Path(script).stem
    index = result["shard"]
    actual = result.get("states", result["games"])
    write_json(Path(args.out_dir) / f"{name}_{index:03d}.json", {
        "generator": name, "args": vars(args), "seed": seed, "target": target,
        "result": result, "complete": actual == target,
    })
    if actual != target:
        raise RuntimeError(f"Shard {index} produced {actual} of {target} requested samples")


def record_split(args, *, inputs: dict[str, Path] | None = None, **groups: list[str]) -> None:
    """Pin data order and initialization before training, rejecting duplicated shard contents."""
    if getattr(args, "val_shards", 1) <= 0:
        raise ValueError("--val-shards must be positive")
    seen: dict[str, str] = {}
    manifest = {}
    for name, files in groups.items():
        if not files:
            raise ValueError(f"Empty split {name}")
        manifest[name] = []
        for file in files:
            sha = digest(Path(file))
            if sha in seen:
                raise ValueError(f"Duplicate shard contents in {file} and {seen[sha]}")
            seen[sha] = file
            manifest[name].append({"path": str(Path(file).resolve()), "sha256": sha})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"{args.seat}_split.json" if hasattr(args, "seat") else "split.json")
    record = {
        "args": vars(args), "splits": manifest,
        "initial_weights": {k: {"path": str(p), "sha256": digest(p)} for k, p in (inputs or {}).items()},
    }
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Run differs from {path}. Use a new output directory.")
    else:
        write_json(path, record)
