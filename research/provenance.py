"""Content identities shared by dataset generation and evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.state import POSITIONS


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def resnet_hashes(registry: ModelRegistry) -> dict[str, str]:
    return {pos: digest(registry.resnet_path(pos)) for pos in POSITIONS}


def write_json(path: Path, data: object) -> None:
    """Readers see either the old file or a complete replacement."""
    payload = json.dumps(data, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(payload)
    Path(f.name).replace(path)
