"""Frozen root calibration, play dispatch and independent student weights."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from doudizhu_ai.cli import main
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.root_blend import score_play_root
from doudizhu_ai.search import _extract_registry_kwargs, search_play
from doudizhu_ai.state import POSITIONS, GameState


def _registry(scores):
    reg = Mock(spec=ModelRegistry)
    reg.score_actions_resnet.return_value = scores
    reg.root_student = Mock(spec=ModelRegistry)
    return reg


@pytest.mark.parametrize("seat,rms", list(zip(POSITIONS, (1.370, 1.330, 1.307))))
def test_close_moves_only_and_seat_calibration(seat: str, rms: float) -> None:
    state = GameState(position=seat, hand=[3, 4, 5, 6, 20, 30])
    scores = [([3], 0.0), ([], -0.001), ([4], -0.01), ([5], -0.011), ([20, 30], 0.0)]
    reg = _registry(scores)
    reg.root_student.score_actions_student.return_value = [
        ([], 0.1), ([4], 10.0), ([3], 0.0)
    ]
    result = score_play_root(state, reg, [a for a, _ in scores])
    reg.root_student.score_actions_student.assert_called_once_with(state, [[3], [], [4]])
    assert result == [
        ([3], 0.0), ([], -0.001 + 0.5 / rms * 0.1 / 8), ([4], 0.0), *scores[3:]
    ]


@pytest.mark.parametrize("scores", [
    [([], 0.0)],
    [([3], 0.0), ([4], -0.011)],
    [([20, 30], 0.0), ([3], 0.0)],
    [([3] * 4, 0.0), ([4], 0.0)],
    [([3], 0.0), ([4], 0.0), ([3, 3, 3, 4], -1.0)],
])
def test_skip_student_for_protected_or_clear_moves(scores) -> None:
    state = GameState(position="landlord", hand=[3, 3, 3, 4])
    reg = _registry(scores)
    assert score_play_root(state, reg, [a for a, _ in scores]) is scores
    reg.root_student.score_actions_student.assert_not_called()


def test_fast_play_promotes_challenger_without_mutating_base() -> None:
    state = GameState(position="landlord", hand=[3, 4, 5])
    base = [([3], 0.5), ([4], 0.499), ([5], 0.499)]
    reg = _registry(base)
    reg.root_student.score_actions_student.return_value = [
        ([3], 0.0), ([4], -1.0), ([5], 1.0)
    ]
    result = search_play(state, reg, budget_sec=0, workers=1)
    assert result["best_action"]["cards"] == [5]
    assert result["candidates"][-1]["base_score"] == 0.499
    reg.root_student = None
    assert search_play(state, reg, budget_sec=0, workers=1)["best_action"]["cards"] == [3]


def test_bundled_models_are_opt_in_and_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOUDIZHU_ROOT_STUDENT_DIR", raising=False)
    stock = ModelRegistry()
    assert stock.root_student is None
    monkeypatch.setenv("DOUDIZHU_ROOT_STUDENT_DIR", "bundled")
    assert ModelRegistry(root_student_dir="off").root_student is None
    reg = ModelRegistry()
    assert reg.student_dir == stock.student_dir
    assert reg.root_student is not None
    assert reg.root_student.student_dir != reg.student_dir
    worker = ModelRegistry(**_extract_registry_kwargs(reg))
    assert worker.root_student is None
    assert worker.student_dir == stock.student_dir
    reg.preload_root_student()
    assert set(reg.root_student._fast_student) == set(POSITIONS)
    models = reg.root_student.load_student()
    assert set(models) == set(POSITIONS)
    assert all(not model.training for model in models.values())
    assert reg.root_student.load_student() is models
    assert reg._student is None


def test_explicit_incomplete_directory_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "landlord.ckpt").touch()
    with pytest.raises(FileNotFoundError, match="root student"):
        ModelRegistry(root_student_dir=tmp_path)


def test_missing_weights_preserve_cli_error_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DOUDIZHU_ROOT_STUDENT_DIR", str(tmp_path))
    assert main(["selfplay", "--games", "1", "--budget", "0"]) == 1
    assert "root student" in json.loads(capsys.readouterr().err)["error"]
