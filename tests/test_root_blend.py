"""Frozen root calibration, play dispatch and independent student weights."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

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
    assert result["stats"]["root_blend"] is True
    assert result["stats"]["resnet_best_action"] == [3]
    assert result["candidates"][0]["resnet_score"] == 0.499
    assert result["candidates"][0]["base_score"] == 0.509
    assert result["candidates"][-1]["base_score"] == 0.499
    reg.root_student = None
    stock = search_play(state, reg, budget_sec=0, workers=1)
    assert stock["best_action"]["cards"] == [3]
    assert stock["stats"]["root_blend"] is False
    assert all(c["base_score"] == c["resnet_score"] for c in stock["candidates"])


def test_bundled_models_are_opt_in_and_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    stock = ModelRegistry()
    assert stock.root_student is None
    monkeypatch.setenv("DOUDIZHU_ROOT_STUDENT_DIR", "BuNdLeD")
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


def test_model_free_commands_ignore_invalid_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DOUDIZHU_ROOT_STUDENT_DIR", str(tmp_path))
    assert main(["legal", "--json", '{"hand":"34567","last_move":""}']) == 0
    assert json.loads(capsys.readouterr().out)["count"] > 0
    with patch("doudizhu_ai.ui.run_watch", return_value=0) as watch:
        assert main(["watch"]) == 0
        watch.assert_called_once()


def test_custom_weights_warn_about_calibration(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    for seat in POSITIONS:
        (tmp_path / f"{seat}.ckpt").touch()
    ModelRegistry(root_student_dir=tmp_path)
    assert "bundled 100M seat RMS calibration" in caplog.text


def test_selfplay_explicit_resnet_bypasses_blend(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DOUDIZHU_ROOT_STUDENT_DIR", "bundled")
    with patch("doudizhu_ai.cli.score_play_root", side_effect=AssertionError):
        assert main(["selfplay", "--games", "1", "--budget", "0",
                     "--landlord-policy", "resnet", "--farmer-policy", "resnet"]) == 0
    assert json.loads(capsys.readouterr().out)["root_blend"] is False


def test_eval_worker_preloads_only_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from research import eval_suite

    candidate, opponent = Mock(), Mock()
    monkeypatch.setattr(eval_suite, "_CUR_REG", None)
    monkeypatch.setattr(eval_suite, "_ORIG_REG", None)
    with patch.object(eval_suite, "ModelRegistry", side_effect=[candidate, opponent]) as factory:
        eval_suite._init_worker()
    candidate.preload_root_student.assert_called_once_with()
    assert factory.call_args.kwargs["root_student_dir"] == "off"
    opponent.preload_root_student.assert_not_called()


def test_replay_distinguishes_blended_and_legacy_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from doudizhu_ai.session import InteractiveSession
    from research.real_games import root_blend_mode

    session = InteractiveSession(
        registry=ModelRegistry(root_student_dir="bundled"), games_dir=tmp_path,
        budget=0, show_wp=False,
    )
    session.handle_line("new landlord 33445566778899TTJJ22 JJ2")
    session.handle_line("reset")
    record = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert root_blend_mode(record) == "on"
    assert "resnet_score" in record["turns"][0]["candidates"][0]
    assert root_blend_mode({"search": {"root_blend": False}}) == "off"
    assert root_blend_mode({"search": {}}) == "unknown"
