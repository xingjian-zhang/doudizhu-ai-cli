"""Characterize the public play response without wall-clock or model variance."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from doudizhu_ai import search
from doudizhu_ai.state import GameState


def play(state, scores, **options):
    registry = Mock(root_student=None)
    registry.score_actions_resnet.return_value = scores
    return search.search_play(state, registry, workers=1, seed=42, **options)


@pytest.mark.parametrize("budget,adp", [(0, 0.125), (1, 4.0)])
def test_prior_only_score_units_and_winning_move(budget, adp):
    state = GameState(position="landlord", hand=[3, 3], base_score=2)
    result = play(state, [([3, 3], 0.125), ([3], 0)], mode="pimc", budget_sec=budget)
    assert result["strategy_used"] == "base_resnet"
    assert result["win_rate_source"] == "forced_win"
    assert result["win_rate"] == 1
    winner, other = result["candidates"]
    assert winner["base_score"] == winner["resnet_score"] == 0.125
    assert winner["search_adp"] == adp
    assert winner["search_wp"] is None
    assert other["cards"] == [3]  # Display the runner-up even if pruned.


def test_expired_search_reports_only_selected_candidates(monkeypatch):
    state = GameState(position="landlord", hand=[3, 3, 3, 4])
    ticks = iter([0, 2, 2, 2])
    monkeypatch.setattr(search, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    monkeypatch.setattr(search, "sample_determinizations", lambda *a, **kw: ([], {"test": True}))
    result = play(state, [(state.hand, 0.125), ([3], 0.12), ([4], 0)], mode="search", budget_sec=1)
    assert result["win_rate_source"] == "resnet_est"
    assert result["stats"]["belief"] == {"test": True}
    assert [c["cards"] for c in result["candidates"]] == [state.hand, [3]]
    assert result["candidates"][0]["search_adp"] == 2


@pytest.mark.parametrize("worlds,win,expected", [(23, 1, [3]), (24, 1, [4]), (24, 0, [3])])
def test_paired_override_requires_enough_worlds_and_no_win_rate_loss(
    monkeypatch, worlds, win, expected
):
    state = GameState(position="landlord_down", hand=[3, 4])
    ticks = iter([0, 0, 0, 0, 1, 2, 2])
    monkeypatch.setattr(search, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    monkeypatch.setattr(search, "sample_determinizations", lambda *a, **kw: ([{}] * 32, {}))
    batch = Mock(return_value=[[(1, 1), (5, win)]] * worlds)
    monkeypatch.setattr(search, "_eval_play_world_batch", batch)
    result = play(state, [([3], 0.1), ([4], 0.09)], mode="search", budget_sec=1)
    assert result["strategy_used"] == "pimc_rollout"
    assert result["best_action"]["cards"] == expected
    assert result["stats"]["simulations_run"] == 2 * worlds
    assert batch.call_args.args[0]["endgame_leaf_max_cards"] == 0


@pytest.mark.parametrize(
    "mode,solved,expected",
    [("auto", 3, "base_resnet"), ("auto", 4, "endgame_exact"), ("endgame", 1, "endgame_exact")],
)
def test_partial_solver_rows_are_excluded(monkeypatch, mode, solved, expected):
    state = GameState(
        position="landlord", hand=[3, 4], cards_left=dict.fromkeys(search.POSITIONS, 2)
    )

    def solve(hands, **kwargs):
        return SimpleNamespace(
            solved=True,
            nodes_searched=7,
            action_scores=[
                SimpleNamespace(action=[3], solved=True, landlord_score=-1),
                SimpleNamespace(action=[4], solved=hands["index"] < solved, landlord_score=1),
            ],
        )

    monkeypatch.setattr(search, "_load_endgame_fns", lambda: (lambda counts: True, solve))
    worlds = [{"index": i} for i in range(4)]
    monkeypatch.setattr(search, "sample_determinizations", lambda *a, **kw: (worlds, {"probe": 4}))
    result = play(state, [([3], 0.1), ([4], 0)], mode=mode)
    assert result["strategy_used"] == expected
    assert result["stats"]["nodes_searched"] == 28
    assert result["stats"]["belief"] == {"probe": 4}
    if expected == "endgame_exact":
        assert result["best_action"]["cards"] == [4]
        assert all(c["exact_solved"] == solved for c in result["candidates"])
    else:
        assert result["best_action"]["cards"] == [3]


@pytest.mark.parametrize("position,expected", [("landlord_down", [3]), ("landlord", [4])])
def test_imperfect_information_verification(monkeypatch, position, expected):
    """A farmer vetoes a losing override. A landlord can confirm a marginal gain."""
    state = GameState(position=position, hand=[3, 4], cards_left=dict.fromkeys(search.POSITIONS, 2))
    registry = search.ModelRegistry()
    monkeypatch.setattr(registry, "score_actions_resnet", lambda *a: [([3], 0.1), ([4], 0.09)])
    monkeypatch.setattr(registry, "load_resnet", Mock())
    monkeypatch.setattr(registry, "load_student", Mock())
    monkeypatch.setattr(registry, "load_adp", Mock())
    monkeypatch.setattr(search, "time", SimpleNamespace(perf_counter=lambda: 0))

    def solve(hands, **kwargs):
        # Farmer always gains from [4] in perfect information. The landlord
        # gains on average but the variance keeps [3] ahead before verification.
        score = -2 if position == "landlord_down" else (4 if hands["index"] == 0 else -1)
        return SimpleNamespace(
            solved=True,
            nodes_searched=1,
            action_scores=[
                SimpleNamespace(action=[4], solved=True, landlord_score=score),
                SimpleNamespace(action=[3], solved=True, landlord_score=0),
            ],
        )

    monkeypatch.setattr(search, "_load_endgame_fns", lambda: (lambda counts: True, solve))

    def sample(state, n, **kwargs):
        return ([{"index": i} for i in range(4 if kwargs.get("stratified") else n)], {})

    monkeypatch.setattr(search, "sample_determinizations", sample)
    gain = 1 if position == "landlord" else -1
    batch = Mock(return_value=[[(0, 0), (gain, 1)]] * 16)
    monkeypatch.setattr(search, "_eval_play_world_batch", batch)
    result = search.search_play(state, registry, workers=1, seed=42)
    assert result["strategy_used"] == "endgame_exact"
    assert result["best_action"]["cards"] == expected
    assert batch.call_args.args[0]["endgame_leaf_max_cards"] == 0
    assert batch.call_args.args[2] == [[3], [4]]
