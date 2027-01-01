"""Regression checks for the second round of report experiments."""

from pathlib import Path

import pytest

from research import report_case, report_diagnostics, report_duel, report_fixed
from doudizhu_ai.search import _RolloutMove


def test_duel_pairs_use_two_sides_as_one_observation():
    costs = {
        k: {"turns": 2, "seconds": 1, "worlds": 96, "pimc_rollout": 1, v: 1}
        for k, v in report_duel.NAMES.items()
    }
    rows = [
        dict(idx=0, landlord=2, peasants=-2, costs=costs),
        dict(idx=1, landlord=-1, peasants=-1, costs=costs),
    ]
    result = report_duel.summarize(rows, 2)
    assert result["score"]["mean"] == -0.5
    assert result["score"]["se"] == pytest.approx(0.5)
    assert result["win_rate"]["mean"] == 0.25
    with pytest.raises(ValueError):
        report_duel.summarize([rows[0], rows[0]], 2)


def test_sampler_backends_must_be_distinct():
    for k, v in report_duel.NAMES.items():
        report_duel.verify_backend(k, v)
        report_duel.verify_backend(k, "deterministic")
    with pytest.raises(ValueError):
        report_duel.verify_backend("uniform", report_duel.NAMES["learned"])


def test_win_constraint_distinguishes_gate_from_sample_mean():
    state = report_case.example().to_state()
    selected = [([17], 0.0), ([], 0.0)]
    # +1 every time vs +4 three times in four and -1 once.
    rows = [[(1, 1), (4, 1)]] * 72 + [[(1, 1), (-1, 0)]] * 24
    gated, mean, values = report_fixed.rank(state, selected, rows)
    assert values == [1, 2.75]
    assert gated == 0 and mean == 1
    assert report_fixed.rank(state, selected, [[(1, 1), (4, 1)]] * 96)[0] == 1


def test_fixed_contrasts_include_unchanged_and_track_skips():
    def row(i, change):
        choices = {k: int(change and k == "learned") for k in report_fixed.METHODS}
        return dict(
            idx=i,
            seat="landlord",
            actions=[[17], []],
            choices=choices,
            scores={k: 2 * v - 1 for k, v in choices.items()},
        )

    summary = report_fixed.summarize(
        [row(0, True), row(1, False), dict(idx=2, skipped=True)], 3
    )
    d = summary["differences"]["learned-uniform"]
    assert summary["skipped"] == 1 and d["n"] == 2
    assert d["mean"] == 1 and d["disagree"] == 1 and d["better"] == 1


def test_replay_bomb_normalization_does_not_change_live_threshold(monkeypatch):
    from research import report_eval as bench

    state = report_case.example().to_state()
    state.bomb_count = 1
    monkeypatch.setattr(report_diagnostics.GameState, "from_dict", lambda _: state)
    monkeypatch.setattr(bench, "model", None, raising=False)
    monkeypatch.setattr(
        report_diagnostics, "score_play_root", lambda *_: [([17], 0.1), ([], 0.0)]
    )
    monkeypatch.setattr(
        report_diagnostics, "evaluate", lambda _s, _m, n, _i: [[(2, 1), (4, 1)]] * n
    )
    calls = []

    def rank(self, first, scale, m, floor):
        calls.append((scale, m, floor))
        return 1

    monkeypatch.setattr(_RolloutMove, "rank", rank)
    row = report_diagnostics.compare(
        (7, dict(state={}, result={"best_action": {"cards": []}}))
    )
    assert calls == [(8, 20, 0.045)] * 24
    assert row["points"][0]["difference"] == 1
    assert row["points"][0]["weighted"] == pytest.approx(0)


def test_each_reveal_retains_the_cards_at_that_turn(monkeypatch):
    from research import report_eval as bench

    monkeypatch.setattr(bench, "raw", None, raising=False)
    monkeypatch.setattr(report_diagnostics, "forecasts", lambda *_: {})
    monkeypatch.setattr(
        report_diagnostics,
        "choose_resnet_action",
        lambda state, _: [] if state.last_move else [state.hand[0]],
    )
    deal = bench.deals(2026122903, 1)[0]
    rows = report_diagnostics.replay((0, deal))
    for row in rows:
        assert len(row["actual"]) == row["state"]["cards_left"][row["target"]]
        assert report_diagnostics.events(row["actual"]) == row["truth"]
    assert rows[0]["actual"] == deal["landlord_down"]


@pytest.mark.parametrize("turn", [0, 1, 2, 12, 13, 14])
def test_rollout_inputs_do_not_reveal_unseen_cards(turn):
    """Redistributing hidden cards cannot alter the acting player's observation."""
    import random
    import numpy as np
    from doudizhu_ai import rollout
    from doudizhu_ai.belief import BeliefConfig, sample_determinizations
    from doudizhu_ai.simulation import game_from_deal
    from research.report_eval import deals

    game = game_from_deal(deals(81, 1)[0])
    for i in range(turn):
        game.step([] if game.last_move else [game.hands[game.pos][0]])
    s = game.to_state()
    hidden, _ = sample_determinizations(
        s, 4, random.Random(209), config=BeliefConfig(None, uniform=True)
    )
    worlds = [game.hands, *hidden]
    assert worlds[0] != worlds[1]
    inputs = rollout._Games(
        worlds,
        [s.three_landlord_cards] * len(worlds),
        s.played_cards,
        s.action_seq,
        s.last_move,
        s.last_move_pos,
        s.bomb_count,
        s.landlord_moves_count,
        s.peasant_moves_count,
        max_plies=4,
    )
    seat = rollout.SEATS.index(s.position)
    for encode in (
        rollout._encode_resnet,
        rollout._encode_student,
        rollout._encode_adp,
    ):
        z, x = encode(inputs, seat, np.arange(len(worlds)))
        for values in (z, x):
            if values.ndim >= 2:
                np.testing.assert_array_equal(
                    values[1:], np.repeat(values[:1], len(hidden), axis=0)
                )


def test_replay_totals_must_match_even_if_both_scores_shift():
    from research import report_check

    rows = [
        dict(deal=0, seat="skipped"),
        dict(deal=1, seat="landlord_down", learned_score=1, learned_mean_score=2),
        dict(deal=2, seat="landlord", learned_score=2, learned_mean_score=-4),
    ]
    replay = dict(
        n=2,
        total=-5,
        idx=2,
        delta=-6,
        learned={"score": 2},
        learned_mean={"score": -4},
    )
    assert report_check.tail(rows, replay)["without"] == 1
    replay["learned"]["score"] = 4
    replay["learned_mean"]["score"] = -2
    with pytest.raises(ValueError, match="outlier score mismatch"):
        report_check.tail(rows, replay)


def test_uniform_events_match_exhaustive_subsets():
    from itertools import combinations
    from research.report_events import event_probs

    for pool, locked in [
        ([8, 8, 14, 14, 17, 20, 30], []),
        ([3, 3, 3, 3, 14, 17, 30], [14, 20]),
        ([8, 8, 9, 9, 9, 9], [8, 8]),
        ([17, 17], [17, 17]),
        ([], [20, 30]),
    ]:
        for n in range(len(pool) + 1):
            outcomes = [
                report_diagnostics.events([*locked, *hand])
                for hand in combinations(pool, n)
            ]
            expected = [sum(col) / len(outcomes) for col in zip(*outcomes)]
            assert event_probs(pool, n, locked) == expected


def test_archived_report_scores_match_summaries():
    from research.report_check import check

    results = check(Path(__file__).resolve().parents[1] / "docs" / "experiments")
    rules = results["learned-rules"]
    assert rules["n"] == 2000
    assert rules["mean"] == pytest.approx(0.14075)
    assert rules["se"] == pytest.approx(0.01902204347)
    assert results["direct"]["mean"] == pytest.approx(0.119)
    assert results["fixed-samplers"]["n"] == 1858
    mix = results["mixture"]
    assert mix["mean"] == pytest.approx(-0.0045)
    assert (mix["gains"], mix["losses"]) == (24, 31)


def test_archived_check_detects_different_pairing():
    from research.report_check import paired_difference, verify

    rows = [
        {"a_landlord": "1", "a_peasants": "-1", "b_landlord": "1", "b_peasants": "-1"},
        {"a_landlord": "2", "a_peasants": "2", "b_landlord": "1", "b_peasants": "-1"},
    ]
    result = paired_difference(rows, "a", "b")
    assert result["n"] == 2
    assert result["mean"] == result["se"] == pytest.approx(1)
    with pytest.raises(ValueError, match="se disagrees"):
        verify("a-b", result, {"mean": 1, "se": 0.5})
