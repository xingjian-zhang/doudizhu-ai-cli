from collections import Counter
import random

import pytest

from doudizhu_ai import search
from doudizhu_ai.belief import BeliefConfig, sample_determinizations
from doudizhu_ai.endgame import solve_perfect_endgame
from doudizhu_ai.simulation import game_from_deal
from research.report_eval import deals, options, summary


def test_sampler_ignores_bids_but_keeps_bottom_cards():
    game = game_from_deal(deals(81, 1)[0])
    game.step([game.hands["landlord"][0]])
    state = game.to_state()
    cfg = BeliefConfig(None, uniform=True)
    before = sample_determinizations(state, 12, random.Random(0), config=cfg)
    state.bid_history = [{"pos": "first", "action": 3}]
    after = sample_determinizations(state, 12, random.Random(0), config=cfg)
    assert before == after and after[1]["belief_backend"] == "rule_v0_uniform"
    for w in after[0]:
        assert {p: len(h) for p, h in w.items()} == state.cards_left
        assert Counter(sum(w.values(), [])) == Counter(sum(game.hands.values(), []))
        assert Counter(after[1]["locked_landlord_cards"]) <= Counter(w["landlord"])


def test_rollouts_only(monkeypatch):
    game = game_from_deal(deals(17, 1)[0])
    monkeypatch.setattr(search, "_load_endgame_fns", lambda: pytest.fail("exact path"))

    class Stub:
        def score_actions_resnet(self, state, actions):
            return [(a, 0.0) for a in actions]

    def check(payload_state, *, solve_leaves):
        assert not solve_leaves
        raise StopIteration

    monkeypatch.setattr(search, "_play_payload", check)
    with pytest.raises(StopIteration):
        search.search_play(game.to_state(), Stub(), workers=1, **options("uniform", 1))


@pytest.mark.parametrize(
    "landlord,partner,expected",
    [
        ([8, 8], [14], [1, -1, -1]),
        ([8, 14], [8], [-1, 1, 1]),
    ],
)
def test_essay_hand(landlord, partner, expected):
    result = solve_perfect_endgame(
        {"landlord_up": [7, 7, 13], "landlord": landlord, "landlord_down": partner},
        "landlord_up",
        [],
        None,
        landlord_moves=5,
        peasant_moves=8,
        candidate_actions=[[7, 7], [13], [7]],
    )
    assert result.solved
    scores = {tuple(a.action): a.landlord_score for a in result.action_scores}
    assert [scores[a] for a in ((7, 7), (13,), (7,))] == expected


def test_missing_pairs_rejected():
    with pytest.raises(ValueError):
        summary([], ["full"], 2)


def test_six_questions_are_about_events_not_card_counts():
    from research.report_diagnostics import events

    assert events([14, 14, 17, 17, 17, 17, 20, 30]) == [True] * 6
    assert events([14, 14, 14, 20]) == [True, False, False, True, False, False]


def test_aggregate_pair_difference():
    from research.report_eval import score

    assert score(dict(landlord={"unit_score": 1}, peasants={"unit_score": -2})) == -0.5
