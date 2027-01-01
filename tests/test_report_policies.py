import random
from collections import Counter

from research import report_policies as policy
from doudizhu_ai.belief import BeliefConfig, sample_determinizations
from doudizhu_ai.simulation import game_from_deal, random_deal


def test_deadlines():
    assert policy.seconds(0.1, False, False, 54) == 0
    assert policy.seconds(0.005, False, False, 40) == 0.5
    assert policy.seconds(0.005, True, False, 40) == 1


def test_mixture():
    game = game_from_deal(random_deal(random.Random(30)))
    game.step([game.hands["landlord"][0]])
    state = game.to_state()
    for alpha in [0.2, 1]:
        cfg = BeliefConfig(policy.Mixture(policy.get_default_belief_net(), alpha))

        def draw():
            return sample_determinizations(state, 64, random.Random(1), config=cfg)

        worlds, info = draw()
        assert worlds == draw()[0]
        assert info["belief_backend"] == "neural_transformer_ar"
        for w in worlds:
            assert Counter(sum(w.values(), [])) == Counter(sum(game.hands.values(), []))
            assert {p: len(h) for p, h in w.items()} == state.cards_left
            assert Counter(info["locked_landlord_cards"]) <= Counter(w["landlord"])


def test_confirmation_pairs_and_cost_order():
    from research import report_confirm as check

    deals = list(check.sample(123, 2))
    tasks = list(check.jobs(deals))
    assert [(t["idx"], t["alpha"]) for t in tasks] == [
        (0, 0),
        (0, 0.05),
        (1, 0.05),
        (1, 0),
    ]
    assert all(t["budget_sec"] == 0.25 and t["opp_agent"] == "resnet" for t in tasks)
    rows = {(0, "0"): dict(landlord=dict(unit_score=1), peasants=dict(unit_score=-1))}
    import pytest

    with pytest.raises(ValueError):
        check.summarize(rows, 2)
    rows.update(
        {
            (0, "0.05"): dict(landlord=dict(unit_score=1), peasants=dict(unit_score=1)),
            (1, "0"): rows[0, "0"],
            (1, "0.05"): rows[0, "0"],
        }
    )
    result = check.summarize(rows, 2)
    assert result["mean"] == 0.5 and result["se"] == pytest.approx(0.5)
