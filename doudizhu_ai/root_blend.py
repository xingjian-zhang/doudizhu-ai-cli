"""Optional DMC tie-breaker for the play root, before top-K pruning."""

from __future__ import annotations

from doudizhu_ai.cards import is_bomb_or_rocket
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.state import GameState

# Frozen 100M calibration. ResNet scores use 1/8 of the comparison scale.
_RESNET_SCALE = 8.0
_MARGIN = 0.08
_STUDENT_RMS = {"landlord": 1.370, "landlord_down": 1.330, "landlord_up": 1.307}


def score_play_root(
    state: GameState, registry: ModelRegistry, actions: list[list[int]]
) -> list[tuple[list[int], float]]:
    """Return the play prior used for instant decisions and Search ranking."""
    return blend_root_scores(state, registry, registry.score_actions_resnet(state, actions))


def blend_root_scores(
    state: GameState, registry: ModelRegistry, scores: list[tuple[list[int], float]]
) -> list[tuple[list[int], float]]:
    """Adjust ranking and shrinkage priors, including endgame, without mutating scores."""
    student = getattr(registry, "root_student", None)
    if student is None or len(scores) < 2:
        return scores

    best, top = max(scores, key=lambda pair: pair[1])
    if is_bomb_or_rocket(best) or any(len(a) == len(state.hand) for a, _ in scores):
        return scores

    close = [
        a for a, q in scores
        if (top - q) * _RESNET_SCALE <= _MARGIN and not is_bomb_or_rocket(a)
    ]
    if len(close) < 2:
        return scores

    values = {tuple(sorted(a)): q for a, q in student.score_actions_student(state, close)}
    baseline = values[tuple(sorted(best))]
    gain = 0.5 / _STUDENT_RMS[state.position]
    bonuses = {
        key: min(_MARGIN, max(0.0, gain * (q - baseline))) for key, q in values.items()
    }
    # Keep legal action order for stable ties, including pass.
    return [(a, q + bonuses.get(tuple(sorted(a)), 0.0) / _RESNET_SCALE) for a, q in scores]
