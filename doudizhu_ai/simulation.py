"""Full-information game progression for self-play, benchmarks and frozen deals."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from doudizhu_ai.cards import FULL_DECK, is_bomb_or_rocket, legal_actions
from doudizhu_ai.models import ModelRegistry
from doudizhu_ai.state import NEXT_POS, POSITIONS, GameState


@dataclass
class MutableGame:
    hands: dict[str, list[int]]
    three_landlord_cards: list[int]
    played_cards: dict[str, list[int]]
    action_seq: list[tuple[str, list[int]]]
    last_move: list[int]
    last_move_pos: str | None
    bomb_count: int
    landlord_moves: int
    peasant_moves: int
    pos: str
    turns: int = 0

    def clone(self) -> MutableGame:
        return MutableGame(
            hands={p: list(self.hands[p]) for p in POSITIONS},
            three_landlord_cards=list(self.three_landlord_cards),
            played_cards={p: list(self.played_cards[p]) for p in POSITIONS},
            action_seq=[(p, list(a)) for p, a in self.action_seq],
            last_move=list(self.last_move),
            last_move_pos=self.last_move_pos,
            bomb_count=self.bomb_count,
            landlord_moves=self.landlord_moves,
            peasant_moves=self.peasant_moves,
            pos=self.pos,
            turns=self.turns,
        )

    def to_state(self, position: str | None = None) -> GameState:
        pos = position or self.pos
        return GameState(
            position=pos,
            hand=list(self.hands[pos]),
            three_landlord_cards=list(self.three_landlord_cards),
            played_cards={p: list(self.played_cards[p]) for p in POSITIONS},
            action_seq=list(self.action_seq),
            cards_left={p: len(self.hands[p]) for p in POSITIONS},
            last_move=list(self.last_move),
            last_move_pos=self.last_move_pos,
            bomb_count=self.bomb_count,
            landlord_moves_count=self.landlord_moves,
            peasant_moves_count=self.peasant_moves,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hands": {p: list(self.hands[p]) for p in POSITIONS},
            "three_landlord_cards": list(self.three_landlord_cards),
            "played_cards": {p: list(self.played_cards[p]) for p in POSITIONS},
            "action_seq": [[p, list(a)] for p, a in self.action_seq],
            "last_move": list(self.last_move),
            "last_move_pos": self.last_move_pos,
            "bomb_count": self.bomb_count,
            "landlord_moves": self.landlord_moves,
            "peasant_moves": self.peasant_moves,
            "pos": self.pos,
            "turns": self.turns,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MutableGame:
        return cls(
            hands={p: [int(c) for c in d["hands"][p]] for p in POSITIONS},
            three_landlord_cards=[int(c) for c in d["three_landlord_cards"]],
            played_cards={p: [int(c) for c in d["played_cards"][p]] for p in POSITIONS},
            action_seq=[(p, [int(c) for c in a]) for p, a in d["action_seq"]],
            last_move=[int(c) for c in d["last_move"]],
            last_move_pos=d["last_move_pos"],
            bomb_count=int(d["bomb_count"]),
            landlord_moves=int(d["landlord_moves"]),
            peasant_moves=int(d["peasant_moves"]),
            pos=str(d["pos"]),
            turns=int(d.get("turns", 0)),
        )

    def step(self, action: list[int]) -> str | None:
        pos = self.pos
        self.action_seq.append((pos, list(action)))
        self.turns += 1

        if action:
            for c in action:
                self.hands[pos].remove(c)
            self.played_cards[pos].extend(action)
            self.played_cards[pos].sort()
            if is_bomb_or_rocket(action):
                self.bomb_count += 1
            if pos == "landlord":
                self.landlord_moves += 1
            else:
                self.peasant_moves += 1
            self.last_move = list(action)
            self.last_move_pos = pos

            if len(self.hands[pos]) == 0:
                return "landlord" if pos == "landlord" else "peasants"

        next_pos = NEXT_POS[pos]
        if self.last_move_pos == next_pos:
            self.last_move = []
            self.last_move_pos = None
        self.pos = next_pos
        return None


def classic_auction(ask: Callable[[int], str]) -> tuple[int | None, int]:
    """Return landlord and base stake. The caller gets one final chance after a rob."""
    caller = next((seat for seat in range(3) if ask(seat) == "call"), None)
    if caller is None:
        return None, 0
    landlord, robs = caller, 0
    for seat in range(caller + 1, 3):
        if ask(seat) == "rob":
            landlord, robs = seat, robs + 1
    if robs and ask(caller) == "rob":
        landlord, robs = caller, robs + 1
    return landlord, 2**robs


def random_deal(rng: random.Random) -> dict[str, list[int]]:
    deck = list(FULL_DECK)
    rng.shuffle(deck)
    bottom = sorted(deck[:3])
    return {
        "landlord": sorted(deck[3:20] + bottom),
        "landlord_down": sorted(deck[20:37]),
        "landlord_up": sorted(deck[37:54]),
        "three_landlord_cards": bottom,
    }


def game_from_deal(deal: dict[str, list[int]]) -> MutableGame:
    return MutableGame(
        hands={p: sorted(int(c) for c in deal[p]) for p in POSITIONS},
        three_landlord_cards=sorted(int(c) for c in deal["three_landlord_cards"]),
        played_cards={p: [] for p in POSITIONS},
        action_seq=[],
        last_move=[],
        last_move_pos=None,
        bomb_count=0,
        landlord_moves=0,
        peasant_moves=0,
        pos="landlord",
        turns=0,
    )


def choose_resnet_action(state: GameState, registry: ModelRegistry) -> list[int]:
    actions = legal_actions(state.hand, state.last_move)
    if len(actions) == 1:
        return list(actions[0])
    scored = registry.score_actions_resnet(state, actions)
    return list(max(scored, key=lambda x: x[1])[0])
