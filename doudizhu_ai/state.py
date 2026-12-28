"""Classic Dou Dizhu game state schema, JSON validation, and terminal scoring."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any

from doudizhu_ai.cards import (
    FULL_DECK_COUNTS,
    compute_unseen_cards,
    format_cards,
    format_compact,
    is_bomb_or_rocket,
    parse_cards,
)

def validate_budget(value: float | str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("budget must be finite and >= 0")
    return seconds


def locked_bottom_cards(bottom: list[int], played: list[int], unseen: list[int], slots: int) -> list[int]:
    """Minimum cards still held by the landlord, from a farmer's perspective."""
    locked = collections.Counter(bottom) - collections.Counter(played)
    if locked.total() > slots or locked - collections.Counter(unseen):
        raise ValueError("three_landlord_cards conflict with known cards or landlord's remaining count")
    return sorted(locked.elements())


POSITIONS: tuple[str, str, str] = ("landlord", "landlord_down", "landlord_up")

NEXT_POS: dict[str, str] = {
    "landlord": "landlord_down",
    "landlord_down": "landlord_up",
    "landlord_up": "landlord",
}

PREV_POS: dict[str, str] = {
    "landlord": "landlord_up",
    "landlord_down": "landlord",
    "landlord_up": "landlord_down",
}

INITIAL_HAND_SIZES: dict[str, int] = {
    "landlord": 20,
    "landlord_down": 17,
    "landlord_up": 17,
}


def _default_played_cards() -> dict[str, list[int]]:
    return {"landlord": [], "landlord_down": [], "landlord_up": []}


def _default_cards_left() -> dict[str, int]:
    return {"landlord": 20, "landlord_down": 17, "landlord_up": 17}


def _default_multipliers() -> dict[str, int]:
    return {"landlord": 1, "landlord_down": 1, "landlord_up": 1}


def _parse_action_seq(raw_seq: Any) -> list[tuple[str, list[int]]]:
    if not raw_seq:
        return []
    out: list[tuple[str, list[int]]] = []
    for idx, entry in enumerate(raw_seq):
        if isinstance(entry, dict):
            pos = entry.get("position", entry.get("pos", POSITIONS[idx % 3]))
            cards_raw = entry.get("cards", entry.get("action", []))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[0], str):
            pos, cards_raw = entry[0], entry[1]
        else:
            pos = POSITIONS[idx % 3]
            cards_raw = entry
        if pos not in POSITIONS:
            raise ValueError(f"Invalid position in action_seq[{idx}]: {pos!r}")
        out.append((pos, parse_cards(cards_raw)))
    return out


def _infer_last_move(
    action_seq: list[tuple[str, list[int]]],
    acting_position: str,
) -> tuple[list[int], str | None]:
    if not action_seq:
        return [], None
    last_pos, last_cards = action_seq[-1]
    if last_cards:
        if last_pos == acting_position:
            return [], None
        return list(last_cards), last_pos
    if len(action_seq) >= 2:
        prev_pos, prev_cards = action_seq[-2]
        if prev_cards:
            if prev_pos == acting_position:
                return [], None
            return list(prev_cards), prev_pos
    return [], None


@dataclass
class GameState:
    """Observable state of a Classic Dou Dizhu hand from the acting player's view."""

    position: str
    hand: list[int]
    three_landlord_cards: list[int] = field(default_factory=list)
    played_cards: dict[str, list[int]] = field(default_factory=_default_played_cards)
    action_seq: list[tuple[str, list[int]]] = field(default_factory=list)
    cards_left: dict[str, int] = field(default_factory=_default_cards_left)
    last_move: list[int] = field(default_factory=list)
    last_move_pos: str | None = None
    bomb_count: int = 0
    base_score: int = 1
    multipliers: dict[str, int] = field(default_factory=_default_multipliers)
    bid_history: list[dict[str, Any]] = field(default_factory=list)
    max_multiplier: int | None = None
    landlord_moves_count: int = 0
    peasant_moves_count: int = 0

    def __post_init__(self) -> None:
        if self.position not in POSITIONS:
            raise ValueError(f"Invalid position: {self.position!r}. Must be one of {POSITIONS}")
        self.hand = sorted(self.hand)
        self.three_landlord_cards = sorted(self.three_landlord_cards)
        self.last_move = sorted(self.last_move)
        for pos in POSITIONS:
            self.played_cards.setdefault(pos, [])
            self.multipliers.setdefault(pos, 1)

    @property
    def last_move_by_player(self) -> dict[str, list[int]]:
        """Most recent action (including pass []) played by each position, matching DouZero."""
        last_by_pos: dict[str, list[int]] = {pos: [] for pos in POSITIONS}
        for pos, cards in self.action_seq:
            last_by_pos[pos] = list(cards)
        # If action_seq was omitted but last_move + last_move_pos were supplied directly:
        if not self.action_seq and self.last_move and self.last_move_pos in POSITIONS:
            last_by_pos[self.last_move_pos] = list(self.last_move)
        return last_by_pos

    def remaining_three_landlord_cards(self) -> list[int]:
        """Unplayed subset of `three_landlord_cards` still held by Landlord.

        Matches DouZero/AlphaDou's `GameEnv.step` removal semantics.
        """
        if not self.three_landlord_cards:
            return []
        rem = list(self.three_landlord_cards)
        for c in self.played_cards.get("landlord", []):
            if c in rem:
                rem.remove(c)
        rem.sort()
        return rem

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameState":
        """Parse and validate a GameState from an agent-friendly JSON dictionary.

        Automatically derives omitted fields (`played_cards`, `cards_left`,
        `last_move`, `last_move_pos`, `bomb_count`, `landlord_moves_count`,
        `peasant_moves_count`) from `action_seq` and checks deck consistency.
        """
        if not isinstance(data, dict):
            raise ValueError("GameState JSON payload must be a dict")

        position = data.get("position")
        if position not in POSITIONS:
            raise ValueError(f"Invalid or missing 'position': {position!r}")

        if "hand" not in data:
            raise ValueError("Missing required field 'hand'")
        hand = parse_cards(data["hand"])

        three_landlord_cards = parse_cards(data.get("three_landlord_cards", []))
        if len(three_landlord_cards) not in (0, 3):
            # Allow <=3 if caller explicitly passed remaining bottom cards, reject >3
            if len(three_landlord_cards) > 3:
                raise ValueError(
                    f"three_landlord_cards cannot have more than 3 cards, got {len(three_landlord_cards)}"
                )

        action_seq = _parse_action_seq(data.get("action_seq", []))

        # Compute or parse played_cards
        if "played_cards" in data and data["played_cards"] is not None:
            raw_played = data["played_cards"]
            if not isinstance(raw_played, dict):
                raise ValueError("'played_cards' must be a dict mapping position -> cards")
            played_cards = {
                pos: parse_cards(raw_played.get(pos, [])) for pos in POSITIONS
            }
        else:
            played_cards = _default_played_cards()
            for pos, cards in action_seq:
                if cards:
                    played_cards[pos].extend(cards)
            for pos in POSITIONS:
                played_cards[pos].sort()

        # Validate deck consistency (no card exceeds 54-card deck counts)
        unseen = compute_unseen_cards(hand, played_cards)

        # Validate three_landlord_cards against full deck and landlord's known cards
        if three_landlord_cards:
            tlc_counts = collections.Counter(three_landlord_cards)
            for c, cnt in tlc_counts.items():
                if cnt > FULL_DECK_COUNTS[c]:
                    raise ValueError(f"three_landlord_cards exceeds deck count for card {c}")
            # If acting player is landlord and full landlord cards are visible, verify containment
            if position == "landlord" and (
                len(hand) + len(played_cards["landlord"]) == INITIAL_HAND_SIZES["landlord"]
            ):
                ll_total = collections.Counter(hand) + collections.Counter(played_cards["landlord"])
                for c, cnt in tlc_counts.items():
                    if ll_total[c] < cnt:
                        raise ValueError(
                            f"three_landlord_cards contains card {c} not present in "
                            f"landlord's hand + played_cards"
                        )

        # Compute or validate cards_left
        if "cards_left" in data and data["cards_left"] is not None:
            raw_left = data["cards_left"]
            if not isinstance(raw_left, dict):
                raise ValueError("'cards_left' must be a dict mapping position -> int")
            cards_left = {
                pos: int(
                    raw_left.get(
                        pos,
                        len(hand)
                        if pos == position
                        else max(0, INITIAL_HAND_SIZES[pos] - len(played_cards[pos])),
                    )
                )
                for pos in POSITIONS
            }
            if cards_left[position] != len(hand):
                raise ValueError(
                    f"cards_left[{position!r}]={cards_left[position]} does not match "
                    f"len(hand)={len(hand)}"
                )
        else:
            cards_left = {}
            for pos in POSITIONS:
                if pos == position:
                    cards_left[pos] = len(hand)
                else:
                    rem = INITIAL_HAND_SIZES[pos] - len(played_cards[pos])
                    if rem < 0:
                        raise ValueError(
                            f"played_cards[{pos!r}] has {len(played_cards[pos])} cards, "
                            f"exceeding initial hand size {INITIAL_HAND_SIZES[pos]}"
                        )
                    cards_left[pos] = rem

        for pos in POSITIONS:
            if cards_left[pos] < 0 or cards_left[pos] > INITIAL_HAND_SIZES[pos]:
                raise ValueError(
                    f"Invalid cards_left[{pos!r}]={cards_left[pos]} "
                    f"(expected 0..{INITIAL_HAND_SIZES[pos]})"
                )

        if position != "landlord" and three_landlord_cards:
            locked_bottom_cards(three_landlord_cards, played_cards["landlord"], unseen, cards_left["landlord"])

        other_cards_left = sum(cards_left[p] for p in POSITIONS if p != position)
        if other_cards_left > len(unseen):
            raise ValueError(
                f"Inconsistent deck: opponents have {other_cards_left} cards_left, "
                f"but only {len(unseen)} unseen cards remain"
            )

        # Infer or parse last_move & last_move_pos
        if "last_move" in data and data["last_move"] is not None:
            last_move = parse_cards(data["last_move"])
            if "last_move_pos" in data:
                last_move_pos = data["last_move_pos"]
            elif last_move:
                _, inferred_pos = _infer_last_move(action_seq, position)
                last_move_pos = inferred_pos or PREV_POS[position]
            else:
                last_move_pos = None
        else:
            last_move, last_move_pos = _infer_last_move(action_seq, position)
            if "last_move_pos" in data and data["last_move_pos"] is not None:
                last_move_pos = data["last_move_pos"]

        if last_move_pos is not None and last_move_pos not in POSITIONS:
            raise ValueError(f"Invalid last_move_pos: {last_move_pos!r}")
        if not last_move:
            last_move_pos = None

        # Derive bomb_count & move counts from action_seq if omitted
        if "bomb_count" in data and data["bomb_count"] is not None:
            bomb_count = int(data["bomb_count"])
        else:
            bomb_count = sum(1 for _, act in action_seq if is_bomb_or_rocket(act))

        if "landlord_moves_count" in data and data["landlord_moves_count"] is not None:
            landlord_moves_count = int(data["landlord_moves_count"])
        else:
            landlord_moves_count = sum(
                1 for pos, act in action_seq if pos == "landlord" and len(act) > 0
            )

        if "peasant_moves_count" in data and data["peasant_moves_count"] is not None:
            peasant_moves_count = int(data["peasant_moves_count"])
        else:
            peasant_moves_count = sum(
                1
                for pos, act in action_seq
                if pos in ("landlord_down", "landlord_up") and len(act) > 0
            )

        base_score = int(data.get("base_score", 1))
        if base_score < 1:
            raise ValueError(f"base_score must be >= 1, got {base_score}")

        raw_mult = data.get("multipliers") or {}
        if not isinstance(raw_mult, dict):
            raise ValueError("'multipliers' must be a dict")
        multipliers = {pos: int(raw_mult.get(pos, 1)) for pos in POSITIONS}
        for pos, mval in multipliers.items():
            if mval < 1:
                raise ValueError(f"multipliers[{pos!r}] must be >= 1, got {mval}")

        raw_max_mult = data.get("max_multiplier")
        max_multiplier = int(raw_max_mult) if raw_max_mult is not None else None
        if max_multiplier is not None and max_multiplier < 1:
            raise ValueError(f"max_multiplier must be >= 1, got {max_multiplier}")

        bid_history = list(data.get("bid_history") or [])

        return cls(
            position=position,
            hand=hand,
            three_landlord_cards=three_landlord_cards,
            played_cards=played_cards,
            action_seq=action_seq,
            cards_left=cards_left,
            last_move=last_move,
            last_move_pos=last_move_pos,
            bomb_count=bomb_count,
            base_score=base_score,
            multipliers=multipliers,
            bid_history=bid_history,
            max_multiplier=max_multiplier,
            landlord_moves_count=landlord_moves_count,
            peasant_moves_count=peasant_moves_count,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize GameState into a clean JSON-compatible dictionary."""
        return {
            "position": self.position,
            "hand": format_cards(self.hand),
            "hand_compact": format_compact(self.hand),
            "three_landlord_cards": format_cards(self.three_landlord_cards),
            "played_cards": {p: format_cards(self.played_cards[p]) for p in POSITIONS},
            "action_seq": [[p, format_cards(a)] for p, a in self.action_seq],
            "cards_left": dict(self.cards_left),
            "last_move": format_cards(self.last_move),
            "last_move_pos": self.last_move_pos,
            "bomb_count": self.bomb_count,
            "base_score": self.base_score,
            "multipliers": dict(self.multipliers),
            "bid_history": list(self.bid_history),
            "max_multiplier": self.max_multiplier,
            "landlord_moves_count": self.landlord_moves_count,
            "peasant_moves_count": self.peasant_moves_count,
        }


def classic_terminal_score(
    winner: str,
    bomb_count: int,
    landlord_moves: int,
    peasant_moves: int,
    base_score: int = 1,
    multipliers: dict[str, int] | None = None,
    max_multiplier: int | None = None,
) -> dict[str, float]:
    """Compute zero-sum Classic Dou Dizhu (欢乐斗地主) terminal scores.

    Includes:
        - Base score (from bidding / call-rob multiplier)
        - Bomb & Rocket doubling: 2 ** bomb_count
        - Spring (landlord wins & peasant_moves == 0): 2x
        - Anti-Spring (peasants win & landlord_moves <= 1): 2x
        - Individual player doubling (`multipliers`: 1/2/4 for landlord/farmers)
        - Optional `max_multiplier` cap per landlord-vs-farmer settlement
    """
    if winner == "landlord":
        landlord_won = True
    elif winner in ("peasants", "farmer", "landlord_down", "landlord_up"):
        landlord_won = False
    else:
        raise ValueError(f"Invalid winner: {winner!r}")

    mults = _default_multipliers()
    if multipliers:
        for pos in POSITIONS:
            if pos in multipliers:
                mults[pos] = int(multipliers[pos])

    spring_mult = 1
    if landlord_won and peasant_moves == 0:
        spring_mult = 2
    elif (not landlord_won) and landlord_moves <= 1:
        spring_mult = 2

    common_mult = (2 ** int(bomb_count)) * spring_mult
    m_landlord = mults["landlord"]

    down_mult = common_mult * m_landlord * mults["landlord_down"]
    up_mult = common_mult * m_landlord * mults["landlord_up"]

    if max_multiplier is not None and max_multiplier > 0:
        down_mult = min(down_mult, max_multiplier)
        up_mult = min(up_mult, max_multiplier)

    down_stake = float(base_score * down_mult)
    up_stake = float(base_score * up_mult)

    if landlord_won:
        return {
            "landlord": down_stake + up_stake,
            "landlord_down": -down_stake,
            "landlord_up": -up_stake,
        }
    return {
        "landlord": -(down_stake + up_stake),
        "landlord_down": down_stake,
        "landlord_up": up_stake,
    }
