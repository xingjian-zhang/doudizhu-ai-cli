"""Batched card-play rollouts.

`simulate_batch` plays many games in lockstep: every game starts with the same seat to
move, so at each ply all live games need the same model and share one forward pass.
It follows the same rules and policy as the one-game reference implementation,
`search._simulate_rollout_outcome`, and the tests hold the two together.

Cards are count vectors over the 15 ranks (3..A, 2, small joker, big joker).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from doudizhu_ai.cards import FULL_DECK, VALID_CARD_CODES, legal_actions
from doudizhu_ai.models import _RESNET_FARMER_X, _RESNET_LANDLORD_X, ModelRegistry
from doudizhu_ai.rollout_student import (
    encode_student_actions_indexed,
    encode_student_state_counts,
)

SEATS: tuple[str, str, str] = ("landlord", "landlord_down", "landlord_up")  # play order
_LANDLORD, _DOWN, _UP = 0, 1, 2

_CODES = np.array(VALID_CARD_CODES)
_CODE_TO_RANK = np.full(31, -1)
_CODE_TO_RANK[_CODES] = np.arange(15)
_SMALL_JOKER, _BIG_JOKER = 13, 14

# Row c has c leading ones: the per-rank part of the 54-dim card encoding.
_THERMOMETER = np.array([[c > j for j in range(4)] for c in range(5)], dtype=np.float32)


def to_counts(cards: Sequence[int]) -> np.ndarray:
    if not len(cards):
        return np.zeros(15, dtype=np.int16)
    return np.bincount(_CODE_TO_RANK[np.asarray(cards)], minlength=15).astype(np.int16)


_DECK_COUNTS = to_counts(FULL_DECK)


def _encode_cards(counts: np.ndarray) -> np.ndarray:
    """Count vectors (..., 15) -> 54-dim encodings, equal to `models._cards2array`."""
    shape = counts.shape[:-1]
    out = np.empty(shape + (54,), dtype=np.float32)
    out[..., :52] = _THERMOMETER[counts[..., :13]].reshape(shape + (52,))
    out[..., 52:] = counts[..., 13:]
    return out


def _one_hot(n: np.ndarray, size: int) -> np.ndarray:
    """Row i has a one at n[i] - 1; all zeros when n[i] is outside 1..size."""
    out = np.zeros((len(n), size), dtype=np.float32)
    rows = np.nonzero((n >= 1) & (n <= size))[0]
    out[rows, n[rows] - 1] = 1.0
    return out


def _is_bomb(moves: np.ndarray) -> np.ndarray:
    size = moves.sum(axis=1)
    four = (size == 4) & (moves.max(axis=1) == 4)
    rocket = (size == 2) & (moves[:, _SMALL_JOKER] > 0) & (moves[:, _BIG_JOKER] > 0)
    return four | rocket


def _legal_moves(hands: np.ndarray, lasts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Legal moves of every game as (moves, offsets); game g owns moves[offsets[g]:offsets[g+1]]."""
    from doudizhu_ai.endgame import generate_legal_moves_batch

    batch = generate_legal_moves_batch(hands, lasts)
    if batch is not None:
        return batch
    rows: list[np.ndarray] = []
    offsets = [0]
    for hand, last in zip(hands, lasts):
        moves = legal_actions(np.repeat(_CODES, hand).tolist(), np.repeat(_CODES, last).tolist())
        rows.extend(to_counts(m) for m in moves)
        offsets.append(len(rows))
    return np.array(rows, dtype=np.int16).reshape(-1, 15), np.array(offsets)


class _Games:
    """State of the live games. Every array has one row per game."""

    def __init__(
        self,
        worlds: Sequence[dict[str, list[int]]],
        three_landlord_cards: Sequence[Sequence[int]],
        played_cards: dict[str, list[int]],
        action_seq: Sequence[tuple[str, list[int]]],
        last_move: Sequence[int],
        last_move_pos: str | None,
        bomb_count: int,
        landlord_moves_count: int,
        peasant_moves_count: int,
        max_plies: int,
    ) -> None:
        n = len(worlds)

        def tile(row: np.ndarray) -> np.ndarray:
            return np.repeat(row[np.newaxis], n, axis=0)

        self.ids = np.arange(n)
        self.hands = np.stack([[to_counts(w[p]) for p in SEATS] for w in worlds])
        self.bottom = np.stack([to_counts(c) for c in three_landlord_cards])
        self.played = tile(np.stack([to_counts(played_cards.get(p, [])) for p in SEATS]))
        # Moves so far, oldest first; `seq_len` is shared because games run in lockstep.
        self.seq_len = len(action_seq)
        self.seq = np.zeros((n, self.seq_len + max_plies, 15), dtype=np.int16)
        last_by_seat = np.zeros((3, 15), dtype=np.int16)
        for i, (p, cards) in enumerate(action_seq):
            self.seq[:, i] = last_by_seat[SEATS.index(p)] = to_counts(cards)
        # As in GameState.last_move_by_player, a bare last_move counts only until a move is made.
        self._bare_last_move = not action_seq
        if self._bare_last_move and len(last_move) and last_move_pos in SEATS:
            last_by_seat[SEATS.index(last_move_pos)] = to_counts(last_move)
        self.last_by_seat = tile(last_by_seat)
        self.last = tile(to_counts(last_move))
        self.last_seat = np.full(n, SEATS.index(last_move_pos) if last_move_pos else -1)
        self.bombs = np.full(n, bomb_count)
        self.landlord_moves = np.full(n, landlord_moves_count)
        self.peasant_moves = np.full(n, peasant_moves_count)

    _ROWS = (
        "ids", "hands", "bottom", "played", "seq", "last_by_seat", "last", "last_seat",
        "bombs", "landlord_moves", "peasant_moves",
    )

    def keep(self, mask: np.ndarray) -> None:
        for name in self._ROWS:
            setattr(self, name, getattr(self, name)[mask])

    def play(self, seat: int, moves: np.ndarray) -> None:
        played = moves.any(axis=1)
        self.hands[:, seat] -= moves
        self.played[:, seat] += moves
        self.seq[:, self.seq_len] = moves
        self.seq_len += 1
        if self._bare_last_move:
            self.last_by_seat[:] = 0
            self._bare_last_move = False
        self.last_by_seat[:, seat] = moves
        self.last = np.where(played[:, np.newaxis], moves, self.last)
        self.last_seat = np.where(played, seat, self.last_seat)
        self.bombs = self.bombs + _is_bomb(moves)
        if seat == _LANDLORD:
            self.landlord_moves = self.landlord_moves + played
        else:
            self.peasant_moves = self.peasant_moves + played

    def start_turn(self, seat: int) -> None:
        """Everyone else passed: `seat` leads freely."""
        free = self.last_seat == seat
        self.last[free] = 0
        self.last_seat[free] = -1

    def outcome(self, i: int, winner: int) -> tuple[str, int, int, int]:
        return (
            SEATS[winner], int(self.bombs[i]), int(self.landlord_moves[i]), int(self.peasant_moves[i])
        )


def _encode_resnet(g: _Games, seat: int, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`encode_obs_resnet` for games `q`, without the action channel: (Q, 39, 54), (15,)."""
    hand, played = g.hands[q, seat], g.played[q]
    left = g.hands[q].sum(axis=2)
    z = np.full((len(q), 39, 54), -1.0, dtype=np.float32)
    z[:, 0] = np.hstack((
        _one_hot(left[:, _LANDLORD], 20), _one_hot(left[:, _UP], 17), _one_hot(left[:, _DOWN], 17)
    ))
    z[:, 1] = _encode_cards(hand)
    z[:, 2] = _encode_cards(_DECK_COUNTS - hand - played.sum(axis=1))
    z[:, 3] = _encode_cards(np.maximum(0, g.bottom[q] - played[:, _LANDLORD]))
    z[:, 4] = _encode_cards(played[:, _LANDLORD])
    z[:, 5] = _encode_cards(played[:, _UP])
    z[:, 6] = _encode_cards(played[:, _DOWN])
    n = min(32, g.seq_len)
    if n:  # newest first, padded on the left
        z[:, 39 - n:] = _encode_cards(g.seq[q, g.seq_len - n:g.seq_len][:, ::-1])
    return z, _RESNET_LANDLORD_X if seat == _LANDLORD else _RESNET_FARMER_X


def _encode_adp(g: _Games, seat: int, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`encode_obs_adp` for games `q`, without the action columns: (Q, 5, 162), (Q, F - 54)."""
    hand, played = g.hands[q, seat], g.played[q]
    left = g.hands[q].sum(axis=2)
    other = _DECK_COUNTS - hand - played.sum(axis=1)
    bombs = _one_hot(np.minimum(g.bombs[q], 14) + 1, 15)
    if seat == _LANDLORD:
        x = np.hstack((
            _encode_cards(hand), _encode_cards(other), _encode_cards(g.last[q]),
            _encode_cards(played[:, _UP]), _encode_cards(played[:, _DOWN]),
            _one_hot(left[:, _UP], 17), _one_hot(left[:, _DOWN], 17), bombs,
        ))
    else:
        mate = _UP if seat == _DOWN else _DOWN
        x = np.hstack((
            _encode_cards(hand), _encode_cards(other),
            _encode_cards(played[:, _LANDLORD]), _encode_cards(played[:, mate]),
            _encode_cards(g.last[q]),
            _encode_cards(g.last_by_seat[q, _LANDLORD]), _encode_cards(g.last_by_seat[q, mate]),
            _one_hot(left[:, _LANDLORD], 20), _one_hot(left[:, mate], 17), bombs,
        ))
    z = np.zeros((len(q), 15, 54), dtype=np.float32)
    n = min(15, g.seq_len)
    if n:
        z[:, 15 - n:] = _encode_cards(g.seq[q, g.seq_len - n:g.seq_len])
    return z.reshape(-1, 5, 162), x


def _encode_student(
    g: _Games, seat: int, q: np.ndarray, use_bottom: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Encode games `q` for `FastRolloutStudent`: `(rank_nlc, global_feat)`."""
    hand = g.hands[q, seat]
    played = g.played[q]
    last = g.last[q]
    last_by = g.last_by_seat[q]
    left = g.hands[q].sum(axis=2)
    bombs = g.bombs[q]
    seq15 = np.zeros((len(q), 15, 15), dtype=np.int16)
    n = min(15, g.seq_len)
    if n:
        seq15[:, 15 - n :] = g.seq[q, g.seq_len - n : g.seq_len]
    bottom = (
        np.maximum(0, g.bottom[q] - played[:, _LANDLORD]) if use_bottom else None
    )
    return encode_student_state_counts(
        hand, played, last, last_by, seq15, left, bombs, bottom=bottom
    )


def _score(
    g: _Games, seat: int, q: np.ndarray, moves: np.ndarray, owner: np.ndarray,
    registry: ModelRegistry, policy: str | bool,
) -> np.ndarray:
    """Model value of each move; `owner[i]` indexes the game in `q` that move i belongs to.

    `policy` may be `"resnet"`, `"adp"`, `"student"` (or bool `use_resnet` for backward compat).
    """
    if isinstance(policy, bool):
        mode = "resnet" if policy else "adp"
    else:
        mode = policy

    if mode == "student":
        fast_m = registry.fast_student(SEATS[seat])
        use_bot = bool(getattr(fast_m, "use_bottom", False))
        r_nlc, g_feat = _encode_student(g, seat, q, use_bottom=use_bot)
        hands_q = g.hands[q, seat]
        a_feat = encode_student_actions_indexed(hands_q, moves, owner)
        out = fast_m(
            torch.from_numpy(r_nlc),
            torch.from_numpy(g_feat),
            torch.from_numpy(a_feat),
            torch.from_numpy(owner),
        )
        return out.view(-1).numpy()

    actions = _encode_cards(moves)
    if mode == "resnet":
        state_z, x = _encode_resnet(g, seat, q)
        fast_r = registry.fast_resnet(SEATS[seat])
        if hasattr(fast_r, "call_shared"):
            out = fast_r.call_shared(
                torch.from_numpy(state_z),
                torch.from_numpy(actions),
                torch.from_numpy(owner),
                torch.from_numpy(x),
            )
        else:
            z = np.empty((len(moves), 40, 54), dtype=np.float32)
            z[:, 0] = actions
            z[:, 1:] = state_z[owner]
            x_batch = np.repeat(x[np.newaxis], len(moves), axis=0)
            out = fast_r(torch.from_numpy(z), torch.from_numpy(x_batch))
    else:
        z, x = _encode_adp(g, seat, q)
        out = registry.fast_adp(SEATS[seat])(
            torch.from_numpy(z), torch.from_numpy(x),
            torch.from_numpy(actions), torch.from_numpy(owner),
        )
    return out.view(-1).numpy()


def _choose_student_top4_resnet(
    g: _Games, seat: int, q: np.ndarray, cand: np.ndarray, sizes: np.ndarray,
    registry: ModelRegistry, margin_8x: float = 0.30, top_k: int = 4,
) -> np.ndarray:
    """Use RolloutStudent to filter to Top-K (skipping ResNet when Student margin >= margin_8x)."""
    owner = np.repeat(np.arange(len(q)), sizes)
    s_vals = _score(g, seat, q, cand, owner, registry, "student")
    chosen_q = np.zeros((len(q), 15), dtype=np.int16)

    need_q_idx: list[int] = []
    need_moves: list[np.ndarray] = []
    need_sizes: list[int] = []

    start = 0
    for idx_in_q, size in enumerate(sizes):
        v = s_vals[start : start + size]
        m = cand[start : start + size]
        order = np.argsort(-v, kind="stable")
        if size == 1 or (float(v[order[0]] - v[order[1]]) >= margin_8x):
            chosen_q[idx_in_q] = m[order[0]]
        else:
            k = min(top_k, int(size))
            need_q_idx.append(idx_in_q)
            need_moves.append(m[order[:k]])
            need_sizes.append(k)
        start += int(size)

    if need_q_idx:
        sub_q = q[np.array(need_q_idx, dtype=np.int64)]
        sub_moves = np.concatenate(need_moves, axis=0)
        sub_sizes = np.array(need_sizes, dtype=np.int64)
        sub_owner = np.repeat(np.arange(len(sub_q)), sub_sizes)
        r_vals = _score(g, seat, sub_q, sub_moves, sub_owner, registry, "resnet")
        r_start = 0
        for idx_in_q, k in zip(need_q_idx, need_sizes):
            best = int(r_vals[r_start : r_start + k].argmax())
            chosen_q[idx_in_q] = sub_moves[r_start + best]
            r_start += k

    return chosen_q


def _choose_resnet_sgt8_topk(
    g: _Games,
    seat: int,
    q: np.ndarray,
    cand: np.ndarray,
    sizes: np.ndarray,
    registry: ModelRegistry,
    top_k: int = 8,
) -> np.ndarray:
    """Exact FastResnet when size <= top_k; Student Top-K -> Exact FastResnet when size > top_k."""
    chosen_q = np.zeros((len(q), 15), dtype=np.int16)
    if registry.has_student() and (sizes > top_k).any():
        big_mask = sizes > top_k
        big_idx = np.nonzero(big_mask)[0]
        q_big = q[big_idx]
        big_sizes = sizes[big_idx]
        q_starts = np.zeros(len(q) + 1, dtype=np.int64)
        np.cumsum(sizes, out=q_starts[1:])
        big_moves = np.concatenate(
            [cand[q_starts[i] : q_starts[i + 1]] for i in big_idx], axis=0
        )
        s_vals = _score(
            g, seat, q_big, big_moves, np.repeat(np.arange(len(q_big)), big_sizes), registry, "student"
        )
        filt_moves_list: list[np.ndarray] = []
        filt_sizes = np.empty(len(q), dtype=np.int64)
        b_cursor = 0
        for i in range(len(q)):
            sz = int(sizes[i])
            if big_mask[i]:
                order = np.argsort(-s_vals[b_cursor : b_cursor + sz], kind="stable")[:top_k]
                filt_moves_list.append(cand[q_starts[i] + order])
                filt_sizes[i] = top_k
                b_cursor += sz
            else:
                filt_moves_list.append(cand[q_starts[i] : q_starts[i + 1]])
                filt_sizes[i] = sz
        r_moves = np.concatenate(filt_moves_list, axis=0)
        r_sizes = filt_sizes
    else:
        r_moves = cand
        r_sizes = sizes

    r_vals = _score(
        g, seat, q, r_moves, np.repeat(np.arange(len(q)), r_sizes), registry, "resnet"
    )
    st = 0
    for idx_in_q, sz in enumerate(r_sizes):
        sz_i = int(sz)
        chosen_q[idx_in_q] = r_moves[st + int(r_vals[st : st + sz_i].argmax())]
        st += sz_i
    return chosen_q


def _choose(
    g: _Games, seat: int, registry: ModelRegistry, policy: str | bool
) -> np.ndarray:
    """One move per live game: forced move, else go out (bomb first), else best model score."""
    n = len(g.ids)
    hands = g.hands[:, seat]
    moves, offsets = _legal_moves(hands, g.last)
    counts = np.diff(offsets)
    owner = np.repeat(np.arange(n), counts)
    chosen = np.zeros((n, 15), dtype=np.int16)
    done = counts == 0
    single = counts == 1
    chosen[single] = moves[offsets[:-1][single]]
    done |= single

    goes_out = np.nonzero(moves.sum(axis=1) == hands.sum(axis=1)[owner])[0]
    if len(goes_out):
        bombs = _is_bomb(moves[goes_out])
        for i, bomb in zip(goes_out, bombs):
            if not done[owner[i]] or bomb:
                chosen[owner[i]] = moves[i]
                done[owner[i]] = True

    q = np.nonzero(~done)[0]
    if len(q):
        cand = moves[~done[owner]]
        sizes = counts[q]
        if policy == "student_top4_resnet":
            chosen[q] = _choose_student_top4_resnet(g, seat, q, cand, sizes, registry, margin_8x=0.30, top_k=4)
        elif policy == "student_top3_resnet":
            chosen[q] = _choose_student_top4_resnet(g, seat, q, cand, sizes, registry, margin_8x=0.18, top_k=3)
        elif policy == "resnet_sgt8_top8":
            chosen[q] = _choose_resnet_sgt8_topk(g, seat, q, cand, sizes, registry, top_k=8)
        else:
            values = _score(g, seat, q, cand, np.repeat(np.arange(len(q)), sizes), registry, policy)
            start = 0
            for game, size in zip(q, sizes):
                chosen[game] = cand[start + values[start:start + size].argmax()]
                start += size
    return chosen


def _resolve_step_policy(rollout_policy: str, ply: int) -> str:
    if rollout_policy == "resnet":
        return "resnet"
    if rollout_policy == "student":
        return "student"
    if rollout_policy == "student_top4_hybrid":
        return "student_top4_resnet" if ply <= 2 else "student"
    if rollout_policy == "student_top4_all":
        return "student_top4_resnet"
    if rollout_policy == "student_top3_hybrid":
        return "student_top3_resnet" if ply <= 2 else "student"
    if rollout_policy == "student_top3_ply4":
        return "student_top3_resnet" if ply <= 4 else "student"
    if rollout_policy == "student_top3_ply6":
        return "student_top3_resnet" if ply <= 6 else "student"
    if rollout_policy == "student_top3_all":
        return "student_top3_resnet"
    if rollout_policy == "hybrid_student_top8":
        return "resnet_sgt8_top8" if ply <= 2 else "student"
    if rollout_policy == "hybrid_student":
        return "resnet" if ply <= 2 else "student"
    if rollout_policy == "hybrid_student_1":
        return "resnet" if ply <= 1 else "student"
    if rollout_policy == "hybrid":
        return "resnet" if ply <= 2 else "adp"
    return "adp"


@torch.inference_mode()
def simulate_batch(
    worlds: Sequence[dict[str, list[int]]],
    start_pos: str,
    three_landlord_cards: Sequence[Sequence[int]],
    played_cards: dict[str, list[int]],
    action_seq: Sequence[tuple[str, list[int]]],
    last_move: Sequence[int],
    last_move_pos: str | None,
    bomb_count: int,
    landlord_moves_count: int,
    peasant_moves_count: int,
    first_actions: Sequence[Sequence[int]] | None,
    registry: ModelRegistry,
    rollout_policy: str = "adp",
    max_plies: int = 200,
    endgame_leaf_max_cards: int = 0,
    endgame_leaf_min_hand: int = 0,
    max_multiplier: int = 0,
) -> list[tuple[str, int, int, int]]:
    """Play every game to the end; returns `(winner, bombs, landlord_moves, peasant_moves)` each.

    `worlds`, `three_landlord_cards` and `first_actions` have one entry per game; the public
    history is shared. `rollout_policy` is "adp", "resnet", or "hybrid" (ResNet for plies 0-2).
    When `endgame_leaf_max_cards > 0`, games reaching `total_cards <= endgame_leaf_max_cards`
    and `min_hand <= endgame_leaf_min_hand` on `ply >= 3` are finished exactly by the C++ solver.
    """
    if not worlds:
        return []
    g = _Games(
        worlds, three_landlord_cards, played_cards, action_seq, last_move, last_move_pos,
        bomb_count, landlord_moves_count, peasant_moves_count, max_plies,
    )
    results: list[tuple[str, int, int, int] | None] = [None] * len(worlds)
    seat = SEATS.index(start_pos)
    solve_leaf = None
    solve_leaf_batch = None
    if endgame_leaf_max_cards > 0:
        try:
            from doudizhu_ai.endgame import (
                _load_library,
                solve_endgame_value_batch,
                solve_perfect_endgame,
            )

            _load_library()
            solve_leaf = solve_perfect_endgame
            solve_leaf_batch = solve_endgame_value_batch
        except Exception:
            solve_leaf = None
            solve_leaf_batch = None

    for ply in range(max_plies):
        if solve_leaf is not None and ply >= 3:
            tot = g.hands.sum(axis=(1, 2))
            mn = g.hands.sum(axis=2).min(axis=1)
            elig = np.nonzero((tot <= endgame_leaf_max_cards) & (mn <= endgame_leaf_min_hand))[0]
            if len(elig):
                done_mask = np.zeros(len(g.ids), dtype=bool)
                batch_res = (
                    solve_leaf_batch(
                        g.hands[elig],
                        g.last[elig],
                        g.last_seat[elig],
                        g.bombs[elig],
                        g.landlord_moves[elig],
                        g.peasant_moves[elig],
                        current_pos=seat,
                        max_multiplier=max_multiplier,
                        max_nodes=30_000,
                        time_limit_ms=5,
                    )
                    if solve_leaf_batch is not None
                    else None
                )
                if batch_res is not None:
                    scores_b, solved_b = batch_res
                    for k_i, idx in enumerate(elig):
                        if solved_b[k_i]:
                            sc_v = int(scores_b[k_i])
                            winner = "landlord" if sc_v > 0 else "peasants"
                            mult = max(1, abs(sc_v))
                            eff_bombs = mult.bit_length() - 1
                            results[g.ids[idx]] = (winner, eff_bombs, 2, 2)
                            done_mask[idx] = True
                else:
                    for idx in elig:
                        hdict = {SEATS[p]: np.repeat(_CODES, g.hands[idx, p]).tolist() for p in range(3)}
                        lm = np.repeat(_CODES, g.last[idx]).tolist()
                        lmp = SEATS[g.last_seat[idx]] if g.last_seat[idx] >= 0 else None
                        r = solve_leaf(
                            hands=hdict,
                            current_pos=SEATS[seat],
                            last_move=lm,
                            last_move_pos=lmp,
                            bomb_count=int(g.bombs[idx]),
                            landlord_moves=int(g.landlord_moves[idx]),
                            peasant_moves=int(g.peasant_moves[idx]),
                            base_score=1,
                            max_multiplier=max_multiplier,
                            max_nodes=30_000,
                            time_limit_ms=5,
                        )
                        if r.solved:
                            winner = "landlord" if r.landlord_score > 0 else "peasants"
                            mult = max(1, int(round(abs(r.landlord_score))))
                            eff_bombs = mult.bit_length() - 1
                            results[g.ids[idx]] = (winner, eff_bombs, 2, 2)
                            done_mask[idx] = True
                if done_mask.any():
                    g.keep(~done_mask)
                    if not len(g.ids):
                        break

        if ply == 0 and first_actions is not None:
            moves = np.stack([to_counts(a) for a in first_actions])
        else:
            step_policy = _resolve_step_policy(rollout_policy, ply)
            moves = _choose(g, seat, registry, step_policy)
        g.play(seat, moves)

        won = ~g.hands[:, seat].any(axis=1)
        if won.any():
            for i in np.nonzero(won)[0]:
                results[g.ids[i]] = g.outcome(i, seat)
            g.keep(~won)
            if not len(g.ids):
                break
        seat = (seat + 1) % 3
        g.start_turn(seat)

    # Not reachable in a valid game: call it for whoever has the fewest cards left.
    for i, game in enumerate(g.ids):
        results[game] = g.outcome(i, int(g.hands[i].sum(axis=1).argmin()))
    return results  # type: ignore[return-value]
