"""Fast state/action-split Rollout Student network distilled from DouZero_ResNet.

Architecture:
  - Per-state encoder (runs once per game, B rows):
      * 1D ResNet over the 15 card ranks (3..A, 2, SJ, BJ) with 66 per-rank channels
        (hand, unseen, played x3, last_move, last_by_seat x3, last-15 action sequence).
      * Global scalar branch (90 dims: cards_left one-hots + ratios, bombs one-hot,
        free-lead flag, pass/empty flags, total played progress).
      * Residual MLP producing per-state additive embedding (`s_add`) and multiplicative
        FiLM gate (`s_gate`).
  - Per-action encoder & fusion head (runs once per legal move, M rows):
      * 117-dim action + post-action remaining hand representation
        (`[action_54, after_hand_54, summary_9]`), directly exposing hand shape after
        playing the candidate move without wasting head capacity on implicit subtraction.
      * Compact 256-dim residual MLP head (~8x fewer per-action MACs than DouZero-ADP).

`FastRolloutStudent` folds all BatchNorm layers into Conv1d/Linear weights and runs
Conv1d as fused BLAS matmuls (`_conv`), achieving faster CPU inference than `FastAdp`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from doudizhu_ai.cards import FULL_DECK, VALID_CARD_CODES
from doudizhu_ai.models import _conv, _fuse
from doudizhu_ai.state import GameState, POSITIONS

STUDENT_RANK_CHANNELS = 66
STUDENT_GLOBAL_DIM = 90
STUDENT_RANK_CHANNELS_BOTTOM = 70
STUDENT_GLOBAL_DIM_BOTTOM = 91
STUDENT_ACTION_DIM = 117

_CODES = np.array(VALID_CARD_CODES)
_CODE_TO_RANK = np.full(31, -1)
_CODE_TO_RANK[_CODES] = np.arange(15)
_SMALL_JOKER, _BIG_JOKER = 13, 14

_THERMOMETER = np.array([[c > j for j in range(4)] for c in range(5)], dtype=np.float32)


def _to_counts(cards: Sequence[int]) -> np.ndarray:
    if not len(cards):
        return np.zeros(15, dtype=np.int16)
    return np.bincount(_CODE_TO_RANK[np.asarray(cards)], minlength=15).astype(np.int16)


_DECK_COUNTS = _to_counts(FULL_DECK)


def _encode_cards54(counts: np.ndarray) -> np.ndarray:
    shape = counts.shape[:-1]
    out = np.empty(shape + (54,), dtype=np.float32)
    out[..., :52] = _THERMOMETER[counts[..., :13]].reshape(shape + (52,))
    out[..., 52:] = counts[..., 13:]
    return out


def _one_hot(n: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((len(n), size), dtype=np.float32)
    rows = np.nonzero((n >= 1) & (n <= size))[0]
    out[rows, n[rows] - 1] = 1.0
    return out


def _is_bomb_counts(moves: np.ndarray) -> np.ndarray:
    size = moves.sum(axis=1)
    four = (size == 4) & (moves.max(axis=1) == 4)
    rocket = (size == 2) & (moves[:, _SMALL_JOKER] > 0) & (moves[:, _BIG_JOKER] > 0)
    return four | rocket


def encode_student_state_counts(
    hand: np.ndarray,
    played: np.ndarray,
    last: np.ndarray,
    last_by: np.ndarray,
    seq15: np.ndarray,
    cards_left: np.ndarray,
    bombs: np.ndarray,
    bottom: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode batched game states into `(rank_nlc, global_feat)`.

    Inputs (B = batch size):
      hand: (B, 15) int
      played: (B, 3, 15) int in (landlord, landlord_down, landlord_up) order
      last: (B, 15) int
      last_by: (B, 3, 15) int in (landlord, landlord_down, landlord_up) order
      seq15: (B, 15, 15) int chronological oldest..newest, left-padded with zeros
      cards_left: (B, 3) int
      bombs: (B,) int
      bottom: optional (B, 15) int remaining unplayed three_landlord_cards (enables v2.1 70-ch mode)

    Returns:
      rank_nlc: (B, 15, 66 or 70) float32
      global_feat: (B, 90 or 91) float32
    """
    try:
        from doudizhu_ai.endgame import encode_student_state_cpp

        cpp_res = encode_student_state_cpp(
            hand, played, last, last_by, seq15, cards_left, bombs, bottom=bottom
        )
        if cpp_res is not None:
            return cpp_res
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        pass

    b = hand.shape[0]
    other = np.clip(_DECK_COUNTS - hand - played.sum(axis=1), 0, 4)

    # Stack 9 core 15-rank count vectors -> (B, 9, 15) -> thermometer (B, 9, 15, 4) -> (B, 15, 36)
    core = np.empty((b, 9, 15), dtype=np.int16)
    core[:, 0] = hand
    core[:, 1] = other
    core[:, 2:5] = played
    core[:, 5] = last
    core[:, 6:9] = last_by
    core_th = _THERMOMETER[core]  # (B, 9, 15, 4)
    core_nlc = core_th.transpose(0, 2, 1, 3).reshape(b, 15, 36)

    # seq15: (B, 15_steps, 15_ranks) -> transpose to (B, 15_ranks, 15_steps)
    seq_t = seq15.transpose(0, 2, 1)  # (B, 15, 15)
    seq_scaled = seq_t.astype(np.float32) * 0.25
    seq_pos = (seq_t > 0).astype(np.float32)

    use_bot = bottom is not None
    c_tot = STUDENT_RANK_CHANNELS_BOTTOM if use_bot else STUDENT_RANK_CHANNELS
    g_tot = STUDENT_GLOBAL_DIM_BOTTOM if use_bot else STUDENT_GLOBAL_DIM

    rank_nlc = np.empty((b, 15, c_tot), dtype=np.float32)
    rank_nlc[:, :, :36] = core_nlc
    rank_nlc[:, :, 36:51] = seq_scaled
    rank_nlc[:, :, 51:66] = seq_pos
    if use_bot:
        bot_c = np.clip(bottom, 0, 4)
        rank_nlc[:, :, 66:70] = _THERMOMETER[bot_c]

    # Global features (90 or 91 dims)
    global_feat = np.empty((b, g_tot), dtype=np.float32)
    global_feat[:, 0:20] = _one_hot(cards_left[:, 0], 20)
    global_feat[:, 20:37] = _one_hot(cards_left[:, 1], 17)
    global_feat[:, 37:54] = _one_hot(cards_left[:, 2], 17)
    global_feat[:, 54:57] = cards_left.astype(np.float32) * 0.05
    global_feat[:, 57:72] = _one_hot(np.minimum(bombs, 14) + 1, 15)
    global_feat[:, 72] = (last.sum(axis=1) == 0).astype(np.float32)
    global_feat[:, 73:88] = (seq15.sum(axis=2) == 0).astype(np.float32)
    global_feat[:, 88] = hand.sum(axis=1).astype(np.float32) * 0.05
    global_feat[:, 89] = played.sum(axis=(1, 2)).astype(np.float32) / 54.0
    if use_bot:
        global_feat[:, 90] = np.clip(bottom, 0, 4).sum(axis=1).astype(np.float32) / 3.0

    return rank_nlc, global_feat


def encode_student_actions_counts(
    hands_by_owner: np.ndarray,
    moves: np.ndarray,
) -> np.ndarray:
    """Encode `(M, 15)` legal moves + post-action remaining hands into `(M, 117)` float32."""
    m = moves.shape[0]
    after = hands_by_owner - moves

    out = np.empty((m, STUDENT_ACTION_DIM), dtype=np.float32)
    out[:, :54] = _encode_cards54(moves)
    out[:, 54:108] = _encode_cards54(after)

    act_sum = moves.sum(axis=1)
    after_sum = after.sum(axis=1)
    out[:, 108] = act_sum.astype(np.float32) * 0.05
    out[:, 109] = (act_sum == 0).astype(np.float32)
    out[:, 110] = _is_bomb_counts(moves).astype(np.float32)
    out[:, 111] = after_sum.astype(np.float32) * 0.05
    out[:, 112] = (after == 1).sum(axis=1).astype(np.float32) / 15.0
    out[:, 113] = (after == 2).sum(axis=1).astype(np.float32) / 10.0
    out[:, 114] = (after == 3).sum(axis=1).astype(np.float32) / 6.0
    out[:, 115] = (after == 4).sum(axis=1).astype(np.float32) / 4.0
    out[:, 116] = ((after[:, _SMALL_JOKER] > 0) & (after[:, _BIG_JOKER] > 0)).astype(np.float32)
    return out


def encode_student_actions_indexed(
    hands_q: np.ndarray,
    moves: np.ndarray,
    owner: np.ndarray,
) -> np.ndarray:
    """Encode `(M, 15)` moves against `hands_q[owner]` using C++ zero-copy path when available."""
    try:
        from doudizhu_ai.endgame import encode_student_actions_cpp

        cpp_res = encode_student_actions_cpp(hands_q, moves, owner)
        if cpp_res is not None:
            return cpp_res
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        pass
    return encode_student_actions_counts(hands_q[owner], moves)


def encode_obs_student(
    state: GameState, actions: Sequence[Sequence[int]], use_bottom: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a single `GameState` + candidate `actions` matching `rollout._Games` bit-for-bit."""
    hand = _to_counts(state.hand)[np.newaxis]
    played = np.stack([_to_counts(state.played_cards.get(p, [])) for p in POSITIONS])[np.newaxis]
    last = _to_counts(state.last_move)[np.newaxis]
    lbp = state.last_move_by_player
    last_by = np.stack([_to_counts(lbp[p]) for p in POSITIONS])[np.newaxis]

    seq15 = np.zeros((1, 15, 15), dtype=np.int16)
    recent = [act for _, act in state.action_seq[-15:]]
    if recent:
        pad = 15 - len(recent)
        for i, act in enumerate(recent):
            if act:
                seq15[0, pad + i] = _to_counts(act)

    cards_left = np.array([[state.cards_left[p] for p in POSITIONS]], dtype=np.int16)
    bombs = np.array([state.bomb_count], dtype=np.int16)
    bottom = (
        _to_counts(state.remaining_three_landlord_cards())[np.newaxis]
        if use_bottom
        else None
    )

    rank_nlc, global_feat = encode_student_state_counts(
        hand, played, last, last_by, seq15, cards_left, bombs, bottom=bottom
    )
    moves = np.stack([_to_counts(a) for a in actions])
    hands_by_owner = np.repeat(hand, len(actions), axis=0)
    action_feat = encode_student_actions_counts(hands_by_owner, moves)
    owner = np.zeros(len(actions), dtype=np.int64)
    return rank_nlc, global_feat, action_feat, owner


class _RankResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class RolloutStudentNet(nn.Module):
    """State/action-split fast rollout network distilled from DouZero_ResNet."""

    def __init__(
        self,
        c_in: int = STUDENT_RANK_CHANNELS,
        g_in: int = STUDENT_GLOBAL_DIM,
        a_in: int = STUDENT_ACTION_DIM,
        c_hid: int = 128,
        c_out: int = 64,
        num_blocks: int = 3,
        s_hid: int = 512,
        h_dim: int = 256,
        use_bottom: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_bottom = bool(use_bottom)
        self.config = {
            "c_in": c_in,
            "g_in": g_in,
            "a_in": a_in,
            "c_hid": c_hid,
            "c_out": c_out,
            "num_blocks": num_blocks,
            "s_hid": s_hid,
            "h_dim": h_dim,
            "use_bottom": self.use_bottom,
            "dropout": float(dropout),
        }
        self.stem_conv = nn.Conv1d(c_in, c_hid, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm1d(c_hid)
        self.blocks = nn.ModuleList([_RankResBlock(c_hid) for _ in range(num_blocks)])
        self.cout_conv = nn.Conv1d(c_hid, c_out, kernel_size=1, bias=False)
        self.cout_bn = nn.BatchNorm1d(c_out)

        self.st_fc1 = nn.Linear(c_out * 15 + g_in, s_hid)
        self.st_bn1 = nn.BatchNorm1d(s_hid)
        self.st_drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.st_fc2 = nn.Linear(s_hid, s_hid)
        self.st_bn2 = nn.BatchNorm1d(s_hid)
        self.st_proj = nn.Linear(s_hid, h_dim * 2)

        self.act_fc = nn.Linear(a_in, h_dim, bias=False)
        self.head1 = nn.Linear(h_dim, h_dim)
        self.head2 = nn.Linear(h_dim, h_dim // 2)
        self.head_out = nn.Linear(h_dim // 2, 1)

    def forward(
        self,
        r_nlc: torch.Tensor,
        g: torch.Tensor,
        a: torch.Tensor,
        owner: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass accepting `r_nlc` of shape `(B, 15, C_in)`."""
        h = r_nlc.transpose(1, 2).contiguous()  # (B, C_in, 15)
        h = F.relu(self.stem_bn(self.stem_conv(h)))
        for blk in self.blocks:
            h = blk(h)
        h = F.relu(self.cout_bn(self.cout_conv(h))).flatten(1)  # (B, c_out * 15)

        s = torch.cat([h, g], dim=-1)
        s = self.st_drop(F.relu(self.st_bn1(self.st_fc1(s))))
        s = F.relu(s + self.st_bn2(self.st_fc2(s)))
        sg = self.st_proj(s)
        s_add, s_gate = sg.chunk(2, dim=-1)
        s_gate = torch.sigmoid(s_gate)

        x = F.relu(s_add.index_select(0, owner) + self.act_fc(a)) * s_gate.index_select(0, owner)
        x = x + F.relu(self.head1(x))
        x = F.relu(self.head2(x))
        return self.head_out(x)


def _fuse_linear_bn(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (lin.weight * scale[:, None]).T.contiguous().detach()
    b = (bn.bias + (lin.bias - bn.running_mean) * scale).detach()
    return w, b


class FastRolloutStudent:
    """BN-folded, BLAS-matmul CPU forward pass matching `RolloutStudentNet` bit-closely."""

    def __init__(self, model: RolloutStudentNet) -> None:
        self.use_bottom = bool(model.use_bottom)
        self._stem = _fuse(model.stem_conv, model.stem_bn)
        self._blocks = [
            (_fuse(b.conv1, b.bn1), _fuse(b.conv2, b.bn2)) for b in model.blocks
        ]
        self._cout = _fuse(model.cout_conv, model.cout_bn)
        st1_w, st1_b = _fuse_linear_bn(model.st_fc1, model.st_bn1)
        c_out = self._cout[2]
        h_dim = c_out * 15
        # Pre-permute the rank-tower slice of st1 from (c_out, 15) -> (15, c_out) and split g
        # to eliminate transpose(1,2) copy and torch.cat([h, g]) allocation on every rollout step.
        self._st1_wh = st1_w[:h_dim, :].view(c_out, 15, -1).permute(1, 0, 2).reshape(h_dim, -1).contiguous()
        self._st1_wg = st1_w[h_dim:, :].contiguous()
        self._st1_b = st1_b.contiguous()
        self._st2 = _fuse_linear_bn(model.st_fc2, model.st_bn2)
        self._st_proj_w = model.st_proj.weight.T.contiguous().detach()
        self._st_proj_b = model.st_proj.bias.detach()
        self._act_w = model.act_fc.weight.T.contiguous().detach()
        self._h1_w = model.head1.weight.T.contiguous().detach()
        self._h1_b = model.head1.bias.detach()
        self._h2_w = model.head2.weight.T.contiguous().detach()
        self._h2_b = model.head2.bias.detach()
        self._out_w = model.head_out.weight.T.contiguous().detach()
        self._out_b = model.head_out.bias.detach()

    def __call__(
        self,
        r_nlc: torch.Tensor,
        g: torch.Tensor,
        a: torch.Tensor,
        owner: torch.Tensor,
    ) -> torch.Tensor:
        h = F.relu_(_conv(r_nlc, self._stem))
        for c1, c2 in self._blocks:
            h = F.relu_(h.add_(_conv(F.relu_(_conv(h, c1)), c2)))
        h = F.relu_(_conv(h, self._cout)).reshape(r_nlc.shape[0], -1)

        s = F.relu_(torch.addmm(self._st1_b, h, self._st1_wh).addmm_(g, self._st1_wg))
        s = F.relu_(s.add_(torch.addmm(self._st2[1], s, self._st2[0])))
        sg = torch.addmm(self._st_proj_b, s, self._st_proj_w)
        half = sg.shape[1] // 2
        s_add = sg[:, :half]
        s_gate = torch.sigmoid_(sg[:, half:])

        x = F.relu_(s_add.index_select(0, owner).addmm_(a, self._act_w)).mul_(s_gate.index_select(0, owner))
        x.add_(F.relu_(torch.addmm(self._h1_b, x, self._h1_w)))
        x = F.relu_(torch.addmm(self._h2_b, x, self._h2_w))
        return torch.addmm(self._out_b, x, self._out_w)
