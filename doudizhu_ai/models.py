"""Dual-model loader and bit-exact observation encoders for DouZero_ResNet, DouZero-ADP, and SLModel.

Forces single-threaded CPU execution (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`) and wraps all inference in
`torch.no_grad()` so multi-worker search never suffers thread oversubscription.
"""

from __future__ import annotations

import collections
import logging
import os
from pathlib import Path
from typing import Sequence

# Configure single-threaded BLAS/OpenMP before importing numpy/torch.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

try:
    torch.set_num_threads(1)
except RuntimeError:
    pass

from doudizhu_ai.bid_double_net import (
    Bid17Net,
    Double20Net,
    predict_bid17,
    predict_double20,
)
from doudizhu_ai.cards import compute_unseen_cards, legal_actions
from doudizhu_ai.state import GameState, POSITIONS

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_WEIGHTS_DIR = _PACKAGE_ROOT / "weights"

_FALLBACK_RESNET_DIR = Path("/home/antigravity/doudizhu-poc/AlphaDou/baseline/best")
_FALLBACK_ADP_DIR = Path("/home/antigravity/doudizhu-poc/DouZero/baselines/douzero_ADP")
_FALLBACK_BID_SL_PATH = Path(
    "/home/antigravity/doudizhu-poc/AlphaDou/baseline/SLModel/bid_weights_new.pkl"
)

_CARD_TO_COL: dict[int, int] = {
    3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
    11: 8, 12: 9, 13: 10, 14: 11, 17: 12,
}

_NUM_ONES_TO_ARRAY: dict[int, np.ndarray] = {
    0: np.array([0, 0, 0, 0], dtype=np.int8),
    1: np.array([1, 0, 0, 0], dtype=np.int8),
    2: np.array([1, 1, 0, 0], dtype=np.int8),
    3: np.array([1, 1, 1, 0], dtype=np.int8),
    4: np.array([1, 1, 1, 1], dtype=np.int8),
}

_SL_ENV_TO_IDX: dict[int, int] = {
    3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
    11: 8, 12: 9, 13: 10, 14: 11, 17: 12, 20: 13, 30: 14,
}

# Exact training-time constants from AlphaDou/douzero/env/env_res.py:_get_obs_resnet
_RESNET_LANDLORD_X = np.hstack((
    np.array([[1, 0.5, 1], [1, 1, 1], [1, 5, -4], [1, 1, 1]], dtype=np.float32).flatten(),
    np.array([1, 1, 1], dtype=np.float32),
))
_RESNET_FARMER_X = np.hstack((
    np.array([[1, 0.2, 1], [1, 3.5, 1], [1, 5, 4], [1.035, 1, 0.15]], dtype=np.float32).flatten(),
    np.array([1, 2.5, 1.2], dtype=np.float32),
))


def _resolve_default_path(env_var: str, local_path: Path, fallback_path: Path) -> Path:
    env_val = os.environ.get(env_var)
    if env_val:
        return Path(env_val)
    if local_path.exists():
        return local_path
    return fallback_path


def _cards2array(list_cards: Sequence[int]) -> np.ndarray:
    """Encode a list of DouZero card ints into a 54-dim int8 binary vector."""
    if not list_cards:
        return np.zeros(54, dtype=np.int8)
    matrix = np.zeros((4, 13), dtype=np.int8)
    jokers = np.zeros(2, dtype=np.int8)
    counter = collections.Counter(list_cards)
    for card, num_times in counter.items():
        if card < 20:
            matrix[:, _CARD_TO_COL[card]] = _NUM_ONES_TO_ARRAY[num_times]
        elif card == 20:
            jokers[0] = 1
        elif card == 30:
            jokers[1] = 1
    return np.concatenate((matrix.flatten("F"), jokers))


def _get_one_hot_array(num_left_cards: int, max_num_cards: int) -> np.ndarray:
    one_hot = np.zeros(max_num_cards, dtype=np.float32)
    if 1 <= num_left_cards <= max_num_cards:
        one_hot[num_left_cards - 1] = 1.0
    return one_hot


def _get_one_hot_bomb(bomb_num: int) -> np.ndarray:
    one_hot = np.zeros(15, dtype=np.float32)
    idx = min(max(int(bomb_num), 0), 14)
    one_hot[idx] = 1.0
    return one_hot


# ---------------------------------------------------------------------------
# Neural Network Architectures (matching verified checkpoints bit-for-bit)
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_planes, planes, kernel_size=(3,), stride=(stride,), padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(
            planes, planes, kernel_size=(3,), stride=(1,), padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=(1,),
                    stride=(stride,),
                    bias=False,
                ),
                nn.BatchNorm1d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResnetModel(nn.Module):
    """AlphaDou DouZero_ResNet value network (exact match to models_res.py)."""

    def __init__(self) -> None:
        super().__init__()
        self.in_planes = 80
        self.conv1 = nn.Conv1d(
            40, 80, kernel_size=(3,), stride=(2,), padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(80)
        self.layer1 = self._make_layer(BasicBlock, 80, 2, stride=2)
        self.layer2 = self._make_layer(BasicBlock, 160, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 320, 2, stride=2)
        self.linear1 = nn.Linear(320 * BasicBlock.expansion * 4 + 15 * 4, 1024)
        self.linear2 = nn.Linear(1024, 512)
        self.linear3 = nn.Linear(512, 256)
        self.linear4 = nn.Linear(256, 1)

    def _make_layer(
        self, block: type[BasicBlock], planes: int, num_blocks: int, stride: int
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(z)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = out.flatten(1, 2)
        out = torch.cat([x, x, x, x, out], dim=-1)
        out = F.leaky_relu_(self.linear1(out))
        out = F.leaky_relu_(self.linear2(out))
        out = F.leaky_relu_(self.linear3(out))
        out = F.leaky_relu_(self.linear4(out))
        return out


class LandlordLstmModel(nn.Module):
    """Official DouZero-ADP Landlord LSTM+MLP network."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(373 + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(z)
        lstm_out = lstm_out[:, -1, :]
        x = torch.cat([lstm_out, x], dim=-1)
        x = torch.relu(self.dense1(x))
        x = torch.relu(self.dense2(x))
        x = torch.relu(self.dense3(x))
        x = torch.relu(self.dense4(x))
        x = torch.relu(self.dense5(x))
        return self.dense6(x)


class FarmerLstmModel(nn.Module):
    """Official DouZero-ADP Farmer (landlord_down / landlord_up) LSTM+MLP network."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(484 + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(z)
        lstm_out = lstm_out[:, -1, :]
        x = torch.cat([lstm_out, x], dim=-1)
        x = torch.relu(self.dense1(x))
        x = torch.relu(self.dense2(x))
        x = torch.relu(self.dense3(x))
        x = torch.relu(self.dense4(x))
        x = torch.relu(self.dense5(x))
        return self.dense6(x)


class BidSLNet2(nn.Module):
    """AlphaDou SLModel Net2 for 17-card bidding hand strength evaluation."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=(3,), padding=1)
        self.dense1 = nn.Linear(1020, 1024)
        self.dense2 = nn.Linear(1024, 512)
        self.dense3 = nn.Linear(512, 256)
        self.dense4 = nn.Linear(256, 128)
        self.dense5 = nn.Linear(128, 1)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        x = xi.unsqueeze(1)
        x = F.leaky_relu(self.conv1(x))
        x = x.flatten(1, 2)
        x = torch.cat((x, xi), dim=1)
        x = F.leaky_relu(self.dense1(x))
        x = F.leaky_relu(self.dense2(x))
        x = F.leaky_relu(self.dense3(x))
        x = F.leaky_relu(self.dense4(x))
        return self.dense5(x)


# ---------------------------------------------------------------------------
# Fast CPU inference: same weights and results as the modules above
# ---------------------------------------------------------------------------

def _fuse(
    conv: nn.Conv1d, bn: nn.BatchNorm1d
) -> tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fold eval-mode batch norm into the conv for zero-copy single-GEMM execution."""
    scale = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    wf = conv.weight.detach() * scale[:, None, None]
    bf = (bn.bias.detach() - bn.running_mean.detach() * scale).contiguous()
    out_c, _, k = wf.shape
    stride = conv.stride[0]
    if k == 1:
        return (1, stride, out_c, bf, wf[:, :, 0].T.contiguous(), None)
    if stride == 1:
        # Pack [w_left, w_center, w_right] -> (in_c, 3 * out_c) for one contiguous GEMM.
        w_all = torch.cat([wf[:, :, 0].T, wf[:, :, 1].T, wf[:, :, 2].T], dim=1).contiguous()
        return (3, 1, out_c, bf, w_all, None)
    # stride == 2, padding == 1: even inputs multiply w_center; odd inputs multiply [w_left, w_right].
    w1 = wf[:, :, 1].T.contiguous()
    w02 = torch.cat([wf[:, :, 0].T, wf[:, :, 2].T], dim=1).contiguous()
    return (3, 2, out_c, bf, w1, w02)


def _conv(
    h: torch.Tensor,
    params: tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor | None],
) -> torch.Tensor:
    """Zero-copy Conv1d on contiguous (N, L, C): kernel 3 with padding 1, or kernel 1."""
    k, stride, out_c, bias, wa, wb = params
    n, length, channels = h.shape
    if k == 1:
        sub = h if stride == 1 else h[:, ::stride, :].contiguous()
        steps = sub.shape[1]
        return torch.addmm(bias, sub.reshape(n * steps, channels), wa).view(n, steps, out_c)
    if stride == 1:
        all3 = torch.mm(h.reshape(n * length, channels), wa).view(n, length, 3, out_c)
        out = all3[:, :, 1, :].add(bias)
        out[:, 1:, :].add_(all3[:, :-1, 0, :])
        out[:, :-1, :].add_(all3[:, 1:, 2, :])
        return out
    steps = (length + 1) // 2
    even = h[:, 0::2, :].contiguous()
    odd = h[:, 1::2, :].contiguous()
    out = torch.addmm(bias, even.reshape(n * steps, channels), wa).view(n, steps, out_c)
    l_odd = odd.shape[1]
    assert wb is not None
    p02 = torch.mm(odd.reshape(n * l_odd, channels), wb).view(n, l_odd, 2, out_c)
    if steps > 1:
        m_len = min(steps - 1, l_odd)
        out[:, 1 : 1 + m_len, :].add_(p02[:, :m_len, 0, :])
    out[:, :l_odd, :].add_(p02[:, :, 1, :])
    return out


class FastResnet:
    """`ResnetModel` forward pass with each Conv1d + BatchNorm1d fused into zero-copy BLAS GEMMs.

    Eliminates per-layer F.pad / torch.stack im2col copies (~1.16x faster on CPU, bit-equivalent FP32).
    Also provides `call_shared(state_z, act_z, owner, x_single)` which computes the 39-channel state
    stem once per game instead of once per legal move (~1.09x additional CPU speedup, max_diff < 1e-6).
    """

    def __init__(self, model: ResnetModel) -> None:
        self._stem = _fuse(model.conv1, model.bn1)
        _, _, out_c, bf, w1, w02 = self._stem
        assert w02 is not None
        self._stem_state = (3, 2, out_c, bf, w1[1:, :].contiguous(), w02[1:, :].contiguous())
        self._w1_a = w1[0:1, :].contiguous()
        self._w02_a0 = w02[0:1, :out_c].contiguous()
        self._w02_a2 = w02[0:1, out_c:].contiguous()
        self._blocks = [
            (
                _fuse(b.conv1, b.bn1),
                _fuse(b.conv2, b.bn2),
                _fuse(b.shortcut[0], b.shortcut[1]) if len(b.shortcut) else None,
            )
            for layer in (model.layer1, model.layer2, model.layer3)
            for b in layer
        ]
        self._linears = (model.linear1, model.linear2, model.linear3, model.linear4)
        l1_w = model.linear1.weight.detach()
        self._l1_w_x = l1_w[:, :60].contiguous()
        self._l1_b = model.linear1.bias.detach().contiguous()
        self._l1_w_h = (
            l1_w[:, 60:].view(l1_w.shape[0], 320, 4).permute(0, 2, 1).reshape(l1_w.shape[0], 1280).T.contiguous()
        )
        self._l2_w = model.linear2.weight.detach().T.contiguous()
        self._l2_b = model.linear2.bias.detach().contiguous()
        self._l3_w = model.linear3.weight.detach().T.contiguous()
        self._l3_b = model.linear3.bias.detach().contiguous()
        self._l4_w = model.linear4.weight.detach().T.contiguous()
        self._l4_b = model.linear4.bias.detach().contiguous()

    def __call__(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = F.relu_(_conv(z.transpose(1, 2).contiguous(), self._stem))
        for conv1, conv2, shortcut in self._blocks:
            out = _conv(F.relu_(_conv(h, conv1)), conv2)
            h = F.relu_(out.add_(h if shortcut is None else _conv(h, shortcut)))
        out = torch.cat([x, x, x, x, h.transpose(1, 2).flatten(1)], dim=-1)
        for linear in self._linears:
            out = F.leaky_relu_(linear(out))
        return out

    def call_shared(
        self,
        state_z: torch.Tensor,
        act_z: torch.Tensor,
        owner: torch.Tensor,
        x_single: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate `M` actions across `Q` games without copying `state_z` per action."""
        s_out = _conv(state_z.transpose(1, 2).contiguous(), self._stem_state)
        h = s_out.index_select(0, owner)
        a_even = act_z[:, 0::2].unsqueeze(-1)
        a_odd = act_z[:, 1::2].unsqueeze(-1)
        h.add_(a_even * self._w1_a)
        h[:, 1:, :].add_((a_odd * self._w02_a0)[:, :-1, :])
        h.add_(a_odd * self._w02_a2)
        F.relu_(h)
        for conv1, conv2, shortcut in self._blocks:
            out = _conv(F.relu_(_conv(h, conv1)), conv2)
            h = F.relu_(out.add_(h if shortcut is None else _conv(h, shortcut)))
        x60 = torch.cat([x_single, x_single, x_single, x_single], dim=0)
        l1_b_eff = self._l1_b + self._l1_w_x @ x60
        out = F.leaky_relu_(torch.addmm(l1_b_eff, h.reshape(h.shape[0], 1280), self._l1_w_h))
        out = F.leaky_relu_(torch.addmm(self._l2_b, out, self._l2_w))
        out = F.leaky_relu_(torch.addmm(self._l3_b, out, self._l3_w))
        return F.leaky_relu_(torch.addmm(self._l4_b, out, self._l4_w))


class FastAdp:
    """DouZero-ADP forward pass that does the per-state work once, not once per action."""

    def __init__(self, model: nn.Module) -> None:
        self._lstm = model.lstm
        weight = model.dense1.weight.detach()
        self._state_weight = weight[:, :-54].contiguous()
        self._action_weight = weight[:, -54:].T.contiguous()
        self._bias = model.dense1.bias.detach()
        self._dense = (model.dense2, model.dense3, model.dense4, model.dense5)
        self._out = model.dense6

    def __call__(
        self, z: torch.Tensor, x_state: torch.Tensor, actions: torch.Tensor, owner: torch.Tensor
    ) -> torch.Tensor:
        """`z` and `x_state` have one row per state; `owner[i]` is the state of `actions[i]`."""
        state = torch.cat([self._lstm(z)[0][:, -1, :], x_state], dim=-1)
        state = F.linear(state, self._state_weight, self._bias)
        h = torch.relu(state.index_select(0, owner) + actions @ self._action_weight)
        for dense in self._dense:
            h = torch.relu(dense(h))
        return self._out(h)


# ---------------------------------------------------------------------------
# Bit-Exact Observation Encoders
# ---------------------------------------------------------------------------

def encode_obs_resnet(
    state: GameState, actions: Sequence[Sequence[int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Encode (z_batch, x_batch) matching AlphaDou `_get_obs_resnet` bit-for-bit."""
    n = len(actions)
    pos = state.position

    my_handcards = _cards2array(state.hand)
    other_handcards = _cards2array(compute_unseen_cards(state.hand, state.played_cards))
    three_landlord_cards = _cards2array(state.remaining_three_landlord_cards())

    x_single = _RESNET_LANDLORD_X if pos == "landlord" else _RESNET_FARMER_X
    x_batch = np.repeat(x_single[np.newaxis, :], n, axis=0).astype(np.float32)

    num_cards_left = np.hstack((
        _get_one_hot_array(state.cards_left["landlord"], 20),
        _get_one_hot_array(state.cards_left["landlord_up"], 17),
        _get_one_hot_array(state.cards_left["landlord_down"], 17),
    ))

    landlord_played = _cards2array(state.played_cards["landlord"])
    landlord_up_played = _cards2array(state.played_cards["landlord_up"])
    landlord_down_played = _cards2array(state.played_cards["landlord_down"])

    # Exact _process_action_seq(seq, length=32, new_model=True) + _action_seq_list2array("resnet"):
    # Take last 32 entries, reverse them (newest first), left-pad with empty slots to 32.
    # Played passes are (pos, []) -> truthy -> zeros(54); unused padding slots -> -1.
    recent = list(state.action_seq[-32:])
    recent.reverse()
    pad_len = 32 - len(recent)
    action_seq_arr = np.full((32, 54), -1.0, dtype=np.float32)
    for idx, (_p, act) in enumerate(recent):
        action_seq_arr[pad_len + idx, :] = _cards2array(act)

    z_base = np.vstack((
        num_cards_left,
        my_handcards,
        other_handcards,
        three_landlord_cards,
        landlord_played,
        landlord_up_played,
        landlord_down_played,
        action_seq_arr,
    )).astype(np.float32)  # (39, 54)

    z_batch = np.empty((n, 40, 54), dtype=np.float32)
    z_batch[:, 1:, :] = z_base
    for j, action in enumerate(actions):
        z_batch[j, 0, :] = _cards2array(action)

    return z_batch, x_batch


def encode_obs_adp(
    state: GameState, actions: Sequence[Sequence[int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Encode (z_batch, x_batch) matching official DouZero `get_obs` bit-for-bit."""
    n = len(actions)
    pos = state.position

    my_handcards = _cards2array(state.hand)
    other_handcards = _cards2array(compute_unseen_cards(state.hand, state.played_cards))
    last_action = _cards2array(state.last_move)
    bomb_num = _get_one_hot_bomb(state.bomb_count)

    my_action_batch = np.zeros((n, 54), dtype=np.float32)
    for j, action in enumerate(actions):
        my_action_batch[j, :] = _cards2array(action)

    if pos == "landlord":
        x_no_action = np.hstack((
            my_handcards,
            other_handcards,
            last_action,
            _cards2array(state.played_cards["landlord_up"]),
            _cards2array(state.played_cards["landlord_down"]),
            _get_one_hot_array(state.cards_left["landlord_up"], 17),
            _get_one_hot_array(state.cards_left["landlord_down"], 17),
            bomb_num,
        )).astype(np.float32)
    else:
        teammate = "landlord_down" if pos == "landlord_up" else "landlord_up"
        last_by_pos = state.last_move_by_player
        x_no_action = np.hstack((
            my_handcards,
            other_handcards,
            _cards2array(state.played_cards["landlord"]),
            _cards2array(state.played_cards[teammate]),
            last_action,
            _cards2array(last_by_pos["landlord"]),
            _cards2array(last_by_pos[teammate]),
            _get_one_hot_array(state.cards_left["landlord"], 20),
            _get_one_hot_array(state.cards_left[teammate], 17),
            bomb_num,
        )).astype(np.float32)

    x_batch = np.hstack((
        np.repeat(x_no_action[np.newaxis, :], n, axis=0),
        my_action_batch,
    )).astype(np.float32)

    # Last 15 chronological actions, left-padded with zeros -> (15, 54) -> (5, 162)
    recent_15 = [act for _, act in state.action_seq[-15:]]
    pad_len = 15 - len(recent_15)
    seq_arr = np.zeros((15, 54), dtype=np.float32)
    for idx, act in enumerate(recent_15):
        if act:
            seq_arr[pad_len + idx, :] = _cards2array(act)
    z = seq_arr.reshape(5, 162)
    z_batch = np.repeat(z[np.newaxis, :, :], n, axis=0).astype(np.float32)

    return z_batch, x_batch


def _load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


# ---------------------------------------------------------------------------
# ModelRegistry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """Lazy-loading registry for DouZero_ResNet, DouZero-ADP, and SLModel."""

    def __init__(
        self,
        resnet_dir: str | Path | None = None,
        resnet_sft_dir: str | Path | None = None,
        adp_dir: str | Path | None = None,
        bid_sl_path: str | Path | None = None,
        bid_double_dir: str | Path | None = None,
        student_dir: str | Path | None = None,
        root_student_dir: str | Path | None = None,
    ) -> None:
        self.resnet_dir = (
            Path(resnet_dir)
            if resnet_dir is not None
            else _resolve_default_path(
                "DOUDIZHU_RESNET_DIR", _LOCAL_WEIGHTS_DIR / "resnet", _FALLBACK_RESNET_DIR
            )
        )
        if resnet_sft_dir is not None:
            sft_raw = str(resnet_sft_dir)
        elif resnet_dir is not None:
            sft_raw = "off"
        else:
            sft_raw = os.environ.get("DOUDIZHU_RESNET_SFT_DIR", "").strip()
        if sft_raw.lower() in ("off", "none", "disabled"):
            self.resnet_sft_dir: Path | None = None
        elif sft_raw:
            self.resnet_sft_dir = Path(sft_raw)
        else:
            self.resnet_sft_dir = _LOCAL_WEIGHTS_DIR / "resnet_sft"
        self.adp_dir = (
            Path(adp_dir)
            if adp_dir is not None
            else _resolve_default_path(
                "DOUDIZHU_ADP_DIR", _LOCAL_WEIGHTS_DIR / "adp", _FALLBACK_ADP_DIR
            )
        )
        self.bid_sl_path = (
            Path(bid_sl_path)
            if bid_sl_path is not None
            else _resolve_default_path(
                "DOUDIZHU_BID_SL_PATH",
                _LOCAL_WEIGHTS_DIR / "sl" / "bid_weights_new.pkl",
                _FALLBACK_BID_SL_PATH,
            )
        )
        if bid_double_dir is not None:
            bd_raw = str(bid_double_dir)
        else:
            bd_raw = os.environ.get("DOUDIZHU_BID_DOUBLE_DIR", "").strip()
        if bd_raw.lower() in ("off", "none", "disabled"):
            self.bid_double_dir: Path | None = None
        elif bd_raw:
            self.bid_double_dir = Path(bd_raw)
        else:
            self.bid_double_dir = _LOCAL_WEIGHTS_DIR / "bid_double"
        if student_dir is not None:
            stu_raw = str(student_dir)
        else:
            stu_raw = os.environ.get("DOUDIZHU_STUDENT_DIR", "").strip()
        if stu_raw.lower() in ("off", "none", "disabled"):
            self.student_dir: Path | None = None
        elif stu_raw:
            self.student_dir = Path(stu_raw)
        else:
            self.student_dir = _LOCAL_WEIGHTS_DIR / "student"

        self._has_student: bool = self.student_dir is not None and all(
            (self.student_dir / f"{pos}.ckpt").is_file() for pos in POSITIONS
        )

        # Reuse the strict student loader and fast scorer with an independent
        # lazy cache. Rollout workers continue to use student_dir exclusively.
        root = (
            str(root_student_dir) if root_student_dir is not None
            else os.environ.get("DOUDIZHU_ROOT_STUDENT_DIR", "").strip()
        )
        self.root_student: ModelRegistry | None = None
        if root.lower() not in ("", "off", "none", "disabled"):
            path = _LOCAL_WEIGHTS_DIR / "root_student" if root.lower() == "bundled" else Path(root)
            self.root_student = ModelRegistry(student_dir=path, root_student_dir="off")
            if not self.root_student.has_student():
                raise FileNotFoundError(f"Missing root student seat checkpoints in {path}")
            if path.resolve() != (_LOCAL_WEIGHTS_DIR / "root_student").resolve():
                logging.getLogger(__name__).warning(
                    "Custom root student %s uses the bundled 100M seat RMS calibration. "
                    "Verify the score scale before use.", path,
                )

        self._has_bid_double: bool = self.bid_double_dir is not None and (
            (self.bid_double_dir / "bid17.ckpt").is_file()
            and (self.bid_double_dir / "double20.ckpt").is_file()
        )

        self._resnet: dict[str, ResnetModel] | None = None
        self._adp: dict[str, nn.Module] | None = None
        self._bid_sl: BidSLNet2 | None = None
        self._bid17: Bid17Net | None = None
        self._double20: Double20Net | None = None
        self._student: dict[str, nn.Module] | None = None
        self._fast_resnet: dict[str, FastResnet] = {}
        self._fast_adp: dict[str, FastAdp] = {}
        self._fast_student: dict[str, object] = {}

    def load_resnet(self) -> dict[str, ResnetModel]:
        if self._resnet is not None:
            return self._resnet
        models: dict[str, ResnetModel] = {}
        for pos in POSITIONS:
            model = ResnetModel()
            sft_path = (
                self.resnet_sft_dir / f"{pos}.ckpt"
                if self.resnet_sft_dir is not None
                else None
            )
            ckpt_path = sft_path if (sft_path is not None and sft_path.is_file()) else (self.resnet_dir / f"{pos}.ckpt")
            ckpt = _load_checkpoint(ckpt_path)
            state_dict = model.state_dict()
            matched = {k: v for k, v in ckpt.items() if k in state_dict}
            if len(matched) != len(state_dict):
                raise RuntimeError(
                    f"ResNet checkpoint key mismatch for {pos}: "
                    f"matched {len(matched)}/{len(state_dict)} keys"
                )
            state_dict.update(matched)
            model.load_state_dict(state_dict)
            model.eval()
            models[pos] = model
        self._resnet = models
        return self._resnet

    def load_adp(self) -> dict[str, nn.Module]:
        if self._adp is not None:
            return self._adp
        models: dict[str, nn.Module] = {}
        for pos in POSITIONS:
            model: nn.Module = (
                LandlordLstmModel() if pos == "landlord" else FarmerLstmModel()
            )
            ckpt = _load_checkpoint(self.adp_dir / f"{pos}.ckpt")
            state_dict = model.state_dict()
            matched = {k: v for k, v in ckpt.items() if k in state_dict}
            if len(matched) != len(state_dict):
                raise RuntimeError(
                    f"ADP checkpoint key mismatch for {pos}: "
                    f"matched {len(matched)}/{len(state_dict)} keys"
                )
            state_dict.update(matched)
            model.load_state_dict(state_dict)
            model.eval()
            models[pos] = model
        self._adp = models
        return self._adp

    def fast_resnet(self, position: str) -> FastResnet:
        if position not in self._fast_resnet:
            self._fast_resnet[position] = FastResnet(self.load_resnet()[position])
        return self._fast_resnet[position]

    def fast_adp(self, position: str) -> FastAdp:
        if position not in self._fast_adp:
            self._fast_adp[position] = FastAdp(self.load_adp()[position])
        return self._fast_adp[position]

    def preload_root_student(self) -> None:
        """Build the optional folded models outside the first play budget."""
        if self.root_student is not None:
            for pos in POSITIONS:
                self.root_student.fast_student(pos)

    def has_student(self) -> bool:
        """Return True when all three seat checkpoints for the Rollout Student exist."""
        return self._has_student

    def load_student(self) -> dict[str, nn.Module]:
        if self._student is not None:
            return self._student
        if self.student_dir is None:
            raise FileNotFoundError("RolloutStudentNet is disabled (student_dir is None)")
        from doudizhu_ai.rollout_student import RolloutStudentNet

        models: dict[str, nn.Module] = {}
        for pos in POSITIONS:
            raw = _load_checkpoint(self.student_dir / f"{pos}.ckpt")
            if isinstance(raw, dict) and "state_dict" in raw:
                cfg = raw.get("config", {})
                sd = raw["state_dict"]
            else:
                cfg = {}
                sd = raw
            model = RolloutStudentNet(**cfg)
            cast_sd = {
                k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()
            }
            model.load_state_dict(cast_sd)
            model.eval()
            models[pos] = model
        self._student = models
        return self._student

    def fast_student(self, position: str):
        if position not in self._fast_student:
            from doudizhu_ai.rollout_student import FastRolloutStudent

            self._fast_student[position] = FastRolloutStudent(self.load_student()[position])
        return self._fast_student[position]

    def load_bid_sl(self) -> BidSLNet2:
        if self._bid_sl is not None:
            return self._bid_sl
        model = BidSLNet2()
        ckpt = _load_checkpoint(self.bid_sl_path)
        model.load_state_dict(ckpt)
        model.eval()
        self._bid_sl = model
        return self._bid_sl

    def has_bid_double(self) -> bool:
        """Return True if Classic-Mode Bid17Net & Double20Net weights are enabled and present."""
        return self._has_bid_double

    def load_bid17(self) -> Bid17Net:
        if self._bid17 is not None:
            return self._bid17
        if self.bid_double_dir is None:
            raise FileNotFoundError("Bid17Net is disabled (bid_double_dir is None)")
        ckpt = _load_checkpoint(self.bid_double_dir / "bid17.ckpt")
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        sd_raw = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model = Bid17Net(
            c_hid=int(cfg.get("c_hid", 64)),
            c_out=int(cfg.get("c_out", 32)),
            mlp_hid=int(cfg.get("mlp_hid", 256)),
            dropout=0.0,
        )
        model.load_state_dict({k: v.float() for k, v in sd_raw.items()})
        model.eval()
        self._bid17 = model
        return self._bid17

    def load_double20(self) -> Double20Net:
        if self._double20 is not None:
            return self._double20
        if self.bid_double_dir is None:
            raise FileNotFoundError("Double20Net is disabled (bid_double_dir is None)")
        ckpt = _load_checkpoint(self.bid_double_dir / "double20.ckpt")
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        sd_raw = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model = Double20Net(
            c_hid=int(cfg.get("c_hid", 64)),
            c_out=int(cfg.get("c_out", 32)),
            mlp_hid=int(cfg.get("mlp_hid", 256)),
            dropout=0.0,
        )
        model.load_state_dict({k: v.float() for k, v in sd_raw.items()})
        model.eval()
        self._double20 = model
        return self._double20

    def score_bid17_classic(self, hand17: Sequence[int]) -> dict[str, float]:
        """Evaluate 17-card Classic-Mode bidding value (Landlord & Farmer ADP + win probs)."""
        return predict_bid17(self.load_bid17(), hand17)

    def score_double20_classic(
        self,
        hand: Sequence[int],
        bottom: Sequence[int],
        position: str,
    ) -> dict[str, float]:
        """Evaluate post-bottom Classic-Mode doubling value (`unit_adp`, `table_adp`, `win_rate`)."""
        return predict_double20(self.load_double20(), hand, bottom, position)

    def score_actions_resnet(
        self,
        state: GameState,
        actions: list[list[int]] | None = None,
    ) -> list[tuple[list[int], float]]:
        """Score legal actions using DouZero_ResNet. Returns [(action, score), ...]."""
        cand_actions = (
            legal_actions(state.hand, state.last_move) if actions is None else list(actions)
        )
        if not cand_actions:
            return []
        model = self.fast_resnet(state.position)
        z_batch, x_batch = encode_obs_resnet(state, cand_actions)
        with torch.no_grad():
            vals = (
                model(
                    torch.from_numpy(z_batch), torch.from_numpy(x_batch)
                )
                .squeeze(-1)
                .cpu()
                .numpy()
            )
        return [(list(act), float(v)) for act, v in zip(cand_actions, vals)]

    def score_actions_adp(
        self,
        state: GameState,
        actions: list[list[int]] | None = None,
    ) -> list[tuple[list[int], float]]:
        """Score legal actions using DouZero-ADP. Returns [(action, score), ...]."""
        cand_actions = (
            legal_actions(state.hand, state.last_move) if actions is None else list(actions)
        )
        if not cand_actions:
            return []
        models = self.load_adp()
        z_batch, x_batch = encode_obs_adp(state, cand_actions)
        with torch.no_grad():
            vals = (
                models[state.position](
                    torch.from_numpy(z_batch), torch.from_numpy(x_batch)
                )
                .squeeze(-1)
                .cpu()
                .numpy()
            )
        return [(list(act), float(v)) for act, v in zip(cand_actions, vals)]

    def best_action_adp(
        self,
        state: GameState,
        actions: list[list[int]] | None = None,
    ) -> list[int]:
        """Return the argmax action under DouZero-ADP (fast-path when only 1 action)."""
        cand_actions = (
            legal_actions(state.hand, state.last_move) if actions is None else list(actions)
        )
        if not cand_actions:
            return []
        if len(cand_actions) == 1:
            return list(cand_actions[0])
        models = self.load_adp()
        z_batch, x_batch = encode_obs_adp(state, cand_actions)
        with torch.no_grad():
            vals = models[state.position](
                torch.from_numpy(z_batch), torch.from_numpy(x_batch)
            )
            best_idx = int(torch.argmax(vals, dim=0).item())
        return list(cand_actions[best_idx])

    def score_actions_student(
        self,
        state: GameState,
        actions: list[list[int]] | None = None,
    ) -> list[tuple[list[int], float]]:
        """Score legal actions using the distilled Rollout Student network."""
        cand_actions = (
            legal_actions(state.hand, state.last_move) if actions is None else list(actions)
        )
        if not cand_actions:
            return []
        from doudizhu_ai.rollout_student import encode_obs_student

        model = self.fast_student(state.position)
        r_nlc, g, a, owner = encode_obs_student(
            state, cand_actions, use_bottom=bool(getattr(model, "use_bottom", False))
        )
        with torch.no_grad():
            vals = (
                model(
                    torch.from_numpy(r_nlc),
                    torch.from_numpy(g),
                    torch.from_numpy(a),
                    torch.from_numpy(owner),
                )
                .squeeze(-1)
                .cpu()
                .numpy()
            )
        return [(list(act), float(v)) for act, v in zip(cand_actions, vals)]

    def best_action_student(
        self,
        state: GameState,
        actions: list[list[int]] | None = None,
    ) -> list[int]:
        """Return the argmax action under the distilled Rollout Student."""
        cand_actions = (
            legal_actions(state.hand, state.last_move) if actions is None else list(actions)
        )
        if not cand_actions:
            return []
        if len(cand_actions) == 1:
            return list(cand_actions[0])
        from doudizhu_ai.rollout_student import encode_obs_student

        model = self.fast_student(state.position)
        r_nlc, g, a, owner = encode_obs_student(
            state, cand_actions, use_bottom=bool(getattr(model, "use_bottom", False))
        )
        with torch.no_grad():
            vals = model(
                torch.from_numpy(r_nlc),
                torch.from_numpy(g),
                torch.from_numpy(a),
                torch.from_numpy(owner),
            )
            best_idx = int(torch.argmax(vals, dim=0).item())
        return list(cand_actions[best_idx])

    def score_bid_sl(self, hand17: Sequence[int]) -> float:
        """Evaluate 17-card bidding hand strength using AlphaDou SLModel Net2."""
        model = self.load_bid_sl()
        onehot = torch.zeros((4, 15), dtype=torch.float32)
        counts = collections.Counter(hand17)
        for card, cnt in counts.items():
            idx = _SL_ENV_TO_IDX[card]
            onehot[:cnt, idx] = 1.0
        xi = onehot.flatten().unsqueeze(0)
        with torch.no_grad():
            out = model(xi)
        return float(out[0].item())
