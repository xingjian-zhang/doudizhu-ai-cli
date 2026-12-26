"""Classic-Mode Bidding (17-card) and Doubling (20/17-card + bottom) Value Networks.

Trained on exact Classic-Mode terminal outcomes (including bombs, rockets, Spring/Anti-Spring)
under DouZero_ResNet self-play. Both networks run in <0.15 ms on 1 CPU thread.

- `Bid17Net`: Given a 17-card initial hand, predicts:
    * `ll_adp`: expected Classic unit ADP as Landlord (table score / 2, per-farmer unit)
    * `ll_win_logit`: logit of P(Landlord wins)
    * `fm_adp`: expected Classic unit ADP as Farmer
    * `fm_win_logit`: logit of P(Farmer wins)
- `Double20Net`: Given post-bottom hand (20 cards for Landlord, 17 for Farmers),
  the 3 revealed bottom cards, and seat role (`landlord`, `landlord_down`, `landlord_up`), predicts:
    * `ev_1x`: expected signed Classic unit payoff (for Landlord table payoff = 2 * ev_1x)
    * `win_logit`: logit of P(side wins)
    * `log_mult`: expected log2(2^bombs * spring) volatility
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from doudizhu_ai.cards import FULL_DECK, VALID_CARD_CODES
from doudizhu_ai.state import POSITIONS

_CODES = np.array(VALID_CARD_CODES)
_CODE_TO_RANK = np.full(31, -1)
_CODE_TO_RANK[_CODES] = np.arange(15)
_THERM = np.array([[c > j for j in range(4)] for c in range(5)], dtype=np.float32)


def _to_counts(cards: Sequence[int]) -> np.ndarray:
    if not len(cards):
        return np.zeros(15, dtype=np.int16)
    return np.bincount(_CODE_TO_RANK[np.asarray(cards)], minlength=15).astype(np.int16)


_DECK_COUNTS = _to_counts(FULL_DECK)


def _hand_structural_features(counts: np.ndarray) -> np.ndarray:
    """Compute 10 structural features from `(B, 15)` card counts."""
    b = counts.shape[0]
    out = np.empty((b, 10), dtype=np.float32)
    out[:, 0] = (counts == 1).sum(axis=1) / 15.0
    out[:, 1] = (counts == 2).sum(axis=1) / 8.0
    out[:, 2] = (counts == 3).sum(axis=1) / 5.0
    out[:, 3] = (counts == 4).sum(axis=1) / 4.0
    out[:, 4] = ((counts[:, 13] > 0) & (counts[:, 14] > 0)).astype(np.float32)
    out[:, 5] = (counts[:, 13] + counts[:, 14]) / 2.0
    out[:, 6] = counts[:, 12] / 4.0  # 2s
    out[:, 7] = counts[:, 11] / 4.0  # Aces
    out[:, 8] = counts[:, 10] / 4.0  # Kings
    out[:, 9] = counts.sum(axis=1) / 20.0
    return out


def encode_bid17_counts(hands17: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(B, 15)` 17-card hands -> `(rank_ncl: (B, 4, 15), glob: (B, 10))`."""
    c = np.clip(hands17.astype(np.int16), 0, 4)
    rank_ncl = _THERM[c].transpose(0, 2, 1).copy()  # (B, 4, 15)
    glob = _hand_structural_features(c)
    return rank_ncl, glob


def encode_double20_counts(
    my_hand: np.ndarray,
    bottom: np.ndarray,
    role_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(B, 15)` hand, `(B, 15)` bottom, `(B,)` role_id -> `(rank_ncl: (B, 12, 15), glob: (B, 15))`."""
    b = my_hand.shape[0]
    h = np.clip(my_hand.astype(np.int16), 0, 4)
    bot = np.clip(bottom.astype(np.int16), 0, 4)
    is_farmer = (role_ids != 0)[:, np.newaxis]
    unseen_free = np.clip(_DECK_COUNTS - h - np.where(is_farmer, bot, 0), 0, 4)

    rank_ncl = np.empty((b, 12, 15), dtype=np.float32)
    rank_ncl[:, 0:4, :] = _THERM[h].transpose(0, 2, 1)
    rank_ncl[:, 4:8, :] = _THERM[bot].transpose(0, 2, 1)
    rank_ncl[:, 8:12, :] = _THERM[unseen_free].transpose(0, 2, 1)

    glob = np.zeros((b, 15), dtype=np.float32)
    glob[np.arange(b), role_ids] = 1.0
    glob[:, 3:13] = _hand_structural_features(h)
    glob[:, 13] = ((bot[:, 13] + bot[:, 14]) > 0).astype(np.float32)
    glob[:, 14] = (bot[:, 12] * 2 + bot[:, 11]) / 6.0
    return rank_ncl, glob


class _Res1D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm1d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        return F.relu(out + x)


class Bid17Net(nn.Module):
    """17-card Classic-Mode bidding value network: predicts [ll_adp, ll_win_logit, fm_adp, fm_win_logit]."""

    def __init__(self, c_hid: int = 64, c_out: int = 32, mlp_hid: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.config = {"c_hid": c_hid, "c_out": c_out, "mlp_hid": mlp_hid, "dropout": float(dropout)}
        self.stem = nn.Sequential(
            nn.Conv1d(4, c_hid, 3, padding=1, bias=False),
            nn.BatchNorm1d(c_hid),
            nn.ReLU(),
        )
        self.blk1 = _Res1D(c_hid)
        self.blk2 = _Res1D(c_hid)
        self.head_c = nn.Sequential(
            nn.Conv1d(c_hid, c_out, 1, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
        )
        self.fc1 = nn.Linear(c_out * 15 + 10, mlp_hid)
        self.bn1 = nn.BatchNorm1d(mlp_hid)
        self.drop1 = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(mlp_hid, mlp_hid // 2)
        self.bn2 = nn.BatchNorm1d(mlp_hid // 2)
        self.drop2 = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.out = nn.Linear(mlp_hid // 2, 4)

    def forward(self, r_ncl: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = self.head_c(self.blk2(self.blk1(self.stem(r_ncl)))).flatten(1)
        x = self.drop1(F.relu(self.bn1(self.fc1(torch.cat([h, g], dim=-1)))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        return self.out(x)


class Double20Net(nn.Module):
    """Post-bottom Classic-Mode doubling network: predicts [ev_1x, win_logit, log2_mult]."""

    def __init__(self, c_hid: int = 64, c_out: int = 32, mlp_hid: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.config = {"c_hid": c_hid, "c_out": c_out, "mlp_hid": mlp_hid, "dropout": float(dropout)}
        self.stem = nn.Sequential(
            nn.Conv1d(12, c_hid, 3, padding=1, bias=False),
            nn.BatchNorm1d(c_hid),
            nn.ReLU(),
        )
        self.blk1 = _Res1D(c_hid)
        self.blk2 = _Res1D(c_hid)
        self.head_c = nn.Sequential(
            nn.Conv1d(c_hid, c_out, 1, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
        )
        self.fc1 = nn.Linear(c_out * 15 + 15, mlp_hid)
        self.bn1 = nn.BatchNorm1d(mlp_hid)
        self.drop1 = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(mlp_hid, mlp_hid // 2)
        self.bn2 = nn.BatchNorm1d(mlp_hid // 2)
        self.drop2 = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.out = nn.Linear(mlp_hid // 2, 3)

    def forward(self, r_ncl: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = self.head_c(self.blk2(self.blk1(self.stem(r_ncl)))).flatten(1)
        x = self.drop1(F.relu(self.bn1(self.fc1(torch.cat([h, g], dim=-1)))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        return self.out(x)


def predict_bid17(model: Bid17Net, hand17: Sequence[int]) -> dict[str, float]:
    c = _to_counts(hand17)[np.newaxis]
    r, g = encode_bid17_counts(c)
    with torch.inference_mode():
        y = model(torch.from_numpy(r), torch.from_numpy(g))[0].numpy()
    ll_wp = float(1.0 / (1.0 + np.exp(-np.clip(y[1], -12.0, 12.0))))
    fm_wp = float(1.0 / (1.0 + np.exp(-np.clip(y[3], -12.0, 12.0))))
    return {
        "ll_unit_adp": float(y[0]),
        "ll_table_adp": float(2.0 * y[0]),
        "ll_wp": ll_wp,
        "fm_unit_adp": float(y[2]),
        "fm_wp": fm_wp,
    }


def predict_double20_batch(
    model: Double20Net,
    hands: np.ndarray,
    bottoms: np.ndarray,
    role_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(ev_1x, win_prob, log2_mult)` arrays of length B."""
    r, g = encode_double20_counts(hands, bottoms, role_ids)
    with torch.inference_mode():
        y = model(torch.from_numpy(r), torch.from_numpy(g)).numpy()
    ev = y[:, 0]
    wp = 1.0 / (1.0 + np.exp(-np.clip(y[:, 1], -12.0, 12.0)))
    log_m = y[:, 2]
    return ev, wp, log_m


def predict_double20(
    model: Double20Net,
    hand: Sequence[int],
    bottom: Sequence[int],
    position: str,
) -> dict[str, float]:
    role_id = POSITIONS.index(position)
    ev, wp, lm = predict_double20_batch(
        model,
        _to_counts(hand)[np.newaxis],
        _to_counts(bottom)[np.newaxis],
        np.array([role_id], dtype=np.int64),
    )
    return {
        "unit_adp": float(ev[0]),
        "table_adp": float((2.0 if role_id == 0 else 1.0) * ev[0]),
        "win_rate": float(wp[0]),
        "log2_mult": float(lm[0]),
    }
