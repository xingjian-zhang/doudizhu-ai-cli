"""Replay identical deals under two policies and score the true allocation by chain rule."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from research import report_eval as bench
from research.report_diagnostics import forecasts, calibration, events
from research.provenance import write_json
from doudizhu_ai.belief_net import _counts_from_cards, extract_canonical_state_np
from doudizhu_ai.belief_transformer_v2 import (
    BeliefNetTransformerV2,
    build_features_v3_batch_torch,
)
from doudizhu_ai.cards import legal_actions
import numpy as np
import torch


@torch.no_grad()
def score(data, model, temp):
    inputs = [
        torch.as_tensor(np.stack([r[k] for r in data]), dtype=torch.long)
        for k in ("seat", "my_hand", "played", "bottom", "seq32", "cards_left", "free0")
    ]
    seq, rank, glob, pool, need, other = build_features_v3_batch_torch(*inputs[:6])
    actual = inputs[-1]
    assert torch.all(actual.sum(1) == need) and torch.all(actual <= pool)
    learned = model.forward_teacher_forced(
        seq, rank, glob, pool, actual, need, temperature=temp
    )[0]
    uniform = model.forward_teacher_forced(
        seq, rank, glob, pool, actual, need, temperature=0.0
    )[0]
    # With only one free rank even a nonempty split is forced by hand sizes.
    keep = (need > 0) & (other > 0) & ((pool > 0).sum(dim=1) > 1)
    return torch.stack((uniform[keep], learned[keep]), dim=1)


def collect(items, noise):
    rng = random.Random(442)
    data, rows = [], []
    for i, deal in enumerate(items):
        game = bench.suite.game_from_deal(deal)
        while True:
            s = game.to_state()
            if game.turns % 6 == i % 6:
                canon = extract_canonical_state_np(s)
                target = bench.suite.POSITIONS[(canon["seat"] + 1) % 3]
                actual = game.hands[target]
                free = _counts_from_cards(actual)
                if target == "landlord":
                    free -= canon["bottom"]
                data.append(dict(**canon, free0=free))
                rows.append(
                    dict(
                        truth=events(actual),
                        **forecasts(s, target, 1000 * i + game.turns),
                    )
                )
            if rng.random() < noise:
                move = rng.choice(legal_actions(s.hand, s.last_move))
            else:
                move = bench.suite.choose_resnet_action(s, bench.raw)
            if game.step(move):
                break
    return data, rows


def main():
    bench.initialize()
    net = bench.configs["learned"].net
    fields = ("t_ch", "r_ch", "n_t_layers", "n_r_layers", "hidden", "n_blocks", "d_ar")
    model = BeliefNetTransformerV2(**{k: getattr(net, k) for k in fields}).eval()
    with np.load("weights/belief/belief_v1.npz") as saved:
        # The exporter deliberately drops the two unused auxiliary heads.
        model.load_state_dict(
            {
                k: (v if k.startswith("aux_") else torch.from_numpy(saved[k]))
                for k, v in model.state_dict().items()
            }
        )
    items = bench.deals(2026122904, 96)
    output = {}
    for noise in (0, 0.25):
        data, rows = collect(items, noise)
        nll = torch.cat(
            [
                score(data[i : i + 64], model, net.temperature)
                for i in range(0, len(data), 64)
            ]
        )
        baseline, learned = nll.double().mean(0).tolist()
        output[str(noise)] = dict(
            positions=len(data),
            nontrivial=len(nll),
            uniform=baseline,
            learned=learned,
            bits=(baseline - learned) / np.log(2),
            events=calibration(rows),
        )
        print(noise, len(nll), baseline, learned, output[str(noise)]["bits"])
    write_json(Path(sys.argv[1]), output)


if __name__ == "__main__":
    main()
