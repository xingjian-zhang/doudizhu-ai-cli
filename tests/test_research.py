"""Regression tests for the identities of frozen deals and evaluation results."""

import json
from pathlib import Path

import pytest

from research import eval_bid_double as bids
from research.provenance import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_inputs():
    for name, expected in json.loads((ROOT / "research/frozen.json").read_text()).items():
        assert digest(ROOT / name) == expected, name


def test_outcome_cache_covers_deals_in_order_and_model(tmp_path, monkeypatch):
    deals = bids.deals_to_bid_deals(json.loads((ROOT / "research/deals_dev100.json").read_text())[:2])
    path = tmp_path / "outcomes.json"
    rows = [[i, seat, "landlord", 0, 3, 2] for i in range(2) for seat in range(3)]
    monkeypatch.setattr(bids, "resnet_hashes", lambda r: {"landlord": "A"})
    identity = bids.cache_identity(deals)
    for data, message in [
        (rows, "Legacy"),
        ({"identity": identity, "rows": rows[:-1]}, "Incomplete"),
        ({"identity": identity, "rows": rows[:-1] + rows[:1]}, "Duplicate"),
    ]:
        write_json(path, data)
        with pytest.raises(ValueError, match=message):
            bids.build_or_load_outcome_cache(deals, path, 1)
    write_json(path, {"identity": identity, "rows": rows})
    assert len(bids.build_or_load_outcome_cache(deals, path, 1)) == 6
    for changed in (deals[::-1], deals[:1] * 2):
        with pytest.raises(ValueError, match="mismatched"):
            bids.build_or_load_outcome_cache(changed, path, 1)
    monkeypatch.setattr(bids, "resnet_hashes", lambda r: {"landlord": "B"})
    with pytest.raises(ValueError, match="mismatched"):
        bids.build_or_load_outcome_cache(deals, path, 1)


def test_report_keeps_paired_errors_with_their_own_runs(tmp_path):
    from research.render_artifact import render

    report = tmp_path / "report.html"
    render(Path("research/ledger.json"), report)
    html = report.read_text()
    assert "+0.1575 ± 0.0414" in html
    assert "+0.2250 ± 0.0447" in html
    assert "+0.19125" in html
    assert "+0.191 ± 0.041" not in html


def test_frozen_endgames_replay_exactly():
    from doudizhu_ai.cards import legal_actions
    from doudizhu_ai.simulation import MutableGame, game_from_deal

    for puzzle in json.loads(Path("research/endgame_dev100.json").read_text()):
        final = MutableGame.from_dict(puzzle)
        deal = {p: final.hands[p] + played for p, played in final.played_cards.items()}
        game = game_from_deal({**deal, "three_landlord_cards": final.three_landlord_cards})
        for pos, cards in final.action_seq:
            assert game.pos == pos
            assert cards in legal_actions(game.hands[pos], game.last_move)
            assert game.step(cards) is None
        assert game == final


def test_shard_plan_exact_and_stable(tmp_path):
    from argparse import Namespace
    from research.shards import plan_shards, shard_sizes

    assert shard_sizes(10, 3, 8) == [(8, 4), (9, 3), (10, 3)]
    assert shard_sizes(2, 4) == [(0, 1), (1, 1)]
    args = Namespace(out_dir=tmp_path, procs=1, shards=3, shard_offset=0)
    first = plan_shards(args, 10, ("bid",))
    args.procs = 2
    assert first == plan_shards(args, 10, ("bid",))
    (tmp_path / "bid_shard_002.npz").touch()
    with pytest.raises(FileExistsError):
        plan_shards(args, 10, ("bid",))


def test_training_split_rejects_overlap_and_drift(tmp_path):
    from argparse import Namespace
    from research.shards import record_split

    args = Namespace(out_dir=str(tmp_path), val_shards=1)
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"train")
    b.write_bytes(b"train")
    groups = dict(train=[str(a)], validation=[str(b)])
    with pytest.raises(ValueError, match="Duplicate"):
        record_split(args, **groups)
    b.write_bytes(b"validation")
    record_split(args, **groups)
    record_split(args, **groups)
    b.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        record_split(args, **groups)
    args.val_shards = 0
    with pytest.raises(ValueError, match="positive"):
        record_split(args, **groups)


@pytest.mark.parametrize(("actions", "seats", "expected"), [
    (["pass"] * 3, [0, 1, 2], (None, 0)),
    (["pass", "pass", "call"], [0, 1, 2], (2, 1)),
    (["pass", "call", "rob", "pass"], [0, 1, 2, 1], (2, 2)),
    (["call", "rob", "rob", "rob"], [0, 1, 2, 0], (0, 8)),
])
def test_classic_auction(actions, seats, expected):
    def policy(seat, hand, history):
        assert seat == seats[len(history)]
        assert hand == [seat]
        assert [h["action"] for h in history] == actions[:len(history)]
        return actions[len(history)]

    assert bids.run_classic_bidding_auction([[0], [1], [2]], [policy] * 3) == expected
