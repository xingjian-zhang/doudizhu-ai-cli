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
