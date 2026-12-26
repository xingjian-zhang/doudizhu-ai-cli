#!/usr/bin/env python3
"""Render the self-contained bilingual doudizhu-ai-architecture HTML artifact
with the live Auto-Research Version Evolution & Improvement Curve (Section 9).

Reads `research/ledger.json` and writes the updated HTML to `--out`.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_HTML_PATH = REPO_ROOT / "research" / "base_report.html"
ORIG_HTML_PATH = Path("/home/jimmyzxj/Projects/Public/artifacts/docs/doudizhu-ai-architecture/index.html")


def _fmt_signed(v: float | None, digits: int = 3) -> str:
    if v is None:
        return "—"
    return f"{v:+.{digits}f}"


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{100.0 * v:.1f}%"


def _build_curve_svg(entries: list[dict[str, Any]], lang: str) -> str:
    """Build a crisp dual-panel SVG improvement curve (vs Raw ResNet & H2H vs v0.0)."""
    # Filter entries that have dev100_vs_resnet
    pts = [e for e in entries if e.get("dev100_vs_resnet")]
    if not pts:
        return (
            '<div class="callout">暂无评测数据 / No benchmark data yet.</div>'
        )

    W, H = 840, 360
    pad_l, pad_r, pad_t, pad_b = 64, 28, 42, 84
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    # Gather Y range across dev100_vs_resnet, dev100_vs_v0, test200_vs_resnet
    y_vals: list[float] = [0.0]
    for e in pts:
        d = e["dev100_vs_resnet"]
        se = d.get("paired_se", 0.0) or 0.0
        y_vals.extend([d["overall_unit_adp"] - se, d["overall_unit_adp"] + se])
        if e.get("dev100_vs_v0"):
            h2h = e["dev100_vs_v0"]
            hse = h2h.get("paired_se", 0.0) or 0.0
            y_vals.extend([h2h["overall_unit_adp"] - hse, h2h["overall_unit_adp"] + hse])
        if e.get("test200_vs_resnet"):
            t = e["test200_vs_resnet"]
            y_vals.append(t["overall_unit_adp"])

    y_min = min(y_vals) - 0.06
    y_max = max(y_vals) + 0.08
    if y_max - y_min < 0.30:
        mid = 0.5 * (y_min + y_max)
        y_min, y_max = mid - 0.15, mid + 0.15

    # Round grid nicely
    step = 0.10 if (y_max - y_min) <= 0.7 else 0.20
    y_lo = math.floor(y_min / step) * step
    y_hi = math.ceil(y_max / step) * step

    def sx(idx: int) -> float:
        if len(pts) == 1:
            return pad_l + plot_w * 0.5
        inner = min(38.0, plot_w * 0.08)
        return pad_l + inner + (idx / (len(pts) - 1)) * (plot_w - 2.0 * inner)

    def sy(val: float) -> float:
        return pad_t + (y_hi - val) / max(1e-9, y_hi - y_lo) * plot_h

    svg: list[str] = []
    title = (
        "Auto-Research 迭代改进曲线（Unit ADP，含 ±1 SE 误差棒）"
        if lang == "zh"
        else "Auto-Research Improvement Curve (Unit ADP with ±1 SE error bars)"
    )
    svg.append(
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}">'
    )
    svg.append(
        f'<text x="{pad_l}" y="22" fill="var(--fg)" font-size="13.5" font-weight="700">{html.escape(title)}</text>'
    )

    # Legend (2 clean rows at bottom, zero overlap)
    leg_items = (
        [
            ("solid_good", "实心绿点/线：采纳版本 vs 原版 ResNet (dev100)"),
            ("solid_accent", "实心蓝点/虚线：直面胜分 vs 冻结版 v0.0 (dev100)"),
            ("diamond_purple", "紫色菱形：留出测试集验证 (test200)"),
            ("hollow_muted", "空心灰点：未采纳探索（留档对照）"),
        ]
        if lang == "zh"
        else [
            ("solid_good", "Green dot/line: Accepted vs Raw ResNet (dev100)"),
            ("solid_accent", "Blue dot/dashed: Direct H2H vs frozen v0.0 (dev100)"),
            ("diamond_purple", "Purple diamond: Held-out test200 check"),
            ("hollow_muted", "Hollow gray: Rejected exploration (logged)"),
        ]
    )
    for idx_leg, (kind, txt) in enumerate(leg_items):
        col_idx = idx_leg % 2
        row_idx = idx_leg // 2
        lx = pad_l + col_idx * 380
        ly = H - 28 + row_idx * 18
        if kind == "solid_good":
            svg.append(f'<circle cx="{lx + 5}" cy="{ly - 4}" r="4.5" fill="var(--good)"/>')
        elif kind == "solid_accent":
            svg.append(f'<circle cx="{lx + 5}" cy="{ly - 4}" r="4.2" fill="var(--accent)"/>')
        elif kind == "diamond_purple":
            svg.append(
                f'<polygon points="{lx + 5},{ly - 9} {lx + 10},{ly - 4} {lx + 5},{ly + 1} {lx},{ly - 4}" '
                f'fill="var(--purple)"/>'
            )
        else:
            svg.append(
                f'<circle cx="{lx + 5}" cy="{ly - 4}" r="4.2" fill="var(--card)" stroke="var(--muted)" stroke-width="1.6"/>'
            )
        svg.append(f'<text x="{lx + 15}" y="{ly}" fill="var(--muted)" font-size="10.8">{html.escape(txt)}</text>')

    # Horizontal gridlines
    y_tick = y_lo
    while y_tick <= y_hi + 1e-6:
        yy = sy(y_tick)
        is_zero = abs(y_tick) < 1e-6
        stroke = "var(--fg)" if is_zero else "var(--border)"
        dash = "" if is_zero else ' stroke-dasharray="3,3"'
        sw = "1.2" if is_zero else "1"
        op = "0.5" if is_zero else "0.7"
        svg.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{op}"{dash}/>'
        )
        svg.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--muted)" '
            f'font-size="10.5" font-family="monospace">{y_tick:+.2f}</text>'
        )
        y_tick += step

    # Accepted trajectory polylines
    acc_resnet_pts: list[tuple[float, float]] = []
    acc_h2h_pts: list[tuple[float, float]] = []
    acc_t200_pts: list[tuple[float, float]] = []
    for i, e in enumerate(pts):
        x = sx(i)
        if e.get("status") in ("baseline", "accepted"):
            acc_resnet_pts.append((x, sy(e["dev100_vs_resnet"]["overall_unit_adp"])))
            if e.get("dev100_vs_v0"):
                acc_h2h_pts.append((x, sy(e["dev100_vs_v0"]["overall_unit_adp"])))
            elif e.get("status") == "baseline":
                acc_h2h_pts.append((x, sy(0.0)))
            if e.get("test200_vs_resnet"):
                acc_t200_pts.append((x, sy(e["test200_vs_resnet"]["overall_unit_adp"])))

    if len(acc_resnet_pts) >= 2:
        d_str = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y) in enumerate(acc_resnet_pts))
        svg.append(f'<path d="{d_str}" fill="none" stroke="var(--good)" stroke-width="2.5"/>')

    if len(acc_t200_pts) >= 2:
        d_str = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y) in enumerate(acc_t200_pts))
        svg.append(f'<path d="{d_str}" fill="none" stroke="var(--purple)" stroke-width="2.2" opacity="0.9"/>')

    if len(acc_h2h_pts) >= 2:
        d_str = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y) in enumerate(acc_h2h_pts))
        svg.append(f'<path d="{d_str}" fill="none" stroke="var(--accent)" stroke-width="2.0" stroke-dasharray="5,3"/>')

    # Points + error bars + x labels
    for i, e in enumerate(pts):
        x = sx(i)
        d = e["dev100_vs_resnet"]
        val = d["overall_unit_adp"]
        se = d.get("paired_se", 0.0) or 0.0
        y = sy(val)
        status = e.get("status", "rejected")
        is_acc = status in ("baseline", "accepted")

        # Error bar
        y_top = sy(val + se)
        y_bot = sy(val - se)
        eb_col = "var(--good)" if is_acc else "var(--muted)"
        svg.append(
            f'<line x1="{x:.1f}" y1="{y_top:.1f}" x2="{x:.1f}" y2="{y_bot:.1f}" '
            f'stroke="{eb_col}" stroke-width="1.3" opacity="0.65"/>'
        )
        # Main dot
        if is_acc:
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="var(--good)" stroke="var(--card)" stroke-width="1.8">'
                f'<title>{html.escape(e["version"])}: {val:+.3f} ± {se:.3f} vs ResNet</title></circle>'
            )
            svg.append(
                f'<text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" fill="var(--good)" '
                f'font-size="10.5" font-weight="700" font-family="monospace">{val:+.3f}</text>'
            )
        else:
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="var(--card)" stroke="var(--muted)" stroke-width="1.8">'
                f'<title>{html.escape(e["version"])} (rejected): {val:+.3f} ± {se:.3f}</title></circle>'
            )

        # Direct H2H vs v0.0 dot
        if e.get("dev100_vs_v0"):
            hv = e["dev100_vs_v0"]["overall_unit_adp"]
            hy = sy(hv)
            hcol = "var(--accent)" if is_acc else "var(--muted)"
            svg.append(
                f'<circle cx="{x:.1f}" cy="{hy:.1f}" r="4.2" fill="{hcol}" stroke="var(--card)" stroke-width="1.4">'
                f'<title>{html.escape(e["version"])} vs v0.0: {hv:+.3f}</title></circle>'
            )
        elif status == "baseline":
            svg.append(
                f'<circle cx="{x:.1f}" cy="{sy(0.0):.1f}" r="4.0" fill="var(--accent)" stroke="var(--card)" stroke-width="1.4"/>'
            )

        # Held-out test200 diamond
        if e.get("test200_vs_resnet"):
            tv = e["test200_vs_resnet"]["overall_unit_adp"]
            ty = sy(tv)
            svg.append(
                f'<polygon points="{x:.1f},{ty-6:.1f} {x+6:.1f},{ty:.1f} {x:.1f},{ty+6:.1f} {x-6:.1f},{ty:.1f}" '
                f'fill="var(--purple)" stroke="var(--card)" stroke-width="1.3">'
                f'<title>{html.escape(e["version"])} test200: {tv:+.3f}</title></polygon>'
            )

        # X-axis label
        lbl = e["version"]
        lbl_fs = "9.5" if len(pts) >= 12 else "10.5"
        svg.append(
            f'<text x="{x:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" '
            f'fill="{"var(--fg)" if is_acc else "var(--muted)"}" font-size="{lbl_fs}" '
            f'font-weight="{"700" if is_acc else "400"}" font-family="monospace">{html.escape(lbl)}</text>'
        )

    svg.append("</svg>")
    return "\n".join(svg)


def _build_autoresearch_section(ledger: dict[str, Any]) -> str:
    entries: list[dict[str, Any]] = ledger.get("experiments", [])
    accepted = [e for e in entries if e.get("status") in ("baseline", "accepted")]
    v0 = accepted[0] if accepted else None
    latest = accepted[-1] if accepted else None

    v0_adp = v0["dev100_vs_resnet"]["overall_unit_adp"] if (v0 and v0.get("dev100_vs_resnet")) else None
    v0_t200 = v0["test200_vs_resnet"]["overall_unit_adp"] if (v0 and v0.get("test200_vs_resnet")) else None
    cur_adp = latest["dev100_vs_resnet"]["overall_unit_adp"] if (latest and latest.get("dev100_vs_resnet")) else None
    cur_wp = latest["dev100_vs_resnet"]["overall_wp"] if (latest and latest.get("dev100_vs_resnet")) else None
    cur_t200_obj = latest.get("test200_vs_resnet") if latest else None
    cur_t200 = cur_t200_obj["overall_unit_adp"] if cur_t200_obj else None
    cur_t200_t = cur_t200_obj.get("paired_t") if cur_t200_obj else None
    cur_t200_pairs = cur_t200_obj.get("deal_pairs", "") if cur_t200_obj else ""
    cur_h2h = (
        latest["dev100_vs_v0"]["overall_unit_adp"]
        if (latest and latest.get("dev100_vs_v0"))
        else (0.0 if latest and latest.get("status") == "baseline" else None)
    )
    cur_eg_obj = latest.get("endgame100_vs_resnet") if latest else None
    cur_eg = cur_eg_obj["overall_unit_adp"] if cur_eg_obj else None
    cur_eg_pairs = cur_eg_obj.get("deal_pairs", "") if cur_eg_obj else ""
    cur_ver = latest["version"] if latest else "v0.0"

    svg_zh = _build_curve_svg(entries, "zh")
    svg_en = _build_curve_svg(entries, "en")

    # Build version table rows
    rows_zh: list[str] = []
    rows_en: list[str] = []
    detail_rows_zh: list[str] = []
    detail_rows_en: list[str] = []

    for e in entries:
        ver = html.escape(e["version"])
        tag = html.escape(e.get("git_tag", "—"))
        st = e.get("status", "rejected")
        if st == "baseline":
            pill_zh = '<span class="pill accent">基线</span>'
            pill_en = '<span class="pill accent">Baseline</span>'
        elif st == "accepted":
            pill_zh = '<span class="pill good">采纳</span>'
            pill_en = '<span class="pill good">Accepted</span>'
        else:
            pill_zh = '<span class="pill warn">回退</span>'
            pill_en = '<span class="pill warn">Rejected</span>'

        d = e.get("dev100_vs_resnet") or {}
        h = e.get("dev100_vs_v0") or {}
        eg = e.get("endgame100_vs_resnet") or {}
        t200 = e.get("test200_vs_resnet") or {}
        play_same = bool(e.get("card_play_unchanged"))
        same_zh = "<br><small style='color:var(--muted)'>出牌沿用上版</small>" if play_same else ""
        same_en = "<br><small style='color:var(--muted)'>play unchanged</small>" if play_same else ""

        d_str_zh = (
            f'<strong>{_fmt_signed(d.get("overall_unit_adp"))}</strong> ({_fmt_pct(d.get("overall_wp"))}, t={d.get("paired_t", 0):+.2f}){same_zh}'
            if d else "—"
        )
        d_str_en = (
            f'<strong>{_fmt_signed(d.get("overall_unit_adp"))}</strong> ({_fmt_pct(d.get("overall_wp"))}, t={d.get("paired_t", 0):+.2f}){same_en}'
            if d else "—"
        )
        h_str = (
            "0.000 (ref)"
            if st == "baseline" and not h
            else (f'<strong>{_fmt_signed(h.get("overall_unit_adp"))}</strong> ({_fmt_pct(h.get("overall_wp"))})' if h else "—")
        )
        eg_str = (
            f'{_fmt_signed(eg.get("overall_unit_adp"))} ({_fmt_pct(eg.get("overall_wp"))})'
            if eg else "—"
        )
        t_str = (
            f'<strong>{_fmt_signed(t200.get("overall_unit_adp"))}</strong> ({_fmt_pct(t200.get("overall_wp"))})'
            if t200 else "—"
        )

        title_zh = html.escape(e.get("title_zh", e["version"]))
        title_en = html.escape(e.get("title_en", e["version"]))
        note_zh = html.escape(e.get("summary_zh", ""))
        note_en = html.escape(e.get("summary_en", ""))

        rows_zh.append(
            f"<tr>"
            f"<td><code>{ver}</code><br><small style='color:var(--muted)'>{tag}</small></td>"
            f"<td>{pill_zh}</td>"
            f"<td><strong>{title_zh}</strong><br><span style='color:var(--muted);font-size:0.84rem'>{note_zh}</span></td>"
            f"<td class='num'>{d_str_zh}</td>"
            f"<td class='num'>{h_str}</td>"
            f"<td class='num'>{eg_str}</td>"
            f"<td class='num'>{t_str}</td>"
            f"</tr>"
        )
        rows_en.append(
            f"<tr>"
            f"<td><code>{ver}</code><br><small style='color:var(--muted)'>{tag}</small></td>"
            f"<td>{pill_en}</td>"
            f"<td><strong>{title_en}</strong><br><span style='color:var(--muted);font-size:0.84rem'>{note_en}</span></td>"
            f"<td class='num'>{d_str_en}</td>"
            f"<td class='num'>{h_str}</td>"
            f"<td class='num'>{eg_str}</td>"
            f"<td class='num'>{t_str}</td>"
            f"</tr>"
        )

        tel = d.get("telemetry") or {}
        if tel:
            row_det = (
                f"<tr><td><code>{ver}</code></td>"
                f"<td class='num'>{tel.get('avg_pimc_worlds', '—')}</td>"
                f"<td class='num'>{tel.get('mean_pimc_ms', '—')} ms</td>"
                f"<td class='num'>{_fmt_pct(tel.get('override_rate'))}</td>"
                f"<td class='num'>{tel.get('endgame_exact_turns', '—')}</td>"
                f"<td class='num'>{tel.get('avg_endgame_worlds', '—')}</td>"
                f"<td class='num'>{d.get('deal_pairs', '—')}</td></tr>"
            )
            detail_rows_zh.append(row_det)
            detail_rows_en.append(row_det)

    updated_at = html.escape(ledger.get("updated_at", ""))
    delta_vs_v0_str = (
        _fmt_signed(cur_adp - v0_adp) if (cur_adp is not None and v0_adp is not None) else "—"
    )

    # Optional Classic Bidding & Doubling (test500) highlight block
    bd_entries = [e for e in accepted if e.get("bid_double_test500")]
    bd_block = ""
    if bd_entries:
        bd_e = bd_entries[-1]
        bd = bd_e["bid_double_test500"]
        bf = bd.get("fast") or {}
        bm = bd.get("mc05") or {}
        bf_d = bf.get("doubling") or {}
        bf_b = bf.get("bidding") or {}
        bm_d = bm.get("doubling") or {}
        bm_b = bm.get("bidding") or {}
        bd_ver = html.escape(bd_e["version"])
        bd_tag = html.escape(bd_e.get("git_tag", bd_ver))
        bd_desc_zh = html.escape(
            bd.get(
                "callout_zh",
                "在不改动出牌通道的前提下升级经典模式叫牌与加倍决策，地主、下家、上家三个角色全部胜出。",
            )
        )
        bd_desc_en = html.escape(
            bd.get(
                "callout_en",
                "Upgrades Classic-mode bidding and doubling while leaving card-play unchanged, winning all three roles.",
            )
        )
        bm_b_delta = bm_b.get("delta")
        bm_b_tag_zh = f"<strong>{_fmt_signed(bm_b_delta)}</strong> (t={bm_b.get('t', 0):+.2f})" if (bm_b_delta is not None and bm_b_delta > 0.02) else f"{_fmt_signed(bm_b_delta)} (t={bm_b.get('t', 0):+.2f}，持平)"
        bm_b_tag_en = f"<strong>{_fmt_signed(bm_b_delta)}</strong> (t={bm_b.get('t', 0):+.2f})" if (bm_b_delta is not None and bm_b_delta > 0.02) else f"{_fmt_signed(bm_b_delta)} (t={bm_b.get('t', 0):+.2f}, parity)"
        mc_vs_v0_note_zh = html.escape(bd.get("mc_double_note_zh", ""))
        mc_vs_v0_note_en = html.escape(bd.get("mc_double_note_en", ""))
        mc_sub_zh = f"<br><small style='color:var(--muted)'>{mc_vs_v0_note_zh}</small>" if mc_vs_v0_note_zh else ""
        mc_sub_en = f"<br><small style='color:var(--muted)'>{mc_vs_v0_note_en}</small>" if mc_vs_v0_note_en else ""
        bd_block = f"""
  <h3>
    <span class="lang-zh">经典模式叫地主与加倍评测（留出 test500 · {bd_ver}）</span>
    <span class="lang-en">Classic Bidding &amp; Doubling Benchmark (Held-Out test500 · {bd_ver})</span>
  </h3>
  <div class="callout">
    <span class="lang-zh">
      <b><code>{bd_tag}</code>：</b>{bd_desc_zh}
    </span>
    <span class="lang-en">
      <b><code>{bd_tag}</code>:</b> {bd_desc_en}
    </span>
  </div>
  <div class="table-wrap">
    <table class="lang-zh">
      <thead>
        <tr>
          <th>模式（留出 test500）</th>
          <th>加倍：新版 vs 对照</th>
          <th>加倍净增益（vs 对照 / vs 不加倍）</th>
          <th>三角色加倍分（地主 / 下家 / 上家）</th>
          <th>叫地主增益 vs v0</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>快速模式</strong>（budget=0s）</td>
          <td class="num"><strong>{_fmt_signed(bf_d.get("on_unit_adp"))}</strong> vs {_fmt_signed(bf_d.get("off_unit_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_d.get("delta_vs_off"))}</strong> (t={bf_d.get("t_vs_off", 0):+.2f}) / {_fmt_signed(bf_d.get("delta_vs_1x"))} (t={bf_d.get("t_vs_1x", 0):+.2f})</td>
          <td class="num">{_fmt_signed((bf_d.get("on_by_role_table_adp") or {}).get("landlord"))} / {_fmt_signed((bf_d.get("on_by_role_table_adp") or {}).get("landlord_down"))} / {_fmt_signed((bf_d.get("on_by_role_table_adp") or {}).get("landlord_up"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_b.get("delta"))}</strong> (t={bf_b.get("t", 0):+.2f})</td>
        </tr>
        <tr>
          <td><strong>搜索模式</strong>（budget=0.5s）</td>
          <td class="num"><strong>{_fmt_signed(bm_d.get("on_unit_adp"))}</strong> vs {_fmt_signed(bm_d.get("off_unit_adp"))}{mc_sub_zh}</td>
          <td class="num"><strong>{_fmt_signed(bm_d.get("delta_vs_off"))}</strong> (t={bm_d.get("t_vs_off", 0):+.2f}) / {_fmt_signed(bm_d.get("delta_vs_1x"))} (t={bm_d.get("t_vs_1x", 0):+.2f})</td>
          <td class="num">{_fmt_signed((bm_d.get("on_by_role_table_adp") or {}).get("landlord"))} / {_fmt_signed((bm_d.get("on_by_role_table_adp") or {}).get("landlord_down"))} / {_fmt_signed((bm_d.get("on_by_role_table_adp") or {}).get("landlord_up"))}</td>
          <td class="num">{bm_b_tag_zh}</td>
        </tr>
      </tbody>
    </table>
    <table class="lang-en">
      <thead>
        <tr>
          <th>Mode (Locked test500)</th>
          <th>Doubling: New vs Baseline</th>
          <th>Doubling Gain (vs Base / vs 1x)</th>
          <th>Role Table ADP (LL / Down / Up)</th>
          <th>Bidding Delta vs v0</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Fast Mode</strong> (budget=0s)</td>
          <td class="num"><strong>{_fmt_signed(bf_d.get("on_unit_adp"))}</strong> vs {_fmt_signed(bf_d.get("off_unit_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_d.get("delta_vs_off"))}</strong> (t={bf_d.get("t_vs_off", 0):+.2f}) / {_fmt_signed(bf_d.get("delta_vs_1x"))} (t={bf_d.get("t_vs_1x", 0):+.2f})</td>
          <td class="num">{_fmt_signed((bf_d.get("on_by_role_table_adp") or {}).get("landlord"))} / {_fmt_signed((bf_d.get("on_by_role_table_adp") or {}).get("landlord_down"))} / {_fmt_signed((bf_d.get("on_by_role_table_adp") or {}).get("landlord_up"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_b.get("delta"))}</strong> (t={bf_b.get("t", 0):+.2f})</td>
        </tr>
        <tr>
          <td><strong>MC Search</strong> (budget=0.5s)</td>
          <td class="num"><strong>{_fmt_signed(bm_d.get("on_unit_adp"))}</strong> vs {_fmt_signed(bm_d.get("off_unit_adp"))}{mc_sub_en}</td>
          <td class="num"><strong>{_fmt_signed(bm_d.get("delta_vs_off"))}</strong> (t={bm_d.get("t_vs_off", 0):+.2f}) / {_fmt_signed(bm_d.get("delta_vs_1x"))} (t={bm_d.get("t_vs_1x", 0):+.2f})</td>
          <td class="num">{_fmt_signed((bm_d.get("on_by_role_table_adp") or {}).get("landlord"))} / {_fmt_signed((bm_d.get("on_by_role_table_adp") or {}).get("landlord_down"))} / {_fmt_signed((bm_d.get("on_by_role_table_adp") or {}).get("landlord_up"))}</td>
          <td class="num">{bm_b_tag_en}</td>
        </tr>
      </tbody>
    </table>
  </div>
"""

    delta_t200_str = (
        _fmt_signed(cur_t200 - v0_t200) if (cur_t200 is not None and v0_t200 is not None) else "—"
    )
    t200_t_str = f"t={cur_t200_t:+.2f}" if cur_t200_t is not None else ""

    return f"""
  <!-- SECTION 9: AUTO-RESEARCH EVOLUTION -->
  <h2 id="autoresearch">
    <span class="lang-zh">9. Auto-Research 自动研究与版本演进曲线</span>
    <span class="lang-en">9. Auto-Research Evolution &amp; Improvement Curve</span>
  </h2>

  <div class="callout good">
    <span class="lang-zh">
      <b>版本控制与零退化评测纪律：</b>原始算法（commit <code>63b12a6</code>）完整冻结在 <code>v0.0-baseline</code> 标签与代码包 <code>doudizhu_ai/v0_baseline/</code> 中，永不改动。所有自动研究版本在独立分支 <code>auto-research</code> 上按版本打 tag，并在锁定的 <b>dev100（100 副牌 200 局对称）</b>、<b>endgame100（100 题残局 200 局）</b> 和留出验证集 <b>test200（200 副牌 400 局）</b> 上同时对战原版 <code>DouZero_ResNet</code> 与冻结版 <code>v0.0</code>。最近更新：{updated_at}。
    </span>
    <span class="lang-en">
      <b>Version Control &amp; Zero-Regression Discipline:</b> The original algorithm (commit <code>63b12a6</code>) is permanently frozen under git tag <code>v0.0-baseline</code> and package <code>doudizhu_ai/v0_baseline/</code>. Every auto-research iteration is version-tagged on branch <code>auto-research</code> and evaluated on locked symmetric suites — <b>dev100 (200 games)</b>, <b>endgame100 (200 endgame continuations)</b>, and held-out <b>test200 (400 games)</b> — against both raw <code>DouZero_ResNet</code> and frozen <code>v0.0</code>. Last updated: {updated_at}.
    </span>
  </div>

  <section class="kpi-grid" aria-label="Auto-Research KPIs">
    <div class="kpi good">
      <div class="val">{_fmt_signed(cur_t200 if cur_t200 is not None else cur_adp)}</div>
      <div class="lbl"><span class="lang-zh">留出 test200 ({html.escape(cur_ver)}) Unit ADP</span><span class="lang-en">Held-Out test200 ({html.escape(cur_ver)})</span></div>
      <div class="sub"><span class="lang-zh">400 局 vs 原版 ResNet（{html.escape(t200_t_str)}，{html.escape(cur_t200_pairs)}，较 v0.0 {delta_t200_str}）</span><span class="lang-en">400g vs Raw ResNet ({html.escape(t200_t_str)}, {html.escape(cur_t200_pairs)}, {delta_t200_str} vs v0.0)</span></div>
    </div>
    <div class="kpi">
      <div class="val">{_fmt_signed(cur_adp)}</div>
      <div class="lbl"><span class="lang-zh">dev100 vs 原版 ResNet</span><span class="lang-en">dev100 vs Raw ResNet</span></div>
      <div class="sub"><span class="lang-zh">胜率 {_fmt_pct(cur_wp)}（较 v0.0 {delta_vs_v0_str}；直面 v0.0 {_fmt_signed(cur_h2h)}）</span><span class="lang-en">WP {_fmt_pct(cur_wp)} ({delta_vs_v0_str} vs v0.0; H2H {_fmt_signed(cur_h2h)})</span></div>
    </div>
    <div class="kpi purple">
      <div class="val">{_fmt_signed(cur_eg)}</div>
      <div class="lbl"><span class="lang-zh">残局 100 题 Unit ADP</span><span class="lang-en">Endgame-100 Unit ADP</span></div>
      <div class="sub"><span class="lang-zh">0.5s 残局算杀 vs 原版 ResNet（{html.escape(cur_eg_pairs)}）</span><span class="lang-en">0.5s exact endgame vs Raw ResNet ({html.escape(cur_eg_pairs)})</span></div>
    </div>
    <div class="kpi warn">
      <div class="val">{len(accepted)} / {len(entries)}</div>
      <div class="lbl"><span class="lang-zh">采纳版本 / 总实验数</span><span class="lang-en">Accepted / Total Runs</span></div>
      <div class="sub"><span class="lang-zh">所有探索均留档，仅统计显著增益合入主线</span><span class="lang-en">Every trial logged; only verified gains promoted</span></div>
    </div>
  </section>

  <div class="figure">
    <div class="lang-zh">{svg_zh}</div>
    <div class="lang-en">{svg_en}</div>
    <div class="figcaption">
      <span class="lang-zh">图 8：自动研究演进曲线。单核固定 1.0s 思考预算下的 200 局对称评测（Unit ADP，正值代表击败原版 ResNet 或击败冻结版 v0.0），紫色菱形为未参与调参的 400 局留出测试集结果。</span>
      <span class="lang-en">Figure 8: Auto-research progression curve at fixed single-core 1.0s/move budget on 200 symmetric games (Unit ADP; positive beats Raw ResNet or frozen v0.0). Purple diamonds mark untouched 400-game held-out test200 checkpoints.</span>
    </div>
  </div>
{bd_block}
  <h3>
    <span class="lang-zh">版本迭代记录（含未采纳探索）</span>
    <span class="lang-en">Version Ledger (Including Rejected Explorations)</span>
  </h3>
  <div class="table-wrap">
    <table class="lang-zh">
      <thead>
        <tr>
          <th>版本 / Tag</th>
          <th>状态</th>
          <th>核心改动与结论</th>
          <th>dev100 vs ResNet</th>
          <th>直面 v0.0</th>
          <th>残局 100 题</th>
          <th>留出 test200</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_zh)}</tbody>
    </table>
    <table class="lang-en">
      <thead>
        <tr>
          <th>Version / Tag</th>
          <th>Status</th>
          <th>Core Change &amp; Takeaway</th>
          <th>dev100 vs ResNet</th>
          <th>H2H vs v0.0</th>
          <th>Endgame-100</th>
          <th>Held-Out test200</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_en)}</tbody>
    </table>
  </div>

  <details style="margin: 14px 0 24px; border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; background: var(--subtle);">
    <summary style="cursor:pointer; font-weight:600; font-size:0.92rem;">
      <span class="lang-zh">展开详细搜索遥测（PIMC 世界数、耗时、推翻直觉率、副牌战绩）</span>
      <span class="lang-en">Show Detailed Search Telemetry (PIMC Worlds, Latency, Override Rate, Deal Pairs)</span>
    </summary>
    <div class="table-wrap" style="margin:12px 0 4px;">
      <table class="lang-zh">
        <thead>
          <tr>
            <th>版本</th>
            <th>平均 PIMC 世界数</th>
            <th>PIMC 平均耗时</th>
            <th>推翻直觉率</th>
            <th>残局精确步数</th>
            <th>平均残局世界数</th>
            <th>副牌战绩 (2-0/1-1/0-2)</th>
          </tr>
        </thead>
        <tbody>{"".join(detail_rows_zh)}</tbody>
      </table>
      <table class="lang-en">
        <thead>
          <tr>
            <th>Version</th>
            <th>Avg PIMC Worlds</th>
            <th>Mean PIMC ms</th>
            <th>Override Rate</th>
            <th>Endgame Turns</th>
            <th>Avg EG Worlds</th>
            <th>Deal Pairs (2-0/1-1/0-2)</th>
          </tr>
        </thead>
        <tbody>{"".join(detail_rows_en)}</tbody>
      </table>
    </div>
  </details>
"""


# English summary block for Sections 1-8 so EN mode is genuinely complete & readable
_EN_SECTIONS_1_TO_8 = """
  <section class="tldr lang-en">
    <p><strong>Core Thesis:</strong> The strongest open-source Dou Dizhu neural model (<code>DouZero_ResNet</code>) only has a <strong>5 ms intuition</strong> — giving it 10 seconds does not make it stronger. <code>doudizhu-ai</code> chains <strong>ResNet prior</strong>, <strong>constraint-filtered belief sampling</strong>, <strong>multi-core lockstep batched PIMC rollouts</strong>, and a <strong>C++17 exact Alpha-Beta endgame solver</strong> into one CPU-native test-time search pipeline that turns 1–10s of thinking time into real win-rate gains.</p>
  </section>

  <section class="kpi-grid lang-en" aria-label="Architecture Highlights">
    <div class="kpi good">
      <div class="val">+0.175</div>
      <div class="lbl">Original 20-Deal Gain</div>
      <div class="sub">Initial v0.0 1s search vs Raw ResNet (40 symmetric games, 0 deal losses)</div>
    </div>
    <div class="kpi">
      <div class="val">7–12×</div>
      <div class="lbl">Batched Rollout Speedup</div>
      <div class="sub">Lockstep inference + C++ batch move generation (265–478 worlds/s on 4 workers)</div>
    </div>
    <div class="kpi purple">
      <div class="val">≤ 22 cards</div>
      <div class="lbl">C++ Exact Endgame Line</div>
      <div class="sub">Triggers Alpha-Beta exact solve when total ≤ 22 or any player ≤ 5 &amp; total ≤ 28</div>
    </div>
    <div class="kpi warn">
      <div class="val">67 MB</div>
      <div class="lbl">Self-Contained Weights</div>
      <div class="sub">Bundled ResNet + ADP + SL weights, pure CPU portable across Linux &amp; macOS</div>
    </div>
  </section>

  <div class="lang-en">
    <h2 id="en-overview">1–7. System Architecture Overview</h2>
    <p>The baseline engine (<code>v0.0-baseline</code>, commit <code>63b12a6</code>) routes every move through four channels: <strong>(1)</strong> instant <code>forced_single_legal</code> (&lt;0.2 ms), <strong>(2)</strong> <code>base_resnet</code> (~5 ms) when budget ≤ 0.05s or top-1 leads top-2 by &gt; 0.075, <strong>(3)</strong> multi-threaded C++17 <code>endgame_exact</code> Alpha-Beta with 2-way Zobrist transposition table when ≤ 22 cards remain, and <strong>(4)</strong> midgame <code>pimc_rollout</code> using lockstep-batched hybrid ResNet+ADP playouts with Common Random Numbers (CRN) and 4 statistical anti-regression guards (<code>M ≥ 24</code>, <code>ADP_i &gt; ADP_0</code>, <code>WP_i ≥ WP_0</code>, Bayesian shrunk <code>LCB &gt; 0</code> with <code>prior_n = 18</code>).</p>

    <div class="grid-2">
      <div class="card">
        <h3>Three Pretrained Networks</h3>
        <ul>
          <li><code>DouZero_ResNet</code> (~5 ms, GEMM-fused): Top-K pruning, win-rate prior, and opening plies of hybrid rollouts.</li>
          <li><code>DouZero-ADP</code> (&lt;1 ms, state-reused): Fast LSTM+MLP policy finishing batched midgame rollouts.</li>
          <li><code>SLModel (Net2)</code> (&lt;1 ms): 17-card bidding prior and opponent model for Classic/Score bidding.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Belief Sampling &amp; Endgame</h3>
        <ul>
          <li><strong>Hard constraints:</strong> Exact 54-card deck subtraction + 100% locked unplayed Landlord bottom cards.</li>
          <li><strong>Soft likelihood + SIR:</strong> Opponent pass &amp; bid-strength log-weights with deadlock-free Systematic Importance Resampling.</li>
          <li><strong>C++17 Exact Solver:</strong> GIL-free per-thread Alpha-Beta with exact bomb &amp; spring scoring and automatic PIMC fallback on timeouts.</li>
        </ul>
      </div>
    </div>

    <h3 id="en-roadmap">8. Roadmap: Four Trainable Neural Upgrades (Self-Play Only)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Priority</th><th>Module</th><th>Training Paradigm</th><th>Core Gain</th></tr>
        </thead>
        <tbody>
          <tr><td><span class="pill good">1 · Top</span></td><td><strong>Belief Network</strong></td><td>Supervised Cross-Entropy on God-view self-play</td><td>Learns nuanced hand distributions from full play/pass history, boosting both PIMC and C++ Endgame</td></tr>
          <tr><td><span class="pill accent">2 · High ROI</span></td><td><strong>Classic Bid/Double Net</strong></td><td>Supervised regression on Classic terminal ADP</td><td>Captures call/rob, bombs, spring, and 1x/2x/4x doubling missed by legacy SLModel</td></tr>
          <tr><td><span class="pill accent">3 · Practical</span></td><td><strong>Distilled Rollout Student</strong></td><td>Knowledge distillation from ResNet teacher</td><td>Near-ResNet rollout quality at &lt;1 ms batched speed, replacing weak DouZero-ADP</td></tr>
          <tr><td><span class="pill warn">4 · Highest Ceiling</span></td><td><strong>Search-Distilled ResNet</strong></td><td>SFT / RL from stronger search trajectories</td><td>Raises the neural prior ceiling and aligns play with Classic bomb/spring scoring</td></tr>
        </tbody>
      </table>
    </div>
    <p style="color:var(--muted);font-size:0.88rem;">Tip: Switch to <strong>中文</strong> in the top bar to view the full original Chinese deep-dive diagrams and interactive router simulator for Sections 1–8.</p>
  </div>
"""


def render(ledger_path: Path, out_path: Path) -> None:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    template_path = BASE_HTML_PATH if BASE_HTML_PATH.exists() else ORIG_HTML_PATH
    orig = template_path.read_text(encoding="utf-8")

    # 1. Inject language pre-paint script and bilingual CSS right before </style>
    lang_init = """<script>
(function () {
  try {
    var lang = localStorage.getItem("ddz_report_lang");
    if (lang === "en" || lang === "zh") {
      document.documentElement.setAttribute("data-lang", lang);
    } else {
      document.documentElement.setAttribute("data-lang", "zh");
    }
  } catch (e) {
    document.documentElement.setAttribute("data-lang", "zh");
  }
})();
</script>
"""
    lang_css = """
  /* Bilingual toggle */
  :root[data-lang="en"] .lang-zh { display: none !important; }
  :root:not([data-lang="en"]) .lang-en { display: none !important; }
  .top-actions { display: flex; gap: 8px; flex-shrink: 0; align-items: center; }
  .lang-btn {
    border: 1px solid var(--border);
    background: var(--subtle);
    color: var(--fg);
    border-radius: 7px;
    padding: 6px 11px;
    font: 600 0.82rem/1.2 inherit;
    cursor: pointer;
    white-space: nowrap;
  }
  .lang-btn:hover { border-color: var(--accent); color: var(--accent); }
"""

    html_out = orig.replace("<style>", lang_init + "<style>", 1)
    html_out = html_out.replace("</style>", lang_css + "\n</style>", 1)

    # 2. Upgrade header buttons to include EN | 中文 toggle + bilingual subtitle
    old_btn = '<button class="theme-btn" id="themeBtn" type="button" aria-label="切换明暗主题">切换明暗</button>'
    new_btns = (
        '<div class="top-actions">'
        '<button class="lang-btn" id="langBtn" type="button" aria-label="Switch language">EN | 中文</button>'
        '<button class="theme-btn" id="themeBtn" type="button" aria-label="Toggle theme">切换明暗</button>'
        '</div>'
    )
    html_out = html_out.replace(old_btn, new_btns, 1)

    html_out = html_out.replace(
        "<h1>doudizhu-ai 算法与系统技术报告</h1>",
        '<h1><span class="lang-zh">doudizhu-ai 算法与系统技术报告</span><span class="lang-en">doudizhu-ai Architecture &amp; Auto-Research Report</span></h1>',
        1,
    )
    html_out = html_out.replace(
        '<p class="subtitle">如何把开源斗地主直觉网络，改造成纯 CPU 可跑的「猜牌 + 批处理推演 + 残局算死」测试时搜索（Test-Time Search）引擎</p>',
        '<p class="subtitle"><span class="lang-zh">如何把开源斗地主直觉网络，改造成纯 CPU 可跑的「猜牌 + 批处理推演 + 残局算死」测试时搜索（Test-Time Search）引擎</span><span class="lang-en">Turning an open-source Dou Dizhu intuition network into a CPU-native Test-Time Search engine — and continuously improving it via versioned Auto-Research</span></p>',
        1,
    )
    html_out = html_out.replace(
        '<span>仓库：<a href="https://github.com/xingjian-zhang/doudizhu-ai-cli" target="_blank" rel="noopener">xingjian-zhang/doudizhu-ai-cli</a></span>',
        '<span><span class="lang-zh">仓库：</span><span class="lang-en">Repo: </span><a href="https://github.com/xingjian-zhang/doudizhu-ai-cli" target="_blank" rel="noopener">xingjian-zhang/doudizhu-ai-cli</a></span>',
        1,
    )
    html_out = html_out.replace(
        '<span>适用规则：经典斗地主（叫/抢 + 叫分 + 炸弹 + 春天 + 1x/2x/4x 加倍）</span>',
        '<span><span class="lang-zh">适用规则：经典斗地主（叫/抢 + 叫分 + 炸弹 + 春天 + 1x/2x/4x 加倍）</span><span class="lang-en">Rules: Classic Dou Dizhu (Call/Rob + Score + Bombs + Spring + 1x/2x/4x Doubling)</span></span>',
        1,
    )
    html_out = html_out.replace(
        '<span>运行环境：macOS (Apple Silicon / Intel) &amp; Linux 纯 CPU</span>',
        '<span><span class="lang-zh">运行环境：macOS (Apple Silicon / Intel) &amp; Linux 纯 CPU</span><span class="lang-en">Runtime: Pure CPU on macOS (Apple Silicon / Intel) &amp; Linux</span></span>',
        1,
    )

    # 3. Replace TOC with bilingual TOC (so EN mode has clean valid links)
    old_toc = """  <nav class="toc" aria-label="目录">
    <a href="#pipeline">1. 整体决策流水线</a>
    <a href="#models">2. 三个神经网络的分工</a>
    <a href="#belief">3. 猜牌机制（Belief）</a>
    <a href="#pimc">4. 中盘 PIMC 与防退化门禁</a>
    <a href="#batching">5. 7–12× 锁步批处理加速</a>
    <a href="#endgame">6. C++17 残局算死</a>
    <a href="#system">7. 叫加倍与双窗口工程架构</a>
    <a href="#training">8. 可继续训练的神经网络</a>
  </nav>"""
    new_toc = """  <nav class="toc lang-zh" aria-label="目录">
    <a href="#pipeline">1. 整体决策流水线</a>
    <a href="#models">2. 三个神经网络的分工</a>
    <a href="#belief">3. 猜牌机制（Belief）</a>
    <a href="#pimc">4. 中盘 PIMC 与防退化门禁</a>
    <a href="#batching">5. 7–12× 锁步批处理加速</a>
    <a href="#endgame">6. C++17 残局算死</a>
    <a href="#system">7. 叫加倍与双窗口工程架构</a>
    <a href="#training">8. 可继续训练的神经网络</a>
    <a href="#autoresearch" style="border-color:var(--good);color:var(--good);font-weight:600;">9. Auto-Research 演进曲线</a>
  </nav>
  <nav class="toc lang-en" aria-label="Table of Contents">
    <a href="#en-overview">1–7. Architecture Overview</a>
    <a href="#en-roadmap">8. Trainable Neural Nets</a>
    <a href="#autoresearch" style="border-color:var(--good);color:var(--good);font-weight:600;">9. Auto-Research Evolution Curve</a>
  </nav>"""
    assert old_toc in html_out, "Expected original TOC block not found in base template"
    html_out = html_out.replace(old_toc, new_toc, 1)

    # 4. Wrap original Sections 1-8 (from <section class="tldr"> to right before <footer>) in lang-zh and add EN summary + Section 9
    tldr_marker = '  <section class="tldr">'
    footer_marker = '  <footer>'
    idx_start = html_out.index(tldr_marker)
    idx_end = html_out.index(footer_marker)

    orig_body_1_8 = html_out[idx_start:idx_end]
    section_9 = _build_autoresearch_section(ledger)

    wrapped_body = (
        '  <div class="lang-zh">\n'
        + orig_body_1_8
        + '  </div>\n'
        + _EN_SECTIONS_1_TO_8
        + '\n'
        + section_9
        + '\n'
    )
    html_out = html_out[:idx_start] + wrapped_body + html_out[idx_end:]

    # 5. Update footer to note auto-research live tracking
    latest_acc = [e for e in ledger.get("experiments", []) if e.get("status") in ("baseline", "accepted")]
    latest_tag = html.escape(latest_acc[-1].get("git_tag", "v0.0-baseline") if latest_acc else "v0.0-baseline")
    html_out = html_out.replace(
        "<span>doudizhu-ai 技术报告 · 基于主分支 commit <code>63b12a6</code></span>",
        f'<span><span class="lang-zh">doudizhu-ai 技术报告 &amp; Auto-Research · 基线 <code>63b12a6</code> → 当前 <code>{latest_tag}</code></span>'
        f'<span class="lang-en">doudizhu-ai Report &amp; Auto-Research · Baseline <code>63b12a6</code> → Current <code>{latest_tag}</code></span></span>',
        1,
    )

    # 6. Inject bilingual theme label & language toggle JS handler
    old_update_btn = """  function updateBtn() {
    var t = currentTheme();
    btn.textContent = t === "dark" ? "切到浅色" : "切到深色";
  }"""
    new_update_btn = """  function currentLang() {
    return document.documentElement.getAttribute("data-lang") === "en" ? "en" : "zh";
  }
  function updateBtn() {
    var t = currentTheme();
    var l = currentLang();
    if (l === "en") {
      btn.textContent = t === "dark" ? "Light" : "Dark";
    } else {
      btn.textContent = t === "dark" ? "切到浅色" : "切到深色";
    }
  }"""
    assert old_update_btn in html_out, "Expected updateBtn block not found"
    html_out = html_out.replace(old_update_btn, new_update_btn, 1)

    lang_js = """
  // Language toggle (EN | 中文)
  var langBtn = document.getElementById("langBtn");
  function updateLangBtn() {
    var l = currentLang();
    langBtn.textContent = l === "en" ? "中文" : "EN";
    document.documentElement.lang = l === "en" ? "en" : "zh-CN";
    updateBtn();
  }
  langBtn.addEventListener("click", function () {
    var next = currentLang() === "en" ? "zh" : "en";
    document.documentElement.setAttribute("data-lang", next);
    try { localStorage.setItem("ddz_report_lang", next); } catch (e) {}
    updateLangBtn();
  });
  updateLangBtn();
"""
    anchor_js = "  });\n  updateBtn();\n"
    assert anchor_js in html_out, "Expected theme toggle init block not found"
    html_out = html_out.replace(anchor_js, anchor_js + lang_js, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_out, encoding="utf-8")
    print(f"Rendered artifact to {out_path} ({len(html_out):,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", default=str(REPO_ROOT / "research" / "ledger.json"))
    parser.add_argument("--out", default="/tmp/doudizhu-ai-architecture.html")
    args = parser.parse_args()
    render(Path(args.ledger), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
