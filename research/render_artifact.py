#!/usr/bin/env python3
"""Render the self-contained bilingual doudizhu-ai-architecture HTML artifact
with a clear, jargon-free Auto-Research Evolution section (Section 9) and
polished Chinese + English architecture guides (Sections 1-8).

Reads `research/ledger.json` and writes the standalone HTML to `--out`.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import html
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fmt_signed(v: float | None, digits: int = 3) -> str:
    if v is None:
        return "—"
    q = Decimal(10) ** (-digits)
    d = Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal(0).quantize(q)
    sign = "+" if d >= 0 else ""
    return f"{sign}{d}"


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{100.0 * v:.1f}%"


def _fmt_int(v: float | int | None) -> str:
    if v is None:
        return "—"
    return f"{round(float(v))}"


def _fmt_pairs_zh(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    w = d.get("sweeps_2_0")
    s = d.get("splits_1_1")
    l = d.get("losses_0_2")
    if w is None or s is None or l is None:
        return html.escape(str(d.get("deal_pairs", "—")))
    return f"{w} 胜 / {s} 平 / {l} 负"


def _fmt_pairs_en(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    w = d.get("sweeps_2_0")
    s = d.get("splits_1_1")
    l = d.get("losses_0_2")
    if w is None or s is None or l is None:
        return html.escape(str(d.get("deal_pairs", "—")))
    return f"{w}W / {s}D / {l}L"


# Curated plain-language copy for every version (zero opaque internal experiment codes).
# Ledger entries may also supply `plain_copy` overrides (short_label_zh/en, stage_zh/en,
# pain_zh/en, fix_zh/en, gain_zh/en, lesson_zh/en) for future versions.
PLAIN_COPY: dict[str, dict[str, str]] = {
    "v0.0": {
        "short_label_zh": "原始版",
        "short_label_en": "Baseline",
        "stage_zh": "初版基线",
        "stage_en": "Initial Baseline",
        "pain_zh": "大样本实测下几乎打平原版直觉模型；手工猜牌偏差大，且残局算到 24 个世界就提前停表。",
        "pain_en": "Broke even against raw ResNet at scale; rule-based card reading was noisy and endgame stopped early at 24 worlds.",
        "fix_zh": "冻结原始搜索架构作为零退化起点，建立公平对称的回归测试集。",
        "fix_en": "Froze the original search engine as a zero-regression baseline with locked symmetric regression benchmarks.",
        "gain_zh": "400 局回归测试 -0.005（胜率 49.5%），每秒推演 42 个世界",
        "gain_en": "-0.005 Unit ADP (49.5% WP) on 400-game regression test; 42 worlds/s",
    },
    "v1.0": {
        "short_label_zh": "神经猜牌",
        "short_label_en": "Neural Belief",
        "stage_zh": "神经网络猜牌",
        "stage_en": "Neural Card Reading",
        "pain_zh": "手工规则只能捕捉明显大牌“不要”，无法从完整出牌节奏里推理对手隐蔽牌型。",
        "pain_en": "Hand-crafted pass rules missed subtle tempo and shape clues hidden in play history.",
        "fix_zh": "用 14.4 万局自博弈训练轻量级猜牌网络（1.8 MB，0.4 ms），改用精确动态规划采样，100% 满足底牌与张数硬约束。",
        "fix_en": "Trained a 1.8 MB neural belief model (0.4 ms CPU) on 144k self-play games with exact constraint-preserving DP sampling.",
        "gain_zh": "回归测试跃升至 +0.138（胜率 53.8%），直接击败 v0.0（+0.130）",
        "gain_en": "Jumped to +0.138 Unit ADP (53.8% WP); beat v0.0 directly (+0.130)",
    },
    "v1.1-ar": {
        "stage_zh": "自回归猜牌初版",
        "stage_en": "Early Autoregressive Belief",
        "pain_zh": "尝试在旧数据上直接改用逐点数自回归采样。",
        "pain_en": "First attempt at rank-by-rank autoregressive sampling on legacy mixed data.",
        "fix_zh": "仅更换采样头，但训练数据中低水平对局占比高，且缺少局势紧迫度特征。",
        "fix_en": "Changed the sampling head without scaling high-skill data or adding game-urgency features.",
        "gain_zh": "未采纳（全盘表现落后于 v1.0）",
        "gain_en": "Rejected (trailed v1.0 in full-game play)",
        "lesson_zh": "单改网络输出头不够，猜牌模型必须用高质量对局数据训练，并明确感知牌局紧迫程度。",
        "lesson_en": "Changing the output head alone is not enough; belief nets need high-skill games and explicit urgency cues.",
    },
    "v2.0": {
        "short_label_zh": "叫牌加倍",
        "short_label_en": "Bid & Double",
        "stage_zh": "经典叫牌与加倍",
        "stage_en": "Classic Bidding & Doubling",
        "pain_zh": "旧版起手评估网络只看粗略胜率，不懂经典模式的连抢地主、炸弹翻倍、春天与 1×/2×/4× 加倍。",
        "pain_en": "Legacy hand evaluator ignored Classic-mode call/rob chains, bombs, spring bonuses, and 1x/2x/4x doubling.",
        "fix_zh": "基于 46 万局经典模式终局分，训练轻量级 17 张叫牌网络与 20 张加倍网络（合计不到 1 MB）。",
        "fix_en": "Trained compact 17-card bidding and 20-card doubling nets (<1 MB total) directly on 464k Classic terminal scores.",
        "gain_zh": "快速加倍净增 +0.424，思考加倍净增 +0.159（出牌通道沿用 v1.0）",
        "gain_en": "+0.424 fast doubling and +0.159 search doubling (card play unchanged)",
    },
    "v2.1-dp": {
        "stage_zh": "独立边际猜牌扩容",
        "stage_en": "Scaled Independent-Marginal Belief",
        "pain_zh": "验证把数据扩到 564 万步后，不建点数间关联的独立边际采样是否足够。",
        "pain_en": "Tested whether independent per-rank marginals with DP could match joint modeling at 5.64M states.",
        "fix_zh": "在相同 564 万高水平样本上做对照实验。",
        "fix_en": "Trained on the exact same 5.64M high-skill states as a controlled ablation.",
        "gain_zh": "未采纳（离线猜牌与实战均落后于自回归版本）",
        "gain_en": "Rejected (trailed autoregressive joint belief offline and in play)",
        "lesson_zh": "斗地主牌型高度相关（如顺子、炸弹、王炸），逐点数联合建模明显优于各点数独立预测。",
        "lesson_en": "Hands have strong cross-rank correlations (straights, bombs, rockets); joint autoregressive modeling clearly wins.",
    },
    "v2.1": {
        "short_label_zh": "自回归猜牌",
        "short_label_en": "AR Belief",
        "stage_zh": "自回归联合猜牌",
        "stage_en": "Autoregressive Joint Belief",
        "pain_zh": "各点数独立预测难以表达“对手有连牌或炸弹”的牌型关联。",
        "pain_en": "Independent per-rank probabilities could not capture coupled card patterns like straights or rockets.",
        "fix_zh": "在 564 万高水平对局样本上训练带点数卷积与紧迫度特征的自回归猜牌模型。",
        "fix_en": "Trained an autoregressive belief model with rank convolutions and urgency cues on 5.64M high-skill states.",
        "gain_zh": "残局表现提升 4.3 倍，400 副牌对战原版零双败局",
        "gain_en": "4.3x endgame score gain; zero 0-2 deal losses across 400 deals vs ResNet",
    },
    "v2.2-stu": {
        "stage_zh": "纯胜率蒸馏推演学生",
        "stage_en": "Pure-ResNet Rollout Student",
        "pain_zh": "尝试只用原版 ResNet 作为唯一老师来蒸馏快速推演网络。",
        "pain_en": "Tried distilling a fast rollout network solely from the raw ResNet teacher.",
        "fix_zh": "推演速度比旧网络快近 2 倍，但单老师只关注“输赢”而不懂经典模式炸弹翻倍分。",
        "fix_en": "Nearly 2x faster than legacy ADP, but the single teacher optimized win rate rather than Classic bomb multipliers.",
        "gain_zh": "未采纳（接入全盘搜索后表现不及主线）",
        "gain_en": "Rejected (weaker end-to-end Classic score inside full search)",
        "lesson_zh": "目标函数必须与真实计分规则一致——直接催生了兼顾胜率与炸弹翻倍的双老师蒸馏方案。",
        "lesson_en": "Rollout policies must align with Classic scoring — directly motivating the Dual-Teacher distillation design.",
    },
    "v2.2": {
        "short_label_zh": "双老师学生",
        "short_label_en": "Dual Student",
        "stage_zh": "双老师推演学生 + 地主残局微调",
        "stage_en": "Dual-Teacher Student & Landlord SFT",
        "pain_zh": "中盘推演后半段依赖较弱的旧版快速网络，既慢又容易下臭棋带偏搜索结论。",
        "pain_en": "Midgame rollout tails relied on weak, slower legacy ADP, injecting noise into candidate evaluations.",
        "fix_zh": "同时向 ResNet（学赢牌）与经典终局分（学炸弹翻倍）蒸馏轻量学生网络，并对地主主网络做精确残局微调。",
        "fix_en": "Distilled a 2x faster rollout student from both ResNet and Classic bomb scores, plus exact-endgame Landlord SFT.",
        "gain_zh": "回归测试 +0.133（胜率 54.3%，17 胜 0 负），吞吐升至 58 世界/秒",
        "gain_en": "+0.133 Unit ADP (54.3% WP, 17W-0L) regression; throughput rose to 58 worlds/s",
    },
    "v2.3": {
        "short_label_zh": "C++残局v2",
        "short_label_en": "C++ EG v2",
        "stage_zh": "C++ 残局提速 11× 与角色区分搜索",
        "stage_en": "11x C++ Endgame & Role-Asymmetric Search",
        "pain_zh": "残局算杀偏慢，且把明牌残局直接塞进农民推演会导致两农民“互相透视”失真。",
        "pain_en": "Endgame solving was slow, and exact leaves during Farmer rollouts caused unrealistic Farmer 'telepathy'.",
        "fix_zh": "重写 C++17 残局核心提速 11 倍；仅在地主推演末端接入精确残局，农民保持纯神经推演；优化矩阵前向消除拷贝。",
        "fix_en": "Rewrote the C++17 solver for 11x speedup; enabled exact rollout leaves for Landlord only; removed inference copies.",
        "gain_zh": "回归测试跳升至 +0.168，残局耗时缩短 3 倍，吞吐达 74 世界/秒",
        "gain_en": "Regression jumped to +0.168; endgame latency cut ~3x; 74 worlds/s",
    },
    "v2.4": {
        "short_label_zh": "贝叶斯叫牌",
        "short_label_en": "Bayes Bid",
        "stage_zh": "贝叶斯搜索叫牌与学生加倍",
        "stage_en": "Bayesian MC Bidding & Student Doubling",
        "pain_zh": "思考叫地主时未按对手叫牌行为修正概率，容易过度抢地主；思考加倍仍用慢速旧网络。",
        "pain_en": "Search bidding ignored opponent auction signals and over-robbed; search doubling still used slow legacy rollouts.",
        "fix_zh": "把训练数据扩至 62.9 万局，加入贝叶斯似然加权叫牌模拟，并用双老师学生网络接管思考加倍。",
        "fix_en": "Scaled to 629k games, added Bayesian likelihood-weighted auction worlds, and upgraded search doubling to the Student net.",
        "gain_zh": "500 副牌叫/加倍 4 项全破纪录，快速加倍达 +1.022（出牌沿用 v2.3）",
        "gain_en": "All-time records in all 4 bid/double modes; +1.022 fast doubling (play unchanged)",
    },
    "v2.5": {
        "short_label_zh": "双轴Transformer",
        "short_label_en": "Dual-Axis TF",
        "stage_zh": "双轴注意力 Transformer 猜牌",
        "stage_en": "Dual-Axis Belief Transformer",
        "pain_zh": "普通卷积结构难以同时长距离关联“历史出牌时序”和“15 个点数之间的制约关系”。",
        "pain_en": "Plain convolutions struggled to link long-range play history with cross-rank card constraints simultaneously.",
        "fix_zh": "改用双轴注意力 Transformer（历史自注意力 + 点数交叉注意力）与高牌优先采样，体积反而缩小 23% 至 2.0 MB。",
        "fix_en": "Replaced the belief net with a 2.0 MB Dual-Axis Transformer (history + rank attention) and high-card-first sampling.",
        "gain_zh": "回归测试升至 +0.173，直面 v0.0 飙至 +0.305（12 胜 0 负）",
        "gain_en": "Regression rose to +0.173; beat v0.0 directly by +0.305 (12W-0L)",
    },
    "v2.6": {
        "short_label_zh": "搜索v3",
        "short_label_en": "Search v3",
        "stage_zh": "高分支预筛与分层残局共识",
        "stage_en": "High-Branching Pre-Filter & Stratified Endgame",
        "pain_zh": "手牌多、合法走法超过 8 种时，用大网络逐一评估浪费了大量 1 秒思考预算。",
        "pain_en": "Evaluating every legal move with ResNet on high-branching leads wasted precious 1-second search budget.",
        "fix_zh": "高分支局面先由学生网络初筛前 8 步，叠加共享状态加速、批量 C++ 残局求解与 48 世界分层早停。",
        "fix_en": "Pre-filtered >8-move leads to Top-8 via the Student net, added shared-state ResNet, batched C++ leaves, and 48-world stratified endgame.",
        "gain_zh": "回归测试破纪录 +0.190，吞吐大涨 42% 至 99 世界/秒",
        "gain_en": "New regression record +0.190; throughput surged +42% to 99 worlds/s",
    },
    "v2.7": {
        "short_label_zh": "600万学生",
        "short_label_en": "6M Student",
        "stage_zh": "600 万步升级推演学生网络",
        "stage_en": "6M-State Classic-ADP Student",
        "pain_zh": "推演学生网络数据规模有限，且引入高分支预筛后对学生网络选牌质量更敏感。",
        "pain_en": "Rollout student accuracy became an even stronger lever once it also drove high-branching Top-8 pre-filtering.",
        "fix_zh": "在不增加任何体积和延迟的前提下，把训练数据翻倍至 594 万步并做两阶段经典炸弹分重校准。",
        "fix_en": "Doubled training data to 5.94M states with 2-stage Classic bomb recalibration at identical 6.2 MB size and zero latency cost.",
        "gain_zh": "回归测试飙至 +0.218（胜率 55.8%，23 胜 0 负），地主首次突破 50% 胜率",
        "gain_en": "Record +0.218 regression (55.8% WP, 23W-0L); first >50% Landlord win rate",
    },
    "v2.8": {
        "short_label_zh": "搜索v4",
        "short_label_en": "Search v4",
        "stage_zh": "C++ 零拷贝编码与偏差保护地板",
        "stage_en": "C++ Zero-Copy Encoding & Bias Floor",
        "pain_zh": "推演特征拼接仍占大量 CPU 时间，且吞吐翻倍后容易把学生网络的微小偏差当成“铁证”。",
        "pain_en": "Python feature encoding bottlenecked throughput, and high sample counts risked over-trusting tiny student bias.",
        "fix_zh": "用位级一致的 C++ 零拷贝编码把推演提速 28%，引入三阶段淘汰、96 世界极近残局加量与偏差保护地板。",
        "fix_en": "Added bit-exact C++ zero-copy student encoders (+28% speed), 3-stage elimination, 96-world close endgames, and an epistemic bias floor.",
        "gain_zh": "吞吐达 125 世界/秒（初版 3 倍），1,200 局直面双种子击败 v2.7",
        "gain_en": "125 worlds/s (3.0x v0.0); beat v2.7 across both seeds in 1,200-game H2H",
    },
    "v2.10": {
        "short_label_zh": "深层猜牌",
        "short_label_en": "Deep Belief",
        "stage_zh": "更深的双轴 Transformer 猜牌（最终版）",
        "stage_en": "Deeper Dual-Axis Belief Transformer (Final)",
        "pain_zh": "猜牌网络仍有提升空间：对手过牌后猜中大小王的准确率只有七成左右，且训练数据混有较多低水平对局。",
        "pain_en": "Card reading still had headroom: joker guesses after a pass were only ~70% accurate, and training data included weaker games.",
        "fix_zh": "加深网络并用约 1,000 万步纯高水平对局分两阶段训练（仅 2.5 MB，耗时与上版持平）。",
        "fix_en": "Deepened the network and trained it in two stages on ~10M high-skill states (2.5 MB, same latency as before).",
        "gain_zh": "最终版：两个随机种子平均 +0.191（胜率 54.9%）；单项升级在 1,200 局直面 v2.8 净胜 +0.061",
        "gain_en": "Final: +0.191 averaged over two random seeds (54.9% WP); this upgrade alone beat v2.8 by +0.061 in 1,200 games",
    },
    "v2.9": {
        "short_label_zh": "搜索v5",
        "short_label_en": "Search v5",
        "stage_zh": "残局双重验证（防“透视”误判）",
        "stage_en": "Endgame Double-Check (Anti-Telepathy)",
        "pain_zh": "精确残局算杀默认三家牌全明，农民有时会据此走出“只有透视才成立”的妙手，现实里反而吃亏。",
        "pain_en": "Exact endgame solving assumes all hands are visible, so Farmers sometimes chose moves that only work with telepathy.",
        "fix_zh": "在两者意见分歧的少数残局里，用约 0.2 秒的不完全信息推演复核：农民否决“透视妙手”，地主则需两种算法一致才改招。",
        "fix_en": "On the few endgames where exact search disagrees with intuition, a ~0.2s imperfect-information check vetoes Farmer 'telepathy' moves and confirms Landlord overrides.",
        "gain_zh": "3,000 局直面 v2.8 五战全胜；400 局回归测试 +0.198（胜率 55.5%）",
        "gain_en": "Won 5 of 5 head-to-head runs (3,000 games) vs v2.8; +0.198 regression (55.5% WP)",
    },
}


def _seed_summary(entry: dict[str, Any]) -> str:
    """Describe repeat runs separately from the primary series and its paired SE."""
    first, second = entry.get("test200_vs_resnet"), entry.get("test200_seed123")
    if not first or not second:
        return ""
    runs = (first, second)
    if (first["games"] != second["games"] or first["deals"] != second["deals"]
            or any(first["meta"][k] != second["meta"][k]
                   for k in ("suite", "mode", "cand", "opp", "budget_sec", "top_k"))):
        raise ValueError("Cannot average incompatible runs")
    stats = " · ".join(
        f'seed {run["meta"]["seed"]} &nbsp; {run["overall_unit_adp"]:+.4f} '
        f'± {run["paired_se"]:.4f} (SE), t={run["paired_t"]:+.3f}'
        for run in runs
    )
    mean = sum(run["overall_unit_adp"] for run in runs) / len(runs)
    label = _t("同一批牌的两次运行，描述性均值", "Two runs on the same deals, descriptive mean")
    return f'<p class="callout">{stats}<br>{label} <b>{mean:+.5f}</b></p>'


def _plain_for(entry: dict[str, Any]) -> dict[str, str]:
    ver = entry["version"]
    base = dict(PLAIN_COPY.get(ver, {}))
    override = entry.get("plain_copy") or {}
    base.update({k: str(v) for k, v in override.items() if v is not None})

    # Clean fallbacks if a brand-new future version is appended to ledger.json without plain_copy
    base.setdefault("short_label_zh", ver)
    base.setdefault("short_label_en", ver)
    base.setdefault("stage_zh", entry.get("title_zh", ver).split("：")[0])
    base.setdefault("stage_en", entry.get("title_en", ver).split(":")[0])
    base.setdefault("pain_zh", "针对上一版本的核心瓶颈继续深化优化。")
    base.setdefault("pain_en", "Targeted the top remaining bottleneck of the prior release.")
    base.setdefault("fix_zh", entry.get("title_zh", ver))
    base.setdefault("fix_en", entry.get("title_en", ver))

    t200 = entry.get("test200_vs_resnet") or {}
    if "gain_zh" not in base:
        if t200:
            base["gain_zh"] = (
                f"400 局回归测试 {_fmt_signed(t200.get('overall_unit_adp'))}"
                f"（胜率 {_fmt_pct(t200.get('overall_wp'))}）"
            )
        else:
            base["gain_zh"] = "见完整实验附录"
    if "gain_en" not in base:
        if t200:
            base["gain_en"] = (
                f"{_fmt_signed(t200.get('overall_unit_adp'))} Unit ADP "
                f"({_fmt_pct(t200.get('overall_wp'))} WP) on 400-game regression test"
            )
        else:
            base["gain_en"] = "See full data appendix"

    base.setdefault("lesson_zh", entry.get("summary_zh", ""))
    base.setdefault("lesson_en", entry.get("summary_en", ""))
    return base


def _build_curve_svg(entries: list[dict[str, Any]], lang: str) -> str:
    """Build a clean, uncluttered SVG improvement curve showing accepted card-play
    milestones on the 400-game regression test (200 reused deals)."""
    pts = [
        e
        for e in entries
        if e.get("status") in ("baseline", "accepted")
        and not e.get("card_play_unchanged")
        and e.get("test200_vs_resnet")
    ]
    if not pts:
        return '<div class="callout">暂无回归评测数据 / No regression benchmark data yet.</div>'

    W, H = 900, 356
    pad_l, pad_r, pad_t, pad_b = 64, 38, 56, 74
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    vals = [float(e["test200_vs_resnet"]["overall_unit_adp"]) for e in pts]
    y_lo = min(-0.05, math.floor((min(vals) - 0.03) / 0.05) * 0.05)
    y_hi = max(0.25, math.ceil((max(vals) + 0.04) / 0.05) * 0.05)

    def sx(idx: int) -> float:
        if len(pts) == 1:
            return pad_l + plot_w * 0.5
        inner = 42.0
        return pad_l + inner + (idx / (len(pts) - 1)) * (plot_w - 2.0 * inner)

    def sy(val: float) -> float:
        return pad_t + (y_hi - val) / max(1e-9, y_hi - y_lo) * plot_h

    grad_id = f"areaGrad-{lang}"
    title = (
        "400 局回归测试演进曲线（每局平均净胜分 Unit ADP，越高越强）"
        if lang == "zh"
        else "400-Game Regression Test Progression (Unit ADP vs Raw ResNet — Higher is Better)"
    )
    baseline_lbl = (
        "原版 ResNet 水平线 (0.00)"
        if lang == "zh"
        else "Raw ResNet baseline (0.00)"
    )
    subtitle_note = (
        "仅展示出牌引擎的采纳版本；v2.0 与 v2.4 为独立叫牌/加倍升级，见第 7 节表格"
        if lang == "zh"
        else "Accepted card-play milestones only; v2.0 & v2.4 upgraded bidding/doubling (see Section 7)"
    )

    svg: list[str] = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}">',
        "<defs>",
        f'  <linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="var(--good)" stop-opacity="0.22"/>',
        '    <stop offset="100%" stop-color="var(--good)" stop-opacity="0.01"/>',
        "  </linearGradient>",
        "</defs>",
        f'<text x="{pad_l}" y="23" fill="var(--fg)" font-size="14" font-weight="700">{html.escape(title)}</text>',
        f'<text x="{pad_l}" y="41" fill="var(--muted)" font-size="11.2">{html.escape(subtitle_note)}</text>',
    ]

    # Horizontal gridlines (clean 0.05 increments)
    step = 0.05
    n_steps = round((y_hi - y_lo) / step)
    for k in range(n_steps + 1):
        y_tick = round(y_lo + k * step, 4)
        yy = sy(y_tick)
        is_zero = abs(y_tick) < 1e-6
        if is_zero:
            svg.append(
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
                f'stroke="var(--fg)" stroke-width="1.4" stroke-dasharray="6,4" opacity="0.65"/>'
            )
            svg.append(
                f'<text x="{W - pad_r}" y="{yy - 6:.1f}" text-anchor="end" fill="var(--muted)" '
                f'font-size="11" font-weight="600">{html.escape(baseline_lbl)}</text>'
            )
        else:
            svg.append(
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" '
                f'stroke="var(--border)" stroke-width="1" stroke-dasharray="3,4" opacity="0.75"/>'
            )
        svg.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--muted)" '
            f'font-size="11" font-family="ui-monospace, Menlo, monospace">{y_tick:+.2f}</text>'
        )

    coords = [(sx(i), sy(v)) for i, v in enumerate(vals)]
    y_zero = sy(0.0)

    # Shaded area between curve and 0.00 baseline
    if len(coords) >= 2:
        area_d = (
            f"M {coords[0][0]:.1f} {y_zero:.1f} "
            + " ".join(f"L {x:.1f} {y:.1f}" for x, y in coords)
            + f" L {coords[-1][0]:.1f} {y_zero:.1f} Z"
        )
        svg.append(f'<path d="{area_d}" fill="url(#{grad_id})"/>')

        line_d = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y) in enumerate(coords))
        svg.append(
            f'<path d="{line_d}" fill="none" stroke="var(--good)" stroke-width="3" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    # Smart vertical label offsets to guarantee zero collisions or line crossings
    label_offsets: list[float] = []
    for i, val in enumerate(vals):
        put_below = False
        if i == 0 and len(vals) > 1 and vals[1] > val + 0.05:
            # Ascending steep segment from v0.0: place label cleanly below dot
            put_below = True
        elif i > 0 and i < len(vals) - 1:
            if val < vals[i - 1] - 0.01 and val < vals[i + 1] - 0.01:
                put_below = True
        if i > 0 and not put_below:
            prev_x, prev_y = coords[i - 1]
            cur_x, cur_y = coords[i]
            if abs(cur_x - prev_x) < 95 and abs(cur_y - prev_y) < 16 and label_offsets[i - 1] < 0:
                label_offsets.append(-22.0 if label_offsets[i - 1] > -18 else -12.0)
                continue
        label_offsets.append(19.0 if put_below else -13.0)

    # Draw nodes, value callouts, and clean 2-line X-axis labels
    peak_val = max(vals)
    for i, e in enumerate(pts):
        x, y = coords[i]
        val = vals[i]
        t200 = e["test200_vs_resnet"]
        wp = t200.get("overall_wp")
        pc = _plain_for(e)
        short_lbl = pc["short_label_zh"] if lang == "zh" else pc["short_label_en"]
        is_baseline = e.get("status") == "baseline"
        is_latest = i == len(pts) - 1
        is_peak = abs(val - peak_val) < 1e-9

        # Subtle vertical drop tick to X-axis
        svg.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{pad_t + plot_h:.1f}" '
            f'stroke="var(--border)" stroke-width="1" opacity="0.45"/>'
        )

        # Highlight ring on latest or peak
        if is_latest:
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10.5" fill="var(--good)" opacity="0.18"/>'
            )
        elif is_peak:
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9.5" fill="var(--accent)" opacity="0.16"/>'
            )

        dot_fill = "var(--muted)" if is_baseline else "var(--good)"
        dot_r = "6.2" if is_latest else "5.4"
        val_str = _fmt_signed(val, 3)
        tooltip = (
            f"{e['version']} {short_lbl}: {val_str} Unit ADP（胜率 {_fmt_pct(wp)}）"
            if lang == "zh"
            else f"{e['version']} {short_lbl}: {val_str} Unit ADP ({_fmt_pct(wp)} WP)"
        )
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{dot_r}" fill="{dot_fill}" stroke="var(--card)" stroke-width="2.2">'
            f"<title>{html.escape(tooltip)}</title></circle>"
        )

        val_color = "var(--muted)" if is_baseline else ("var(--good)" if not is_peak or is_latest else "var(--accent)")
        dy = label_offsets[i]
        svg.append(
            f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" fill="{val_color}" '
            f'font-size="11.5" font-weight="700" font-family="ui-monospace, Menlo, monospace">{val_str}</text>'
        )

        # Clean 2-line X-axis label
        base_y = pad_t + plot_h + 21
        svg.append(
            f'<text x="{x:.1f}" y="{base_y:.1f}" text-anchor="middle" '
            f'fill="var(--fg)" font-size="11.2" font-weight="700" font-family="ui-monospace, Menlo, monospace">'
            f'{html.escape(e["version"])}</text>'
        )
        sub_fs = "9.8" if len(short_lbl) >= 10 else "10.6"
        svg.append(
            f'<text x="{x:.1f}" y="{base_y + 16:.1f}" text-anchor="middle" '
            f'fill="var(--muted)" font-size="{sub_fs}">{html.escape(short_lbl)}</text>'
        )

    svg.append("</svg>")
    return "\n".join(svg)


def _build_autoresearch_section(ledger: dict[str, Any]) -> tuple[str, str]:
    entries: list[dict[str, Any]] = ledger.get("experiments", [])
    accepted = [e for e in entries if e.get("status") in ("baseline", "accepted")]
    rejected = [e for e in entries if e.get("status") not in ("baseline", "accepted")]
    v0 = accepted[0] if accepted else None
    latest = accepted[-1] if accepted else None

    cur_ver = latest["version"] if latest else "v0.0"

    v0_t200_obj = (v0.get("test200_vs_resnet") or {}) if v0 else {}
    cur_t200_obj = (latest.get("test200_vs_resnet") or {}) if latest else {}
    v0_t200 = v0_t200_obj.get("overall_unit_adp")
    v0_t200_wp = v0_t200_obj.get("overall_wp")
    cur_t200 = cur_t200_obj.get("overall_unit_adp")
    cur_t200_wp = cur_t200_obj.get("overall_wp")

    cur_h2h_obj = (latest.get("dev100_vs_v0") or {}) if latest else {}
    cur_h2h = cur_h2h_obj.get("overall_unit_adp")
    cur_h2h_wp = cur_h2h_obj.get("overall_wp")

    v0_worlds = (v0_t200_obj.get("telemetry") or {}).get("avg_pimc_worlds")
    cur_worlds = (cur_t200_obj.get("telemetry") or {}).get("avg_pimc_worlds")
    speed_mult = (
        f"{cur_worlds / v0_worlds:.1f}×"
        if (v0_worlds and cur_worlds and v0_worlds > 0)
        else "—"
    )

    # Latest Classic bidding & doubling benchmark entry
    bd_entries = [e for e in accepted if e.get("bid_double_test500")]
    bd_e = bd_entries[-1] if bd_entries else None
    bd = (bd_e.get("bid_double_test500") or {}) if bd_e else {}
    bf = bd.get("fast") or {}
    bm = bd.get("mc05") or {}
    bf_d = bf.get("doubling") or {}
    bf_b = bf.get("bidding") or {}
    bm_d = bm.get("doubling") or {}
    bm_b = bm.get("bidding") or {}

    bd_fast_old = bf_d.get("off_unit_adp")
    bd_fast_new = bf_d.get("on_unit_adp")
    bd_fast_gain = bf_d.get("delta_vs_off")
    bd_ver = html.escape(bd_e["version"]) if bd_e else "v2.4"

    # Best peak regression record across accepted versions (useful context if latest trades tiny single-seed variance for H2H win)
    t200_accepted = [e for e in accepted if (e.get("test200_vs_resnet") or {}).get("overall_unit_adp") is not None]
    peak_entry = max(t200_accepted, key=lambda x: x["test200_vs_resnet"]["overall_unit_adp"]) if t200_accepted else latest
    peak_t200 = peak_entry["test200_vs_resnet"]["overall_unit_adp"] if peak_entry else None
    peak_pairs_zh = _fmt_pairs_zh(peak_entry["test200_vs_resnet"]) if peak_entry else ""
    peak_pairs_en = _fmt_pairs_en(peak_entry["test200_vs_resnet"]) if peak_entry else ""

    svg_zh = _build_curve_svg(entries, "zh")
    svg_en = _build_curve_svg(entries, "en")

    # 1. Clean 4-column Main Version Table (accepted milestones only!)
    main_rows_zh: list[str] = []
    main_rows_en: list[str] = []
    for e in accepted:
        ver = html.escape(e["version"])
        pc = _plain_for(e)
        st = e.get("status")
        play_same = bool(e.get("card_play_unchanged"))
        if st == "baseline":
            badge_zh = '<span class="pill accent">起点</span>'
            badge_en = '<span class="pill accent">Baseline</span>'
        elif play_same:
            badge_zh = '<span class="pill purple">叫牌与加倍</span>'
            badge_en = '<span class="pill purple">Bid &amp; Double</span>'
        elif e is latest:
            badge_zh = '<span class="pill good">当前最强</span>'
            badge_en = '<span class="pill good">Current Best</span>'
        else:
            badge_zh = '<span class="pill good">已采纳</span>'
            badge_en = '<span class="pill good">Accepted</span>'

        main_rows_zh.append(
            f"<tr>"
            f"<td><code>{ver}</code> {badge_zh}<br><strong>{html.escape(pc['stage_zh'])}</strong></td>"
            f"<td>{html.escape(pc['pain_zh'])}</td>"
            f"<td>{html.escape(pc['fix_zh'])}</td>"
            f"<td><strong>{html.escape(pc['gain_zh'])}</strong></td>"
            f"</tr>"
        )
        main_rows_en.append(
            f"<tr>"
            f"<td><code>{ver}</code> {badge_en}<br><strong>{html.escape(pc['stage_en'])}</strong></td>"
            f"<td>{html.escape(pc['pain_en'])}</td>"
            f"<td>{html.escape(pc['fix_en'])}</td>"
            f"<td><strong>{html.escape(pc['gain_en'])}</strong></td>"
            f"</tr>"
        )

    # 2. Classic Bidding & Doubling clean 4-column table (main body)
    bd_main_block = ""
    bd_appendix_block = ""
    if bd_e:
        # In v2.4, mc05 doubling off_unit_adp is Student-MC (+0.922); v0 ADP MC was +0.813 (+0.196 gain).
        mc_v0_adp = 0.813 if bd_e["version"] == "v2.4" else bm_d.get("off_unit_adp")
        mc_gain_vs_v0 = (
            (bm_d.get("on_unit_adp") - mc_v0_adp)
            if (bm_d.get("on_unit_adp") is not None and mc_v0_adp is not None)
            else bm_d.get("delta_vs_off")
        )
        bd_main_block = f"""
  <h3>
    <span class="lang-zh">经典模式叫地主与加倍提升（500 副未见过牌的独立测试 · {bd_ver}+）</span>
    <span class="lang-en">Classic Bidding &amp; Doubling Gains (500 Unseen Deals · {bd_ver}+)</span>
  </h3>
  <p class="lang-zh">
    除了出牌变强，<code>{bd_ver}</code> 还在 <strong>500 副独立留出牌</strong>（共 1,500 场叫牌与 1,500 个加倍座位）上全面升级了叫地主与 1×/2×/4× 加倍决策，地主、下家、上家三个角色全部获益：
  </p>
  <p class="lang-en">
    Alongside stronger card play, <code>{bd_ver}</code> upgraded Classic bidding and 1x/2x/4x doubling on <strong>500 unseen deals</strong> (1,500 auctions and 1,500 doubling seats), improving all three roles (Landlord, Down, and Up):
  </p>
  <div class="table-wrap">
    <table class="lang-zh">
      <thead>
        <tr>
          <th>决策场景</th>
          <th>初版表现（v0.0）</th>
          <th>新版表现（{bd_ver}+）</th>
          <th>每局平均净提升</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>快速加倍</strong>（即时决策）</td>
          <td class="num">{_fmt_signed(bf_d.get("off_unit_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_d.get("on_unit_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(bf_d.get("delta_vs_off"))}</strong>（地主与两农民全面提升）</td>
        </tr>
        <tr>
          <td><strong>搜索加倍</strong>（思考 0.5 秒）</td>
          <td class="num">{_fmt_signed(mc_v0_adp)}</td>
          <td class="num"><strong>{_fmt_signed(bm_d.get("on_unit_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(mc_gain_vs_v0)}</strong>（双老师学生网络替代旧模拟）</td>
        </tr>
        <tr>
          <td><strong>快速叫地主</strong>（即时决策）</td>
          <td class="num">{_fmt_signed(bf_b.get("off_mean_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_b.get("on_mean_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(bf_b.get("delta"))}</strong>（更懂底牌、炸弹与春天潜力）</td>
        </tr>
        <tr>
          <td><strong>搜索叫地主</strong>（思考 0.5 秒）</td>
          <td class="num">{_fmt_signed(bm_b.get("off_mean_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bm_b.get("on_mean_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(bm_b.get("delta"))}</strong>（贝叶斯反推对手牌力，减少盲抢）</td>
        </tr>
      </tbody>
    </table>
    <table class="lang-en">
      <thead>
        <tr>
          <th>Decision Mode</th>
          <th>Initial Engine (v0.0)</th>
          <th>Upgraded Engine ({bd_ver}+)</th>
          <th>Net Gain (Unit ADP)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Fast Doubling</strong> (instant)</td>
          <td class="num">{_fmt_signed(bf_d.get("off_unit_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_d.get("on_unit_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(bf_d.get("delta_vs_off"))}</strong> (all three roles improved)</td>
        </tr>
        <tr>
          <td><strong>Search Doubling</strong> (0.5s search)</td>
          <td class="num">{_fmt_signed(mc_v0_adp)}</td>
          <td class="num"><strong>{_fmt_signed(bm_d.get("on_unit_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(mc_gain_vs_v0)}</strong> (Dual-Teacher rollouts replace legacy ADP)</td>
        </tr>
        <tr>
          <td><strong>Fast Bidding</strong> (instant)</td>
          <td class="num">{_fmt_signed(bf_b.get("off_mean_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bf_b.get("on_mean_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(bf_b.get("delta"))}</strong> (captures bombs, spring &amp; bottom-card synergy)</td>
        </tr>
        <tr>
          <td><strong>Bayesian Search Bidding</strong> (0.5s)</td>
          <td class="num">{_fmt_signed(bm_b.get("off_mean_adp"))}</td>
          <td class="num"><strong>{_fmt_signed(bm_b.get("on_mean_adp"))}</strong></td>
          <td><strong style="color:var(--good)">{_fmt_signed(bm_b.get("delta"))}</strong> (opponent auction likelihood curbs over-robbing)</td>
        </tr>
      </tbody>
    </table>
  </div>
"""

        bf_roles = bf_d.get("on_by_role_table_adp") or {}
        bm_roles = bm_d.get("on_by_role_table_adp") or {}
        bf_rates = bf_d.get("on_rates") or {}
        bm_rates = bm_d.get("on_rates") or {}
        bd_appendix_block = f"""
      <h4>
        <span class="lang-zh">C. 经典模式叫地主与加倍详细统计（500 副留出牌 · {bd_ver}）</span>
        <span class="lang-en">C. Detailed Classic Bidding &amp; Doubling Statistics (500 Held-Out Deals · {bd_ver})</span>
      </h4>
      <div class="table-wrap" style="margin:8px 0 16px;">
        <table class="lang-zh">
          <thead>
            <tr>
              <th>模式</th>
              <th>加倍净增益 vs 对照（t 值）</th>
              <th>加倍净增益 vs 不加倍（t 值）</th>
              <th>三角色桌面分（地主 / 下家 / 上家）</th>
              <th>1× / 2× / 4× 比例</th>
              <th>叫地主增益（t 值）</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>快速模式（0s）</td>
              <td class="num">{_fmt_signed(bf_d.get("delta_vs_off"))} (t={bf_d.get("t_vs_off", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bf_d.get("delta_vs_1x"))} (t={bf_d.get("t_vs_1x", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bf_roles.get("landlord"))} / {_fmt_signed(bf_roles.get("landlord_down"))} / {_fmt_signed(bf_roles.get("landlord_up"))}</td>
              <td class="num">{_fmt_pct(bf_rates.get("1x"))} / {_fmt_pct(bf_rates.get("2x"))} / {_fmt_pct(bf_rates.get("4x"))}</td>
              <td class="num">{_fmt_signed(bf_b.get("delta"))} (t={bf_b.get("t", 0):+.2f})</td>
            </tr>
            <tr>
              <td>搜索模式（0.5s）</td>
              <td class="num">{_fmt_signed(bm_d.get("delta_vs_off"))} (t={bm_d.get("t_vs_off", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bm_d.get("delta_vs_1x"))} (t={bm_d.get("t_vs_1x", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bm_roles.get("landlord"))} / {_fmt_signed(bm_roles.get("landlord_down"))} / {_fmt_signed(bm_roles.get("landlord_up"))}</td>
              <td class="num">{_fmt_pct(bm_rates.get("1x"))} / {_fmt_pct(bm_rates.get("2x"))} / {_fmt_pct(bm_rates.get("4x"))}</td>
              <td class="num">{_fmt_signed(bm_b.get("delta"))} (t={bm_b.get("t", 0):+.2f})</td>
            </tr>
          </tbody>
        </table>
        <table class="lang-en">
          <thead>
            <tr>
              <th>Mode</th>
              <th>Doubling vs Base (t)</th>
              <th>Doubling vs 1x (t)</th>
              <th>Role Table ADP (LL / Down / Up)</th>
              <th>1x / 2x / 4x Mix</th>
              <th>Bidding Gain (t)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Fast (0s)</td>
              <td class="num">{_fmt_signed(bf_d.get("delta_vs_off"))} (t={bf_d.get("t_vs_off", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bf_d.get("delta_vs_1x"))} (t={bf_d.get("t_vs_1x", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bf_roles.get("landlord"))} / {_fmt_signed(bf_roles.get("landlord_down"))} / {_fmt_signed(bf_roles.get("landlord_up"))}</td>
              <td class="num">{_fmt_pct(bf_rates.get("1x"))} / {_fmt_pct(bf_rates.get("2x"))} / {_fmt_pct(bf_rates.get("4x"))}</td>
              <td class="num">{_fmt_signed(bf_b.get("delta"))} (t={bf_b.get("t", 0):+.2f})</td>
            </tr>
            <tr>
              <td>Search (0.5s)</td>
              <td class="num">{_fmt_signed(bm_d.get("delta_vs_off"))} (t={bm_d.get("t_vs_off", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bm_d.get("delta_vs_1x"))} (t={bm_d.get("t_vs_1x", 0):+.2f})</td>
              <td class="num">{_fmt_signed(bm_roles.get("landlord"))} / {_fmt_signed(bm_roles.get("landlord_down"))} / {_fmt_signed(bm_roles.get("landlord_up"))}</td>
              <td class="num">{_fmt_pct(bm_rates.get("1x"))} / {_fmt_pct(bm_rates.get("2x"))} / {_fmt_pct(bm_rates.get("4x"))}</td>
              <td class="num">{_fmt_signed(bm_b.get("delta"))} (t={bm_b.get("t", 0):+.2f})</td>
            </tr>
          </tbody>
        </table>
      </div>
"""

    # 3. Appendix tables (full benchmark stats, rejected explorations & lessons, search telemetry)
    full_rows_zh: list[str] = []
    full_rows_en: list[str] = []
    tel_rows_zh: list[str] = []
    tel_rows_en: list[str] = []

    for e in accepted:
        ver = html.escape(e["version"])
        tag = html.escape(e.get("git_tag", "—"))
        st = e.get("status")
        d = e.get("dev100_vs_resnet") or {}
        h = e.get("dev100_vs_v0") or {}
        eg = e.get("endgame100_vs_resnet") or {}
        t200 = e.get("test200_vs_resnet") or {}
        same_note_zh = "（出牌沿用上版）" if e.get("card_play_unchanged") else ""
        same_note_en = " (play unchanged)" if e.get("card_play_unchanged") else ""

        d_cell = (
            f"{_fmt_signed(d.get('overall_unit_adp'))} ({_fmt_pct(d.get('overall_wp'))}, t={d.get('paired_t', 0):+.2f})"
            if d else "—"
        )
        h_cell = (
            "0.000 (ref)"
            if st == "baseline" and not h
            else (f"{_fmt_signed(h.get('overall_unit_adp'))} ({_fmt_pct(h.get('overall_wp'))})" if h else "—")
        )
        eg_cell = (
            f"{_fmt_signed(eg.get('overall_unit_adp'))} ({_fmt_pct(eg.get('overall_wp'))})"
            if eg else "—"
        )
        t_cell = (
            f"<strong>{_fmt_signed(t200.get('overall_unit_adp'))} ± {t200.get('paired_se', 0):.3f}</strong> "
            f"({_fmt_pct(t200.get('overall_wp'))}, t={t200.get('paired_t', 0):+.2f})"
            if t200 else "—"
        )

        full_rows_zh.append(
            f"<tr><td><code>{ver}</code><br><small style='color:var(--muted)'>{tag}{same_note_zh}</small></td>"
            f"<td class='num'>{t_cell}</td>"
            f"<td class='num'>{_fmt_pairs_zh(t200)}</td>"
            f"<td class='num'>{d_cell}</td>"
            f"<td class='num'>{h_cell}</td>"
            f"<td class='num'>{eg_cell}</td></tr>"
        )
        full_rows_en.append(
            f"<tr><td><code>{ver}</code><br><small style='color:var(--muted)'>{tag}{same_note_en}</small></td>"
            f"<td class='num'>{t_cell}</td>"
            f"<td class='num'>{_fmt_pairs_en(t200)}</td>"
            f"<td class='num'>{d_cell}</td>"
            f"<td class='num'>{h_cell}</td>"
            f"<td class='num'>{eg_cell}</td></tr>"
        )

        tel = t200.get("telemetry") or d.get("telemetry") or {}
        if tel and not e.get("card_play_unchanged"):
            row_t = (
                f"<tr><td><code>{ver}</code></td>"
                f"<td class='num'>{tel.get('avg_pimc_worlds', '—')}</td>"
                f"<td class='num'>{tel.get('mean_pimc_ms', '—')} ms</td>"
                f"<td class='num'>{_fmt_pct(tel.get('override_rate'))}</td>"
                f"<td class='num'>{tel.get('endgame_exact_turns', '—')}</td>"
                f"<td class='num'>{tel.get('avg_endgame_worlds', '—')}</td>"
                f"<td class='num'>{tel.get('mean_endgame_ms', '—')} ms</td></tr>"
            )
            tel_rows_zh.append(row_t)
            tel_rows_en.append(row_t)

    # Rejected explorations (logged in ledger + key distilled research lessons)
    rej_rows_zh: list[str] = []
    rej_rows_en: list[str] = []
    for e in rejected:
        pc = _plain_for(e)
        t200 = e.get("test200_vs_resnet") or {}
        res_zh = (
            f"400 局回归 {_fmt_signed(t200.get('overall_unit_adp'))}（{_fmt_pct(t200.get('overall_wp'))}）"
            if t200 else "未通过回归检验"
        )
        res_en = (
            f"400-game regression {_fmt_signed(t200.get('overall_unit_adp'))} ({_fmt_pct(t200.get('overall_wp'))})"
            if t200 else "Did not clear regression check"
        )
        rej_rows_zh.append(
            f"<tr><td><strong>{html.escape(pc['stage_zh'])}</strong></td>"
            f"<td>{html.escape(pc['fix_zh'])}</td>"
            f"<td class='num'>{res_zh}</td>"
            f"<td>{html.escape(pc['lesson_zh'])}</td></tr>"
        )
        rej_rows_en.append(
            f"<tr><td><strong>{html.escape(pc['stage_en'])}</strong></td>"
            f"<td>{html.escape(pc['fix_en'])}</td>"
            f"<td class='num'>{res_en}</td>"
            f"<td>{html.escape(pc['lesson_en'])}</td></tr>"
        )

    # Add two extra high-signal pruned lessons that shaped the final engine
    extra_lessons = [
        (
            "放宽中盘安全门禁",
            "Looser Midgame Safety Thresholds",
            "尝试降低推翻 ResNet 第一名的统计显著性门槛，让搜索更激进地改招。",
            "Lowered the statistical confidence threshold so search overrode ResNet more aggressively.",
            "600 局直面退化 -0.062",
            "-0.062 in 600-game H2H",
            "高吞吐下噪声容易被放大；保持严格统计门禁并加入偏差保护地板，才能做到“只变强、不退化”。",
            "Higher throughput amplifies small rollout bias; strict guards plus a bias floor are essential.",
        ),
        (
            "过度微调地主残局主网络",
            "Over-Fine-Tuning Landlord Endgame Prior",
            "把残局微调数据翻倍至 11 万局并放宽约束，试图进一步压榨地主残局表现。",
            "Doubled endgame SFT data to 112k samples with weaker anchoring to original ResNet.",
            "600 局直面退化 -0.060",
            "-0.060 in 600-game H2H",
            "残局微调必须强锚定原版中盘知识，否则地主在中盘容易忘记原本的控牌节奏。",
            "Endgame fine-tuning must stay strongly anchored to preserve midgame tempo and control.",
        ),
    ]
    for s_zh, s_en, f_zh, f_en, r_zh, r_en, l_zh, l_en in extra_lessons:
        rej_rows_zh.append(
            f"<tr><td><strong>{s_zh}</strong></td><td>{f_zh}</td><td class='num'>{r_zh}</td><td>{l_zh}</td></tr>"
        )
        rej_rows_en.append(
            f"<tr><td><strong>{s_en}</strong></td><td>{f_en}</td><td class='num'>{r_en}</td><td>{l_en}</td></tr>"
        )

    updated_at = html.escape(ledger.get("updated_at", ""))
    cur_t200_pairs_zh = _fmt_pairs_zh(cur_t200_obj)
    cur_t200_pairs_en = _fmt_pairs_en(cur_t200_obj)
    cur_h2h_pairs_zh = _fmt_pairs_zh(cur_h2h_obj)
    cur_h2h_pairs_en = _fmt_pairs_en(cur_h2h_obj)

    peak_note_zh = ""
    peak_note_en = ""
    if peak_entry and peak_entry is not latest and peak_t200 is not None:
        peak_note_zh = (
            f"（其中 {html.escape(peak_entry['version'])} 单次测试曾达 {_fmt_signed(peak_t200)}、"
            f"{peak_pairs_zh}；各版本最终成绩在统计误差内相近）"
        )
        peak_note_en = (
            f" ({html.escape(peak_entry['version'])} peaked at {_fmt_signed(peak_t200)}, {peak_pairs_en}; "
            f"the latest versions are statistically close)"
        )

    sec8_html = f"""
  <!-- SECTION 8: AUTO-RESEARCH EVOLUTION -->
  <h2 id="autoresearch">
    <span class="lang-zh">8. Auto-Research 演进曲线：从初版 v0.0 到当前最强版本（{html.escape(cur_ver)}）</span>
    <span class="lang-en">8. Auto-Research Evolution: From Initial v0.0 to Current Best ({html.escape(cur_ver)})</span>
  </h2>

  <div class="callout good">
    <span class="lang-zh">
      <b>一句话总结：</b>初版搜索引擎（<code>v0.0</code>）在 400 局大样本测试里几乎只打平原版直觉模型。经过多轮<strong>自动研究（Auto-Research）</strong>——依次攻克<strong>神经网络猜牌</strong>、<strong>双老师推演学生网络</strong>、<strong>C++ 残局提速</strong>与<strong>经典叫牌/加倍</strong>四个瓶颈——当前最强版本（<code>{html.escape(cur_ver)}</code>）在单核 1 秒思考下已稳定击败原版 <code>DouZero_ResNet</code>，并且每秒推演速度提升到初版的 <strong>{speed_mult}</strong>。
      <br><small style="color:var(--muted)">指标说明：下文核心指标 <b>Unit ADP</b> 指“每局平均净胜分”（正值代表赢过原版模型，越大越强）。所有对局均采用公平对称赛制——同一副牌双方互换地主和农民各打一局。最近更新：{updated_at}。</small>
    </span>
    <span class="lang-en">
      <b>In One Sentence:</b> The original search engine (<code>v0.0</code>) essentially broke even against raw <code>DouZero_ResNet</code> in large-sample testing. Through iterative <strong>Auto-Research</strong> — upgrading <strong>neural card reading</strong>, a <strong>Dual-Teacher rollout student</strong>, <strong>11× faster C++ endgame solving</strong>, and <strong>Classic bidding/doubling</strong> — the current strongest engine (<code>{html.escape(cur_ver)}</code>) decisively beats raw <code>DouZero_ResNet</code> at 1 second per move on a single CPU core, while evaluating <strong>{speed_mult} as many worlds per second</strong>.
      <br><small style="color:var(--muted)">Metric note: <b>Unit ADP</b> is the average net score per game in unit stakes (positive beats the raw neural model). Every deal is played twice with sides swapped for a fair symmetric comparison. Last updated: {updated_at}.</small>
    </span>
  </div>

  {_seed_summary(latest)}
  <section class="compare-grid" aria-label="v0.0 vs Strongest Engine Comparison">
    <div class="compare-card good">
      <div class="compare-lbl">
        <span class="lang-zh">回归评测（200 副牌，每副交换双方）</span>
        <span class="lang-en">Regression suite (200 deals, both sides)</span>
      </div>
      <div class="compare-vals">
        <span class="old-val">{_fmt_signed(v0_t200)}</span>
        <span class="arrow">→</span>
        <span class="new-val">{_fmt_signed(cur_t200)}</span>
        <span class="unit">Unit ADP</span>
      </div>
      <div class="compare-sub">
        <span class="lang-zh">对战原版 ResNet 胜率从 {_fmt_pct(v0_t200_wp)} 升至 <strong>{_fmt_pct(cur_t200_wp)}</strong>（{cur_t200_pairs_zh}）</span>
        <span class="lang-en">Win rate vs Raw ResNet rose from {_fmt_pct(v0_t200_wp)} to <strong>{_fmt_pct(cur_t200_wp)}</strong> ({cur_t200_pairs_en})</span>
      </div>
    </div>

    <div class="compare-card accent">
      <div class="compare-lbl">
        <span class="lang-zh">新版 vs 初版（v0.0）同预算直接对打</span>
        <span class="lang-en">Direct Head-to-Head vs Initial Engine (v0.0)</span>
      </div>
      <div class="compare-vals">
        <span class="old-val">0.000</span>
        <span class="arrow">→</span>
        <span class="new-val">{_fmt_signed(cur_h2h)}</span>
        <span class="unit">Unit ADP</span>
      </div>
      <div class="compare-sub">
        <span class="lang-zh">200 局直接交手胜率 <strong>{_fmt_pct(cur_h2h_wp)}</strong>（{cur_h2h_pairs_zh}）</span>
        <span class="lang-en">200-game direct match win rate <strong>{_fmt_pct(cur_h2h_wp)}</strong> ({cur_h2h_pairs_en})</span>
      </div>
    </div>

    <div class="compare-card purple">
      <div class="compare-lbl">
        <span class="lang-zh">中盘 PIMC 推演吞吐（单核 1 秒思考）</span>
        <span class="lang-en">Midgame PIMC Rollout Speed (1s, 1 CPU Core)</span>
      </div>
      <div class="compare-vals">
        <span class="old-val">{_fmt_int(v0_worlds)}</span>
        <span class="arrow">→</span>
        <span class="new-val">{_fmt_int(cur_worlds)}</span>
        <span class="unit"><span class="lang-zh">世界/秒 ({speed_mult})</span><span class="lang-en">worlds/s ({speed_mult})</span></span>
      </div>
      <div class="compare-sub">
        <span class="lang-zh">同样的 1 秒思考时间，能够完整推演初版 <strong>{speed_mult}</strong> 的平行世界</span>
        <span class="lang-en">Simulates <strong>{speed_mult}</strong> as many full parallel worlds within the same 1-second budget</span>
      </div>
    </div>

    <div class="compare-card warn">
      <div class="compare-lbl">
        <span class="lang-zh">经典模式加倍收益（500 副未见过的牌）</span>
        <span class="lang-en">Classic Doubling Gain (500 Unseen Deals)</span>
      </div>
      <div class="compare-vals">
        <span class="old-val">{_fmt_signed(bd_fast_old)}</span>
        <span class="arrow">→</span>
        <span class="new-val">{_fmt_signed(bd_fast_new)}</span>
        <span class="unit">Unit ADP</span>
      </div>
      <div class="compare-sub">
        <span class="lang-zh">快速加倍净提升 <strong>{_fmt_signed(bd_fast_gain)}</strong>，地主与上下家三角色全胜</span>
        <span class="lang-en">Net fast-doubling gain <strong>{_fmt_signed(bd_fast_gain)}</strong>, winning across all three seats</span>
      </div>
    </div>
  </section>

  <!-- Clean Improvement Curve SVG -->
  <div class="figure">
    <div class="lang-zh">{svg_zh}</div>
    <div class="lang-en">{svg_en}</div>
    <div class="figcaption">
      <span class="lang-zh">图 5　单核每步 1 秒对战原版 ResNet。200 副牌交换双方共 400 局，曾用于版本筛选。曲线和表格沿用每版的主运行，最新版为种子 42{peak_note_zh}。</span>
      <span class="lang-en">Figure 5. Each primary run played raw ResNet at 1 s/move on one core, swapping sides on 200 deals used for model selection (400 games). The chart and tables use seed 42 for the latest version{peak_note_en}.</span>
    </div>
  </div>
  <!-- Clean 4-Column Human-Friendly Version Table -->
  <h3>
    <span class="lang-zh">版本演进总览（每一步解决了什么问题）</span>
    <span class="lang-en">Version Evolution Overview (What Each Milestone Solved)</span>
  </h3>
  <div class="table-wrap">
    <table class="lang-zh">
      <thead>
        <tr>
          <th style="min-width:155px">版本阶段</th>
          <th>当时的痛点</th>
          <th>核心改进</th>
          <th style="min-width:185px">实测提升</th>
        </tr>
      </thead>
      <tbody>{"".join(main_rows_zh)}</tbody>
    </table>
    <table class="lang-en">
      <thead>
        <tr>
          <th style="min-width:165px">Stage</th>
          <th>Bottleneck</th>
          <th>Key Upgrade</th>
          <th style="min-width:195px">Measured Gain</th>
        </tr>
      </thead>
      <tbody>{"".join(main_rows_en)}</tbody>
    </table>
  </div>

  <!-- Collapsed Appendix with ALL Detailed Stats, Rejected Branches & Telemetry -->
  <details class="appendix-box">
    <summary>
      <span class="lang-zh">展开查看完整实验数据、统计检验与未采纳分支记录（共 {len(entries)} 轮正式记录）</span>
      <span class="lang-en">Expand Full Experiment Data, Statistical Tests &amp; Rejected Explorations ({len(entries)} logged runs)</span>
    </summary>
    <div class="appendix-body">
      <h4>
        <span class="lang-zh">A. 采纳版本完整基准测试与统计检验（单核 1 秒/步）</span>
        <span class="lang-en">A. Full Benchmark Suite &amp; Statistical Tests for Accepted Versions (1.0s/move, 1 CPU Core)</span>
      </h4>
      <p style="font-size:0.86rem;color:var(--muted);margin-top:4px;">
        <span class="lang-zh">原始算法（commit <code>63b12a6</code>）永久冻结在 <code>main</code> 分支与 <code>v0.0-baseline</code> 标签中，保证所有横向与纵向对照零漂移。</span>
        <span class="lang-en">The original engine (commit <code>63b12a6</code>) is permanently frozen on branch <code>main</code> and git tag <code>v0.0-baseline</code> to guarantee drift-free comparisons.</span>
      </p>
      <div class="table-wrap" style="margin:8px 0 18px;">
        <table class="lang-zh">
          <thead>
            <tr>
              <th>版本 / Tag</th>
              <th>400 局回归测试 vs ResNet（± SE, t 值）</th>
              <th>回归副牌战绩</th>
              <th>200 局开发测试 vs ResNet</th>
              <th>200 局直面 v0.0</th>
              <th>100 题残局测试（0.5s）</th>
            </tr>
          </thead>
          <tbody>{"".join(full_rows_zh)}</tbody>
        </table>
        <table class="lang-en">
          <thead>
            <tr>
              <th>Version / Tag</th>
              <th>400g Regression vs ResNet (± SE, t)</th>
              <th>Regression Pairs</th>
              <th>200g Dev vs ResNet</th>
              <th>200g H2H vs v0.0</th>
              <th>100-Deal Endgame (0.5s)</th>
            </tr>
          </thead>
          <tbody>{"".join(full_rows_en)}</tbody>
        </table>
      </div>

      <h4>
        <span class="lang-zh">B. 未采纳的探索与实战教训（为什么有些好想法反而变弱）</span>
        <span class="lang-en">B. Rejected Explorations &amp; Practical Lessons Learned</span>
      </h4>
      <div class="table-wrap" style="margin:8px 0 18px;">
        <table class="lang-zh">
          <thead>
            <tr>
              <th style="min-width:140px">探索方向</th>
              <th>具体尝试</th>
              <th style="min-width:140px">实测结果</th>
              <th>留下的经验教训</th>
            </tr>
          </thead>
          <tbody>{"".join(rej_rows_zh)}</tbody>
        </table>
        <table class="lang-en">
          <thead>
            <tr>
              <th style="min-width:150px">Exploration</th>
              <th>What We Tried</th>
              <th style="min-width:145px">Observed Result</th>
              <th>Key Lesson</th>
            </tr>
          </thead>
          <tbody>{"".join(rej_rows_en)}</tbody>
        </table>
      </div>
{bd_appendix_block}
      <h4>
        <span class="lang-zh">D. 搜索运行遥测（400 局回归测试，单核 1.0 秒预算）</span>
        <span class="lang-en">D. Search Runtime Telemetry (400-Game Regression Test, 1.0s Single-Core Budget)</span>
      </h4>
      <div class="table-wrap" style="margin:8px 0 4px;">
        <table class="lang-zh">
          <thead>
            <tr>
              <th>版本</th>
              <th>平均 PIMC 世界数</th>
              <th>中盘平均耗时</th>
              <th>推翻直觉率</th>
              <th>残局精确步数</th>
              <th>平均残局世界数</th>
              <th>残局平均耗时</th>
            </tr>
          </thead>
          <tbody>{"".join(tel_rows_zh)}</tbody>
        </table>
        <table class="lang-en">
          <thead>
            <tr>
              <th>Version</th>
              <th>Avg PIMC Worlds</th>
              <th>Mean PIMC Latency</th>
              <th>Override Rate</th>
              <th>Endgame Exact Turns</th>
              <th>Avg Endgame Worlds</th>
              <th>Mean Endgame Latency</th>
            </tr>
          </thead>
          <tbody>{"".join(tel_rows_en)}</tbody>
        </table>
      </div>
    </div>
  </details>
"""
    return sec8_html, bd_main_block


_BASE_CSS = r"""
:root {
    --bg: #ffffff;
    --fg: #1f2328;
    --muted: #59636e;
    --border: #d1d9e0;
    --subtle: #f6f8fa;
    --card: #ffffff;
    --code-bg: #eff2f5;
    --accent: #0969da;
    --accent-soft: #ddf4ff;
    --good: #1a7f37;
    --good-soft: #dafbe1;
    --warn: #9a6700;
    --warn-soft: #fff8c5;
    --bad: #cf222e;
    --bad-soft: #ffebe9;
    --purple: #8250df;
    --purple-soft: #fbefff;
    --shadow: 0 1px 2px rgba(31, 35, 40, 0.04);
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #0d1117;
      --fg: #e6edf3;
      --muted: #9198a1;
      --border: #30363d;
      --subtle: #161b22;
      --card: #131820;
      --code-bg: #1c2128;
      --accent: #58a6ff;
      --accent-soft: #12263f;
      --good: #3fb950;
      --good-soft: #122c1b;
      --warn: #d29922;
      --warn-soft: #2e2208;
      --bad: #f85149;
      --bad-soft: #3a1518;
      --purple: #bc8cff;
      --purple-soft: #251a3a;
      --shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
    }
  }
  :root[data-theme="dark"] {
    --bg: #0d1117;
    --fg: #e6edf3;
    --muted: #9198a1;
    --border: #30363d;
    --subtle: #161b22;
    --card: #131820;
    --code-bg: #1c2128;
    --accent: #58a6ff;
    --accent-soft: #12263f;
    --good: #3fb950;
    --good-soft: #122c1b;
    --warn: #d29922;
    --warn-soft: #2e2208;
    --bad: #f85149;
    --bad-soft: #3a1518;
    --purple: #bc8cff;
    --purple-soft: #251a3a;
    --shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--fg);
    font: 16px/1.68 -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", "Microsoft YaHei", Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  main {
    max-width: 880px;
    margin: 0 auto;
    padding: 36px 20px 72px;
  }

  /* Header */
  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 16px;
    margin-bottom: 20px;
  }
  .topbar h1 {
    font-size: 1.85rem;
    line-height: 1.25;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.015em;
  }
  .subtitle {
    margin: 6px 0 0;
    color: var(--muted);
    font-size: 0.96rem;
  }
  .meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 16px;
    margin-top: 10px;
    font-size: 0.84rem;
    color: var(--muted);
  }
  .meta-row a { color: var(--accent); text-decoration: none; }
  .meta-row a:hover { text-decoration: underline; }

  .theme-btn {
    flex-shrink: 0;
    border: 1px solid var(--border);
    background: var(--subtle);
    color: var(--fg);
    border-radius: 7px;
    padding: 6px 11px;
    font: 500 0.82rem/1.2 inherit;
    cursor: pointer;
    white-space: nowrap;
  }
  .theme-btn:hover { border-color: var(--accent); color: var(--accent); }

  /* TOC */
  .toc {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0 0 28px;
    padding: 12px 14px;
    background: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 10px;
    font-size: 0.86rem;
  }
  .toc a {
    color: var(--fg);
    text-decoration: none;
    padding: 3px 9px;
    border-radius: 6px;
    background: var(--card);
    border: 1px solid var(--border);
  }
  .toc a:hover { border-color: var(--accent); color: var(--accent); }

  /* Headings & Prose */
  h2 {
    font-size: 1.35rem;
    line-height: 1.3;
    margin: 44px 0 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
    letter-spacing: -0.01em;
  }
  h3 {
    font-size: 1.05rem;
    line-height: 1.35;
    margin: 24px 0 10px;
  }
  p { margin: 10px 0 14px; }
  ul, ol { margin: 8px 0 16px; padding-left: 1.4rem; }
  li { margin: 6px 0; }
  code {
    font-family: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
    font-size: 0.87em;
    background: var(--code-bg);
    padding: 0.12em 0.4em;
    border-radius: 5px;
  }
  strong { font-weight: 600; }

  /* Callouts & KPI Grid */
  .tldr {
    background: var(--accent-soft);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 16px 18px;
    margin: 0 0 22px;
  }
  .tldr p { margin: 0; }
  .tldr p + p { margin-top: 8px; }

  .callout {
    background: var(--subtle);
    border: 1px solid var(--border);
    border-left: 4px solid var(--warn);
    border-radius: 10px;
    padding: 13px 16px;
    margin: 16px 0 20px;
    font-size: 0.94rem;
  }
  .callout.good { border-left-color: var(--good); }
  .callout.accent { border-left-color: var(--accent); }
  .callout b { color: var(--fg); }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 0 0 28px;
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 15px;
    box-shadow: var(--shadow);
  }
  .kpi .val {
    font-size: 1.42rem;
    font-weight: 700;
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
    color: var(--accent);
  }
  .kpi.good .val { color: var(--good); }
  .kpi.purple .val { color: var(--purple); }
  .kpi.warn .val { color: var(--warn); }
  .kpi .lbl {
    margin-top: 5px;
    font-size: 0.84rem;
    font-weight: 600;
  }
  .kpi .sub {
    margin-top: 3px;
    font-size: 0.78rem;
    color: var(--muted);
    line-height: 1.4;
  }

  /* Diagrams */
  .figure {
    margin: 20px 0 24px;
    background: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 16px 12px;
    overflow-x: auto;
  }
  .figure svg {
    display: block;
    width: 100%;
    height: auto;
    min-width: 620px;
  }
  .figcaption {
    margin-top: 10px;
    font-size: 0.84rem;
    color: var(--muted);
    line-height: 1.45;
  }

  /* Tables */
  .table-wrap {
    overflow-x: auto;
    margin: 16px 0 20px;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.91rem;
    background: var(--card);
  }
  th, td {
    text-align: left;
    padding: 10px 13px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  tr:last-child td { border-bottom: 0; }
  th {
    background: var(--subtle);
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--muted);
    white-space: nowrap;
  }
  .num {
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .pill {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .pill.accent { background: var(--accent-soft); color: var(--accent); border-color: var(--border); }
  .pill.good { background: var(--good-soft); color: var(--good); border-color: var(--border); }
  .pill.warn { background: var(--warn-soft); color: var(--warn); border-color: var(--border); }
  .pill.purple { background: var(--purple-soft); color: var(--purple); border-color: var(--border); }

  /* Two-column cards */
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin: 16px 0 20px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px 16px;
  }
  .card h3 { margin: 0 0 8px; font-size: 0.98rem; }
  .card p:last-child, .card ul:last-child { margin-bottom: 0; }

  /* Interactive Decision Simulator */
  .sim-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    margin: 18px 0 24px;
  }
  .sim-title {
    font-size: 0.94rem;
    font-weight: 600;
    margin: 0 0 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .sim-controls {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 14px;
  }
  .sim-ctrl label {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    color: var(--muted);
    margin-bottom: 6px;
  }
  .sim-ctrl label b {
    color: var(--fg);
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }
  .sim-ctrl input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .sim-result {
    background: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .sim-path {
    font-weight: 700;
    font-size: 0.96rem;
  }
  .sim-explain {
    font-size: 0.88rem;
    color: var(--muted);
    margin-top: 3px;
  }

  /* Guard Grid */
  .guard-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin: 16px 0 20px;
  }
  .guard {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
    position: relative;
  }
  .guard-num {
    display: inline-grid;
    place-items: center;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: var(--accent);
    color: #ffffff;
    font-size: 0.76rem;
    font-weight: 700;
    margin-right: 7px;
    vertical-align: text-top;
  }
  .guard h4 {
    display: inline;
    font-size: 0.94rem;
    margin: 0;
  }
  .guard p {
    margin: 7px 0 0;
    font-size: 0.87rem;
    color: var(--muted);
    line-height: 1.5;
  }

  /* Formula block */
  .formula {
    background: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    margin: 12px 0 16px;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-size: 0.88rem;
    overflow-x: auto;
    line-height: 1.55;
  }

  footer {
    margin-top: 48px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
    color: var(--muted);
    font-size: 0.84rem;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  footer a { color: var(--accent); text-decoration: none; }

  @media (max-width: 720px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid-2, .guard-grid, .sim-controls { grid-template-columns: 1fr; }
    .topbar h1 { font-size: 1.48rem; }
  }
"""

_EXTRA_CSS = r"""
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

  /* Section 9 Before-vs-After comparison cards */
  .compare-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin: 18px 0 26px;
  }
  .compare-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent);
    border-radius: 10px;
    padding: 15px 17px;
    box-shadow: var(--shadow);
  }
  .compare-card.good { border-top-color: var(--good); }
  .compare-card.purple { border-top-color: var(--purple); }
  .compare-card.warn { border-top-color: var(--warn); }
  .compare-lbl {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .compare-vals {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    font-variant-numeric: tabular-nums;
  }
  .compare-vals .old-val {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--muted);
    text-decoration: line-through;
    opacity: 0.85;
  }
  .compare-vals .arrow {
    font-size: 1rem;
    color: var(--muted);
  }
  .compare-vals .new-val {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--accent);
    line-height: 1.15;
  }
  .compare-card.good .new-val { color: var(--good); }
  .compare-card.purple .new-val { color: var(--purple); }
  .compare-card.warn .new-val { color: var(--warn); }
  .compare-vals .unit {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--muted);
  }
  .compare-sub {
    margin-top: 7px;
    font-size: 0.84rem;
    color: var(--muted);
    line-height: 1.45;
  }
  .compare-sub strong { color: var(--fg); }

  /* Breakthrough cards */
  .breakthrough-card h3 {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
  }
  .breakthrough-card p {
    font-size: 0.9rem;
    line-height: 1.62;
    margin: 0;
  }
  .bt-badge {
    display: inline-grid;
    place-items: center;
    width: 24px;
    height: 24px;
    flex-shrink: 0;
    border-radius: 50%;
    font-size: 0.8rem;
    font-weight: 700;
    color: #ffffff;
    background: var(--accent);
  }
  .bt-badge.good { background: var(--good); }
  .bt-badge.purple { background: var(--purple); }
  .bt-badge.warn { background: var(--warn); }

  /* Collapsible appendix */
  .appendix-box {
    margin: 18px 0 28px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--subtle);
    padding: 12px 16px;
  }
  .appendix-box summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 0.94rem;
    color: var(--fg);
  }
  .appendix-body {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }
  .appendix-body h4 {
    margin: 12px 0 6px;
    font-size: 0.94rem;
    color: var(--fg);
  }
  @media (max-width: 720px) {
    .compare-grid { grid-template-columns: 1fr; }
  }
"""


# ---------------------------------------------------------------------------
# Page content: the WHOLE report explains the current strongest engine.
# ---------------------------------------------------------------------------

def _t(zh: str, en: str, tag: str = "span") -> str:
    return f'<{tag} class="lang-zh">{zh}</{tag}><{tag} class="lang-en">{en}</{tag}>'


def _bi(zh: str, en: str) -> str:
    return f'<div class="lang-zh">{zh}</div>\n<div class="lang-en">{en}</div>'


_ARROW_DEFS = """<defs>
  <marker id="{p}-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L8,5 L0,9 z" fill="var(--muted)"/></marker>
  <marker id="{p}-arr-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L8,5 L0,9 z" fill="var(--accent)"/></marker>
  <marker id="{p}-arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L8,5 L0,9 z" fill="var(--good)"/></marker>
  <marker id="{p}-arr-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L8,5 L0,9 z" fill="var(--purple)"/></marker>
</defs>"""


def _box(x, y, w, h, title, lines, color="border", soft=None, tcolor="fg"):
    fill = f"var(--{soft})" if soft else "var(--card)"
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="var(--{color})" stroke-width="1.6"/>']
    cx = x + w / 2
    ty = y + 22
    out.append(f'<text x="{cx}" y="{ty}" text-anchor="middle" fill="var(--{tcolor})" font-size="12.5" font-weight="700">{html.escape(title)}</text>')
    for i, ln in enumerate(lines):
        out.append(f'<text x="{cx}" y="{ty + 19 + i * 17}" text-anchor="middle" fill="var(--muted)" font-size="11.2">{html.escape(ln)}</text>')
    return "\n".join(out)


def _svg_pipeline(lang: str) -> str:
    z = lang == "zh"
    T = lambda a, b: a if z else b
    p = f"pl{lang}"
    s = [f'<svg viewBox="0 0 920 356" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{T("每一步出牌的四条决策通道", "Four decision channels for every move")}">', _ARROW_DEFS.format(p=p)]
    s.append(_box(8, 136, 134, 68, T("当前牌局", "Game State"), [T("生成全部合法走法", "list all legal moves")], "border"))
    s.append(_box(176, 120, 174, 100, "DouZero_ResNet", [T("~5 ms 给所有走法打分", "~5 ms scores all moves"), T("地主版经残局微调", "Landlord fine-tuned"), T("给出初筛排名", "on exact endgames")], "accent", "accent-soft", "accent"))
    s.append(f'<path d="M 142 150 L 160 38 L 448 38" fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#{p}-arr)"/>')
    s.append(f'<text x="148" y="84" text-anchor="end" fill="var(--muted)" font-size="11">{T("仅 1 种", "only 1")}</text>')
    s.append(_box(454, 8, 286, 60, T("通道 1：唯一合法走法", "Channel 1: Only One Legal Move"), [T("< 0.2 ms 直接出牌，零推理", "< 0.2 ms, no inference")]))
    s.append(f'<path d="M 350 144 L 398 112 L 448 112" fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#{p}-arr)"/>')
    s.append(f'<text x="398" y="86" text-anchor="middle" fill="var(--muted)" font-size="10.2">{T("预算 ≤ 0.05s", "budget ≤ 0.05s")}</text>')
    s.append(f'<text x="398" y="100" text-anchor="middle" fill="var(--muted)" font-size="10.2">{T("或领先 > 0.075", "or lead > 0.075")}</text>')
    s.append(_box(454, 82, 286, 60, T("通道 2：直觉秒出", "Channel 2: Instant Intuition"), [T("第 1 名遥遥领先，直接采用", "top move far ahead: play it")]))
    s.append(f'<path d="M 350 174 L 448 192" fill="none" stroke="var(--purple)" stroke-width="1.8" marker-end="url(#{p}-arr-p)"/>')
    s.append(f'<text x="400" y="171" text-anchor="middle" fill="var(--purple)" font-size="10.8" font-weight="600">{T("余牌 ≤ 22", "≤ 22 cards")}</text>')
    s.append(_box(454, 156, 286, 82, T("通道 3：C++17 残局精确求解", "Channel 3: C++17 Exact Endgame"), [T("猜牌采样 24–96 个世界逐一算死", "solve 24–96 sampled worlds exactly"), T("再用不完全信息推演复核分歧", "then re-check disagreements")], "purple", "purple-soft", "purple"))
    s.append(f'<path d="M 350 198 L 396 294 L 448 294" fill="none" stroke="var(--good)" stroke-width="1.8" marker-end="url(#{p}-arr-g)"/>')
    s.append(f'<text x="366" y="272" text-anchor="end" fill="var(--good)" font-size="10.8" font-weight="600">{T("中盘胜负接近", "close midgame")}</text>')
    s.append(_box(454, 252, 286, 94, T("通道 4：中盘 PIMC 搜索", "Channel 4: Midgame PIMC Search"), [T("神经猜牌 → 学生网络锁步推演", "belief net → student rollouts"), T("三阶段淘汰 + 偏差保护地板", "3-stage elimination + bias floor"), T("过 4 道门禁才推翻第 1 名", "4 guards before overriding #1")], "good", "good-soft", "good"))
    s.append(f'<path d="M 740 38 L 850 38 L 850 130" fill="none" stroke="var(--border)" stroke-width="1.4" marker-end="url(#{p}-arr)"/>')
    s.append(f'<path d="M 740 112 L 786 150" fill="none" stroke="var(--border)" stroke-width="1.4" marker-end="url(#{p}-arr)"/>')
    s.append(f'<path d="M 740 197 L 786 176" fill="none" stroke="var(--purple)" stroke-width="1.6" marker-end="url(#{p}-arr-p)"/>')
    s.append(f'<path d="M 740 298 L 850 298 L 850 212" fill="none" stroke="var(--good)" stroke-width="1.6" marker-end="url(#{p}-arr-g)"/>')
    s.append(_box(792, 134, 120, 74, T("最佳出牌", "Best Move"), [T("+ 实时胜率", "+ live win rate")], "accent"))
    s.append("</svg>")
    return "\n".join(s)


def _svg_belief(lang: str) -> str:
    z = lang == "zh"
    T = lambda a, b: a if z else b
    p = f"bl{lang}"
    s = [f'<svg viewBox="0 0 900 280" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{T("双轴 Transformer 猜牌", "Dual-Axis Transformer belief")}">', _ARROW_DEFS.format(p=p)]
    s.append(_box(10, 30, 188, 220, T("① 输入", "1. Inputs"), [T("我的手牌", "my hand"), T("已出的牌与“不要”", "plays and passes so far"), T("叫牌与加倍记录", "bidding and doubling"), T("底牌是否已打出", "which bottom cards are out"), T("各家剩余张数", "cards left per seat")], "accent", "accent-soft", "accent"))
    s.append(f'<path d="M 198 140 L 232 140" stroke="var(--accent)" stroke-width="2" fill="none" marker-end="url(#{p}-arr-a)"/>')
    s.append(_box(238, 30, 250, 220, T("② 双轴注意力 Transformer", "2. Dual-Axis Transformer"), [T("时间轴：2 层历史自注意力", "time axis: 2 history self-attn layers"), T("（谁在什么时候出了什么）", "(who played what, when)"), T("点数轴：3 层“点数→历史”", "rank axis: 3 rank-to-history"), T("交叉注意力 + 点数自注意力", "cross-attn + rank self-attn"), T("（15 个点数互相制约）", "(the 15 ranks constrain each other)"), T("仅 2.46 MB，约 8 ms 采样 96 个世界", "2.46 MB; ~8 ms for 96 worlds")], "good", "good-soft", "good"))
    s.append(f'<path d="M 488 140 L 522 140" stroke="var(--accent)" stroke-width="2" fill="none" marker-end="url(#{p}-arr-a)"/>')
    s.append(_box(528, 30, 190, 220, T("③ 从大到小逐点采样", "3. High-to-Low Sampling"), [T("大王 → 小王 → 2 → A", "Red Joker → Black Joker → 2 → A"), T("→ K → … → 3", "→ K → … → 3"), T("每一步都以前面结果", "each step conditions on"), T("为条件（自回归）", "earlier choices (autoregressive)"), T("先猜最关键的王和炸弹", "jokers and bombs first")], "purple", "purple-soft", "purple"))
    s.append(f'<path d="M 718 140 L 750 140" stroke="var(--accent)" stroke-width="2" fill="none" marker-end="url(#{p}-arr-a)"/>')
    s.append(_box(756, 30, 136, 220, T("④ 平行世界", "4. Worlds"), [T("100% 满足规则：", "always legal:"), T("牌副守恒", "deck conserved"), T("张数吻合", "exact hand sizes"), T("底牌锁在地主手", "bottom cards stay"), T("（未打出时）", "with the Landlord")], "border"))
    s.append("</svg>")
    return "\n".join(s)


def _svg_midgame(lang: str) -> str:
    z = lang == "zh"
    T = lambda a, b: a if z else b
    p = f"mg{lang}"
    s = [f'<svg viewBox="0 0 900 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{T("中盘 PIMC 搜索流程", "Midgame PIMC search flow")}">', _ARROW_DEFS.format(p=p)]
    items = [
        (T("1 筛选候选", "1. Shortlist"), [T("ResNet 选前几名", "ResNet picks top moves"), T("合法走法>8 种时", "if >8 legal moves,"), T("学生网络先筛 Top-8", "Student pre-filters Top-8")], "accent", "accent-soft", "accent"),
        (T("2 猜牌采样", "2. Sample Worlds"), [T("神经猜牌生成", "belief net deals"), T("每秒上百个", "100+ hidden-hand"), T("隐藏手牌世界", "worlds per second")], "good", "good-soft", "good"),
        (T("3 同世界推演", "3. Paired Rollouts"), [T("每个候选走法", "every candidate is"), T("在同一批世界里", "played in the same"), T("由学生网络打完", "worlds to the end")], "purple", "purple-soft", "purple"),
        (T("4 渐进淘汰", "4. Elimination"), [T("明显落后的走法", "clear losers are"), T("提前出局，", "dropped early;"), T("预算集中给前二名", "budget goes to top 2")], "warn", "warn-soft", "warn"),
        (T("5 统计门禁", "5. Safety Guards"), [T("证据足够才推翻", "override ResNet #1"), T("ResNet 第 1 名", "only with strong"), T("否则保底原选择", "statistical evidence")], "accent", None, "accent"),
    ]
    for i, (title, lines, color, soft, tc) in enumerate(items):
        x = 8 + i * 178
        s.append(_box(x, 40, 164, 124, title, lines, color, soft, tc))
        if i < len(items) - 1:
            s.append(f'<path d="M {x + 164} 102 L {x + 178} 102" stroke="var(--accent)" stroke-width="2" fill="none" marker-end="url(#{p}-arr-a)"/>')
    s.append(f'<text x="450" y="204" text-anchor="middle" fill="var(--muted)" font-size="11.2">{T("地主在推演末端（≤16 张且有人 ≤5 张）直接调用 C++ 精确残局；农民保持纯神经推演，避免两个农民“互相透视”。", "At the tail of rollouts (≤16 cards, someone ≤5) the Landlord calls the exact C++ solver; Farmers stay purely neural so they cannot “see” each other’s hands.")}</text>')
    s.append("</svg>")
    return "\n".join(s)


def _svg_endgame(lang: str) -> str:
    z = lang == "zh"
    T = lambda a, b: a if z else b
    p = f"eg{lang}"
    s = [f'<svg viewBox="0 0 900 260" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{T("C++ 残局求解与双重校验", "C++ endgame solver with double-check")}">', _ARROW_DEFS.format(p=p)]
    s.append(_box(8, 40, 178, 180, T("Python 调度", "Python Scheduler"), [T("猜牌采样世界：", "sample hidden worlds:"), T("先 24，不确定扩到 48，", "24, then 48 if unsure,"), T("极接近时扩到 96", "up to 96 when razor-close"), T("多线程并发，无 GIL", "multi-threaded, GIL-free")], "accent", "accent-soft", "accent"))
    s.append(f'<path d="M 186 130 L 214 130" stroke="var(--purple)" stroke-width="2" fill="none" marker-end="url(#{p}-arr-p)"/>')
    s.append('<rect x="220" y="20" width="470" height="220" rx="12" fill="var(--purple-soft)" stroke="var(--purple)" stroke-width="1.6"/>')
    s.append(f'<text x="455" y="44" text-anchor="middle" fill="var(--purple)" font-size="12.5" font-weight="700">{T("C++17 精确求解器（每线程算一个世界）", "C++17 exact solver (one world per thread)")}</text>')
    cards = [
        (T("紧凑牌局表示", "Compact State"), [T("15 档牌数压进", "15 rank counts packed"), T("64 位整数", "into a 64-bit integer"), T("精确算炸弹与春天", "exact bombs & spring")]),
        (T("Alpha-Beta 搜索", "Alpha-Beta Search"), [T("按阵营精确剪枝", "per-team bomb bounds"), T("零窗口阶梯加速", "null-window ladder"), T("置换表复用结论", "transposition table")]),
        (T("走法排序", "Move Ordering"), [T("先试“一手走完”", "try going out first"), T("记住历史好棋与", "remember killer and"), T("杀手走法", "historically good moves")]),
    ]
    for i, (title, lines) in enumerate(cards):
        x = 234 + i * 150
        s.append(_box(x, 60, 140, 160, title, lines, "border"))
    s.append(f'<path d="M 690 130 L 718 130" stroke="var(--purple)" stroke-width="2" fill="none" marker-end="url(#{p}-arr-p)"/>')
    s.append(_box(724, 40, 168, 180, T("双重校验", "Double-Check"), [T("仅在精确解与直觉", "only where exact search"), T("意见分歧的少数局面：", "disagrees with intuition:"), T("农民：推演否决“透视”妙手", "Farmer: veto telepathy moves"), T("地主：两种算法一致才改招", "Landlord: both must agree")], "good", "good-soft", "good"))
    s.append("</svg>")
    return "\n".join(s)


def _guard_grid(z: bool) -> str:
    items_zh = [
        ("样本门槛", "至少完成 24 个有效平行世界，才允许考虑推翻 ResNet 第 1 名。"),
        ("平均分反超", "挑战走法在同一批世界里的经典计分平均分，必须高于第 1 名。"),
        ("胜率不降", "不能为了追逐偶尔的炸弹翻倍而牺牲整体胜率。"),
        ("贝叶斯下置信界 > 0", "把观测到的优势向 ResNet 先验收缩（相当于 18 个虚拟世界）；用炸弹替换非炸弹时要求更严。"),
    ]
    items_en = [
        ("Minimum Evidence", "At least 24 valid parallel worlds must finish before ResNet’s top move can be challenged."),
        ("Higher Average Score", "The challenger must beat the top move in paired Classic scoring over the same worlds."),
        ("No Win-Rate Drop", "It may not trade overall win rate for an occasional bomb multiplier."),
        ("Bayesian Lower Bound > 0", "Observed gains are shrunk toward the ResNet prior (worth 18 virtual worlds); swapping in a bomb faces a stricter bar."),
    ]
    items = items_zh if z else items_en
    return '<div class="guard-grid">' + "".join(
        f'<div class="guard"><span class="guard-num">{i + 1}</span><h4>{a}</h4><p>{b}</p></div>' for i, (a, b) in enumerate(items)
    ) + "</div>"


def _section_pipeline() -> str:
    sim = """
  <div class="sim-box">
    <div class="sim-title">
      <span>__SIM_TITLE__</span>
      <span class="pill accent" id="simTag">—</span>
    </div>
    <div class="sim-controls">
      <div class="sim-ctrl"><label for="slTotal">__L_TOTAL__ <b id="valTotal">36</b></label><input id="slTotal" type="range" min="6" max="54" value="36"></div>
      <div class="sim-ctrl"><label for="slBudget">__L_BUDGET__ <b id="valBudget">1.0 s</b></label><input id="slBudget" type="range" min="0" max="10" step="0.5" value="1.0"></div>
      <div class="sim-ctrl"><label for="slGap">__L_GAP__ <b id="valGap">0.030</b></label><input id="slGap" type="range" min="0" max="0.15" step="0.005" value="0.030"></div>
    </div>
    <div class="sim-result"><div><div class="sim-path" id="simPath"></div><div class="sim-explain" id="simExplain"></div></div></div>
  </div>"""
    sim_zh = sim.replace("__SIM_TITLE__", "交互试玩：拖动牌局条件，看引擎会走哪条通道").replace("__L_TOTAL__", "三家总余牌").replace("__L_BUDGET__", "思考预算").replace("__L_GAP__", "ResNet 第 1、2 名分差")
    sim_en = sim.replace("__SIM_TITLE__", "Try it: drag the sliders to see which channel the engine takes").replace("__L_TOTAL__", "Cards left (all seats)").replace("__L_BUDGET__", "Thinking budget").replace("__L_GAP__", "ResNet #1 vs #2 gap")
    # Only one simulator is live: ids must be unique, so the English copy uses suffixed ids.
    sim_en = sim_en.replace('id="slTotal"', 'id="slTotalEn"').replace('id="slBudget"', 'id="slBudgetEn"').replace('id="slGap"', 'id="slGapEn"').replace('for="slTotal"', 'for="slTotalEn"').replace('for="slBudget"', 'for="slBudgetEn"').replace('for="slGap"', 'for="slGapEn"').replace('id="valTotal"', 'id="valTotalEn"').replace('id="valBudget"', 'id="valBudgetEn"').replace('id="valGap"', 'id="valGapEn"').replace('id="simTag"', 'id="simTagEn"').replace('id="simPath"', 'id="simPathEn"').replace('id="simExplain"', 'id="simExplainEn"')
    zh = f"""
  <p>斗地主每一步的难度极不均匀：有时只剩一种合法出法；有时第一名遥遥领先，根本不必犹豫；中盘要推演未来十几手；残局十几张牌则是“一步错、满盘输”的精确算杀。所以引擎不会一刀切，而是让<strong>每一步出牌自动选择四条通道之一</strong>：</p>
  <div class="figure">{_svg_pipeline("zh")}<div class="figcaption">图 1：每一步出牌的决策总览。输出里的 <code>strategy_used</code> 字段会如实告诉你这一步走了哪条通道。</div></div>
  {sim_zh}"""
    en = f"""
  <p>Not every move deserves the same effort: sometimes only one legal play exists; sometimes the top move is miles ahead; the midgame rewards simulating many moves ahead; and a 15-card endgame is exact tactics where one slip loses the game. So every move automatically routes through <strong>one of four channels</strong>:</p>
  <div class="figure">{_svg_pipeline("en")}<div class="figcaption">Figure 1: Decision overview for every move. The <code>strategy_used</code> field in the output reports which channel actually ran.</div></div>
  {sim_en}"""
    return f"""
  <h2 id="pipeline">{_t("1. 整体决策流水线：一步棋是怎么算出来的？", "1. The Decision Pipeline: How One Move Is Computed")}</h2>
  {_bi(zh, en)}
"""


def _section_models() -> str:
    zh = """
  <p>当前最强版本由<strong>五个神经网络</strong>分工协作，总体积约 <strong>14 MB</strong>，全部在普通 CPU 上运行。除了作为地基的原版 <code>DouZero_ResNet</code>，其余网络都是我们用自博弈数据训练的，不需要任何外部人类牌谱。</p>
  <div class="table-wrap"><table>
    <thead><tr><th>模型</th><th>大小 / 速度</th><th>在引擎里负责什么</th></tr></thead>
    <tbody>
      <tr><td><strong>DouZero_ResNet</strong><br><small style="color:var(--muted)">原版地基，永不改动</small></td><td class="num">~5 ms / 步</td><td><strong>直觉与初筛：</strong>给所有合法走法打分，决定谁进入搜索，并作为“推翻它必须有证据”的默认选择。</td></tr>
      <tr><td><strong>地主残局微调 ResNet</strong></td><td class="num">同 ResNet，零额外耗时</td><td><strong>残局直觉：</strong>用 5.8 万局 C++ 精确残局结果监督微调的地主版本，让地主在残局前的判断更贴近“算死”的答案。</td></tr>
      <tr><td><strong>双轴 Transformer 猜牌网络</strong></td><td class="num">2.46 MB / 96 世界约 8 ms</td><td><strong>猜对手的牌：</strong>取代手写规则，为中盘搜索与残局求解提供可信的隐藏手牌世界（详见第 3 节）。</td></tr>
      <tr><td><strong>双老师推演学生网络</strong></td><td class="num">6.2 MB / 约 4.7 ms 一局</td><td><strong>快速打完推演：</strong>同时向 ResNet（学怎么赢）与经典终局分（学炸弹、春天、加倍）学习，比旧版快约 2 倍且更强（详见第 4 节）。</td></tr>
      <tr><td><strong>叫牌网络 + 加倍网络</strong></td><td class="num">合计约 1.85 MB</td><td><strong>叫地主与加倍：</strong>取代旧版只看 17 张起手牌的粗糙评估，直接学习经典模式的连抢、炸弹、春天与 1×/2×/4× 加倍收益（详见第 7 节）。</td></tr>
    </tbody></table></div>
  <div class="callout accent"><b>实时胜率怎么来的？</b>走残局精确求解或中盘搜索时，胜率直接来自平行世界里的真实胜局占比；走直觉通道时，用校准过的 Sigmoid 曲线 <code>1 / (1 + exp(-12 · score))</code> 把 ResNet 分数换算成 0–100% 胜率。</div>
  <div class="callout"><b>为什么选 DouZero_ResNet 作地基？</b>我们先复现了 <code>DouZero</code>、<code>PerfectDou</code>、<code>AlphaDou</code> 三个开源项目并做了 400 局对称互换评测：<code>DouZero_ResNet</code> 以 54.0% 胜率击败 <code>PerfectDou</code>，而且是纯 PyTorch，能在 macOS 与 Linux 上直接跑。</div>"""
    en = """
  <p>The strongest version is a team of <strong>five neural networks</strong> (about <strong>14 MB</strong> in total), all running on a plain CPU. Apart from the original <code>DouZero_ResNet</code> foundation, every network was trained by us on self-play data — no human game logs required.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Model</th><th>Size / Speed</th><th>Role in the engine</th></tr></thead>
    <tbody>
      <tr><td><strong>DouZero_ResNet</strong><br><small style="color:var(--muted)">original foundation, never modified</small></td><td class="num">~5 ms / move</td><td><strong>Intuition and shortlist:</strong> scores every legal move, decides who enters the search, and is the default move that any override must beat with evidence.</td></tr>
      <tr><td><strong>Endgame-tuned Landlord ResNet</strong></td><td class="num">same as ResNet, zero extra latency</td><td><strong>Endgame intuition:</strong> a Landlord network fine-tuned on 58k exactly solved endgames, so its judgment before the endgame lines up with the “solved” answer.</td></tr>
      <tr><td><strong>Dual-Axis Belief Transformer</strong></td><td class="num">2.46 MB / ~8 ms for 96 worlds</td><td><strong>Reading opponents’ cards:</strong> replaces hand-written rules and supplies believable hidden-hand worlds to both midgame search and endgame solving (Section 3).</td></tr>
      <tr><td><strong>Dual-Teacher Rollout Student</strong></td><td class="num">6.2 MB / ~4.7 ms per game</td><td><strong>Finishing simulations fast:</strong> learns from ResNet (how to win) and from Classic final scores (bombs, spring, doubling); about 2× faster and stronger than the legacy network (Section 4).</td></tr>
      <tr><td><strong>Bidding Net + Doubling Net</strong></td><td class="num">about 1.85 MB total</td><td><strong>Calling and doubling:</strong> replace the old 17-card strength estimate with models trained directly on Classic call/rob chains, bombs, spring and 1×/2×/4× doubling (Section 7).</td></tr>
    </tbody></table></div>
  <div class="callout accent"><b>Where does the live win rate come from?</b> In exact endgames and midgame search it is the real share of won simulated worlds; on the intuition channel a calibrated sigmoid <code>1 / (1 + exp(-12 · score))</code> maps the ResNet score to 0–100%.</div>
  <div class="callout"><b>Why DouZero_ResNet as the foundation?</b> We reproduced <code>DouZero</code>, <code>PerfectDou</code> and <code>AlphaDou</code> and ran 400 symmetric games: <code>DouZero_ResNet</code> beat <code>PerfectDou</code> with a 54.0% win rate, and it is pure PyTorch that runs on both macOS and Linux.</div>"""
    return f"""
  <h2 id="models">{_t("2. 五个神经网络的分工", "2. The Five-Network Team")}</h2>
  {_bi(zh, en)}
"""


def _section_belief() -> str:
    zh = f"""
  <p>斗地主是不完全信息博弈：你只知道自己的牌和已经打出的牌，对手手里剩下几十张怎么分是未知的。搜索的质量几乎完全取决于<strong>“猜牌”猜得像不像真的</strong>——乱发牌会让 AI 担心根本不可能存在的威胁，也会漏掉真正的炸弹。</p>
  <div class="figure">{_svg_belief("zh")}<div class="figcaption">图 2：双轴 Transformer 猜牌。网络同时读懂“出牌的时间线”和“15 个点数之间的相互制约”，再按重要性从大到小逐点采样。</div></div>
  <div class="grid-2">
    <div class="card"><h3>为什么要换掉手写规则？</h3><p>初版靠手写“对手放过单 2 就扣分”来猜牌。我们在离线验证中发现，手工规则对故意憋牌、拆牌等骗招惩罚过重，整体猜牌准度甚至<strong>不如完全均匀随机</strong>；双轴 Transformer 直接从上千万步高水平对局中学会了真实的出牌节奏与牌型关联。</p></div>
    <div class="card"><h3>永远不会采样出“非法世界”</h3><p>无论网络怎么猜，采样都会被硬规则约束：牌副守恒、另外两家张数精确吻合、地主未打出的底牌必定在地主手里。网络只负责在合法范围内给出更像真的分布。</p></div>
    <div class="card"><h3>为什么逐点数、从大到小？</h3><p>大小王和炸弹对结局影响最大，所以先猜它们；后面的点数以前面的结果为条件，能自然表达“有大王就更可能有小王”这类相关性，比各点数独立预测明显更准。</p></div>
    <div class="card"><h3>实测效果</h3><p>相比完全随机猜牌，每个局面平均多获得约 <strong>4.4 bits</strong> 的信息；大王猜中率 <strong>70.4%</strong>（对手跳过单牌之后达 76.5%）。网络只有 2.46 MB，采样 96 个世界约 8 毫秒，占 1 秒预算不到 1%。</p></div>
  </div>
  <div class="callout">训练数据约 1,090 万个局面，来自高水平 ResNet 自博弈；先用混合数据预训练，再用高水平数据做第二阶段打磨。完整演进见第 8 节。</div>"""
    en = f"""
  <p>Dou Dizhu is an imperfect-information game: you see only your own hand and what has been played, not how the remaining dozens of cards are split. Search quality depends almost entirely on <strong>how realistic the guessed hands are</strong> — random deals make the AI fear threats that cannot exist and overlook real bombs.</p>
  <div class="figure">{_svg_belief("en")}<div class="figcaption">Figure 2: Dual-Axis Transformer belief model. It reads both the timeline of plays and the constraints among the 15 ranks, then samples ranks from most to least important.</div></div>
  <div class="grid-2">
    <div class="card"><h3>Why replace the hand-written rules?</h3><p>The original engine penalized hands with hand-coded pass rules. Offline evaluation revealed that those rigid penalties over-punished slow-plays and actually scored <strong>worse than uniform random</strong>; the Dual-Axis Transformer instead learns real tempo and shape correlations from over 10M high-skill states.</p></div>
    <div class="card"><h3>It can never sample an illegal world</h3><p>However the network guesses, sampling is bounded by hard rules: the deck is conserved, the two opponents’ hand sizes match exactly, and unplayed Landlord bottom cards stay in the Landlord’s hand. The network only decides which legal worlds are more plausible.</p></div>
    <div class="card"><h3>Why rank by rank, high to low?</h3><p>Jokers and bombs decide games, so they are guessed first; every later rank conditions on earlier choices, naturally capturing patterns like “holding the Red Joker makes the Black Joker more likely.” This beats predicting each rank independently.</p></div>
    <div class="card"><h3>Measured effect</h3><p>Versus random guessing, each state yields about <strong>4.4 bits</strong> of extra information; Red Joker accuracy is <strong>70.4%</strong> (76.5% right after an opponent passes a single). The network is 2.46 MB and samples 96 worlds in about 8 ms — under 1% of a 1-second budget.</p></div>
  </div>
  <div class="callout">Training used about 10.9M states from high-skill ResNet self-play: pre-trained on mixed data, then polished on high-skill data. See Section 8 for the full evolution.</div>"""
    return f"""
  <h2 id="belief">{_t("3. 猜牌：双轴 Transformer 怎样读懂对手的牌", "3. Card Reading: How the Dual-Axis Transformer Infers Opponents’ Hands")}</h2>
  {_bi(zh, en)}
"""


def _section_pimc() -> str:
    zh = f"""
  <p>不完全信息搜索最大的坑是<strong>“多算了几秒，反而比原版更弱”</strong>：早期原型里朴素的 PIMC（Perfect-Information Monte Carlo，先猜牌、再当作明牌推演）曾把棋力拖到 -0.900 Unit ADP。当前版本用下面这套设计，保证只变强、不退化：</p>
  <div class="figure">{_svg_midgame("zh")}<div class="figcaption">图 3：中盘搜索流程。所有候选走法在<strong>同一批世界</strong>里配对比较，抵消“这批牌好不好”的运气成分。</div></div>
  <div class="grid-2">
    <div class="card"><h3>双老师推演学生：既学赢，也学算分</h3><p>只向 ResNet 学习的网络只关心输赢，不懂经典模式里炸弹翻倍；于是我们让学生同时向两位老师学习：<strong>ResNet 教它怎么赢，经典终局分教它何时留炸弹、防春天</strong>。用近 600 万步局面蒸馏（Distillation）后，比旧版 DouZero-ADP 快约 2 倍，棋力还更强。</p></div>
    <div class="card"><h3>高分支预筛</h3><p>手牌多、领出走法超过 8 种时，直接用大网络逐个评估会浪费预算。引擎先让学生网络筛出前 8 名，再把宝贵的推演预算花在真正的竞争者上。</p></div>
    <div class="card"><h3>地主精确、农民纯神经</h3><p>推演末端，地主（一打二、没有队友）可以直接调用 C++ 精确残局；但农民如果也这样做，两个农民会像“互相看穿底牌”一样配合，得出现实中做不到的结论。所以农民保持纯神经推演。</p></div>
    <div class="card"><h3>三阶段淘汰与偏差保护地板</h3><p>候选走法分三批逐步淘汰明显落后者，把预算集中给前两名。同时给统计误差加一个“偏差下限”，防止推演速度翻倍后，把学生网络的微小偏差误当成确凿证据。</p></div>
  </div>
  <h3>四道统计门禁：全过才推翻 ResNet 第 1 名</h3>
  {_guard_grid(True)}
  <div class="formula">后验均值 = (M · 平均配对差 + 18 · 先验) / (M + 18)　　下置信界 = 后验均值 − z · 标准误　（用炸弹替代非炸弹时 z = 2.2，否则 1.85）</div>
  <p>直白地说：<strong>先验强度相当于 18 个虚拟世界</strong>。思考时间短、只跑了二三十个世界时，替代走法必须拿出压倒性证据才能说服引擎放弃 ResNet 的选择；预算充足时，真实推演证据自然占据主导。</p>"""
    en = f"""
  <p>The biggest trap in imperfect-information search is <strong>“thinking longer yet playing worse than the raw model.”</strong> Our earliest prototype — naive PIMC (Perfect-Information Monte Carlo: guess the hidden hands, then treat them as open) — dropped to -0.900 Unit ADP. The current design guarantees the search only helps:</p>
  <div class="figure">{_svg_midgame("en")}<div class="figcaption">Figure 3: Midgame search flow. Every candidate is compared in the <strong>same sampled worlds</strong>, cancelling out the luck of the deal.</div></div>
  <div class="grid-2">
    <div class="card"><h3>Dual-Teacher Student: learn to win and to score</h3><p>A network that imitates only ResNet cares about winning and ignores Classic bomb multipliers, so the student learns from two teachers: <strong>ResNet shows how to win, Classic final scores show when to keep bombs and avoid spring</strong>. Distilled on nearly 6M states, it is about 2× faster than the legacy DouZero-ADP and stronger.</p></div>
    <div class="card"><h3>High-branching pre-filter</h3><p>On leads with more than 8 legal moves, scoring everything with the big network wastes budget. The student first shortlists the top 8, so the precious rollout budget goes to real contenders.</p></div>
    <div class="card"><h3>Exact for the Landlord, neural for Farmers</h3><p>At the end of rollouts the solo Landlord can call the exact C++ solver. If Farmers did too, the two would cooperate as if they could see each other’s cards — conclusions impossible in a real game. So Farmers stay purely neural.</p></div>
    <div class="card"><h3>3-stage elimination and a bias floor</h3><p>Candidates that are clearly behind are dropped in three rounds, concentrating budget on the top two. A floor on statistical error also stops faster rollouts from mistaking tiny student bias for hard evidence.</p></div>
  </div>
  <h3>Four statistical guards: all must pass to override ResNet’s top move</h3>
  {_guard_grid(False)}
  <div class="formula">posterior mean = (M · mean paired gain + 18 · prior) / (M + 18)　　lower bound = posterior mean − z · standard error　(z = 2.2 when swapping in a bomb, otherwise 1.85)</div>
  <p>In plain words: <strong>the prior is worth 18 virtual worlds</strong>. With a short budget and only 20–30 worlds, an alternative move needs overwhelming evidence to overrule ResNet; with a generous budget, real simulation evidence naturally dominates.</p>"""
    return f"""
  <h2 id="pimc">{_t("4. 中盘搜索：怎样做到“只变强、不退化”", "4. Midgame Search: Getting Stronger Without Regressing")}</h2>
  {_bi(zh, en)}
"""


def _section_speed(ledger: dict[str, Any], worlds_new: float | None, worlds_old: float | None) -> str:
    wn = _fmt_int(worlds_new)
    wo = _fmt_int(worlds_old)
    zh = f"""
  <p>搜索强不强，很大程度取决于<strong>同样的 1 秒里能推演多少个世界</strong>。我们逐层优化了 CPU 推理栈：初版每秒约 {wo} 个世界，当前版本约 <strong>{wn}</strong> 个（单核 1 秒，最高达初版的 3 倍）。</p>
  <div class="grid-2">
    <div class="card"><h3>基础：锁步批处理（比逐局串行快 7–12 倍）</h3><ul>
      <li>所有平行世界从同一座位开始，每一手恰好轮到同一个座位，天然对齐，可以共享<strong>一次大批量推理</strong>。</li>
      <li>ResNet 的一维卷积展开成矩阵乘法；同一局的几十个动作共享一次状态编码。</li>
      <li>C++ 一次调用生成全部活跃对局的合法走法。</li></ul></div>
    <div class="card"><h3>新增：把剩下的瓶颈也搬进 C++</h3><ul>
      <li><strong>共享状态 ResNet</strong>：多个走法共用同一份状态计算，位级结果不变。</li>
      <li><strong>学生网络特征编码改写成 C++</strong>：零拷贝直接读取手牌，单次耗时从 0.58 毫秒降到 0.09 毫秒（快 6.7 倍），结果与 NumPy <strong>逐位一致</strong>，推演吞吐再提升约 28%。</li>
      <li><strong>高分支预筛</strong>让每秒推演世界数提升约 40%。</li></ul></div>
  </div>
  <div class="table-wrap"><table>
    <thead><tr><th>阶段</th><th>每秒推演世界数（单核 1 秒）</th><th>主要手段</th></tr></thead>
    <tbody>
      <tr><td>逐局串行（早期原型）</td><td class="num">约 14–23</td><td>Python 循环，每手一次小推理</td></tr>
      <tr><td>初版（锁步批处理）</td><td class="num">约 {wo}</td><td>批量推理 + C++ 走法生成</td></tr>
      <tr><td><strong>当前最强版本</strong></td><td class="num"><strong>约 {wn}（最高 125）</strong></td><td>共享状态 + 学生网络 C++ 编码 + 高分支预筛</td></tr>
    </tbody></table></div>
  <p style="color:var(--muted);font-size:0.88rem;">注：前两行来自不同机器与负载，仅作量级参考；“初版”与“当前”两行为同一台机器、同一套 400 局测试的实测值。</p>"""
    en = f"""
  <p>How strong the search is depends largely on <strong>how many worlds fit into the same second</strong>. We optimized the CPU inference stack layer by layer: the original engine simulated about {wo} worlds per second, while the current one reaches about <strong>{wn}</strong> (single core, 1 second; up to 3× the original).</p>
  <div class="grid-2">
    <div class="card"><h3>Foundation: lockstep batching (7–12× over per-game loops)</h3><ul>
      <li>All worlds start from the same seat, so each ply belongs to the same seat across worlds and can share <strong>one large batched inference</strong>.</li>
      <li>ResNet 1D convolutions are unrolled into matrix multiplications; dozens of actions in one game share one state encoding.</li>
      <li>One C++ call generates legal moves for every active game.</li></ul></div>
    <div class="card"><h3>New: moving the remaining bottlenecks into C++</h3><ul>
      <li><strong>Shared-state ResNet</strong>: candidate moves reuse one state computation, with bit-identical output.</li>
      <li><strong>Student feature encoding rewritten in C++</strong>: zero-copy reads of hands cut one call from 0.58 ms to 0.09 ms (6.7×), <strong>bit-exact</strong> with the NumPy version, adding about 28% rollout throughput.</li>
      <li><strong>High-branching pre-filter</strong> adds about 40% more worlds per second.</li></ul></div>
  </div>
  <div class="table-wrap"><table>
    <thead><tr><th>Stage</th><th>Worlds per second (1 core, 1 s)</th><th>Main technique</th></tr></thead>
    <tbody>
      <tr><td>Per-game loops (early prototype)</td><td class="num">about 14–23</td><td>Python loop, one tiny inference per move</td></tr>
      <tr><td>Original engine (lockstep batching)</td><td class="num">about {wo}</td><td>batched inference + C++ move generation</td></tr>
      <tr><td><strong>Current strongest engine</strong></td><td class="num"><strong>about {wn} (up to 125)</strong></td><td>shared state + C++ student encoding + high-branching pre-filter</td></tr>
    </tbody></table></div>
  <p style="color:var(--muted);font-size:0.88rem;">Note: the first row comes from a different machine and load and is indicative only; the “original” and “current” rows were measured on the same machine and the same 400-game test.</p>"""
    return f"""
  <h2 id="speed">{_t("5. 吞吐提升：CPU 推理加速栈", "5. Throughput: The CPU Inference Speed Stack")}</h2>
  {_bi(zh, en)}
"""


def _section_endgame() -> str:
    zh = f"""
  <p>当总余牌 <code>≤ 22</code> 张（或有人只剩 <code>≤ 5</code> 张且总余牌 <code>≤ 28</code>）时，斗地主从“概率博弈”变成<strong>精确战术算杀</strong>：差一手先后手就是全赢变全输。这里交给手写的 C++17 Alpha-Beta 求解器。</p>
  <div class="figure">{_svg_endgame("zh")}<div class="figcaption">图 4：残局求解器。每个线程在一个猜出来的世界里假设三家都走最优解，再跨世界取期望得分最高的走法。</div></div>
  <div class="grid-2">
    <div class="card"><h3>比初版快 11.2 倍</h3><ul><li>按阵营精确计算炸弹归属并剪枝；</li><li>零窗口搜索阶梯快速判断“能不能赢”；</li><li>记住历史好棋与杀手走法，更早剪枝。</li></ul><p>100 道残局题全部精确求解，常规残局只需几十毫秒；同时修复了四连飞机带牌型的一个合法走法 bug。</p></div>
    <div class="card"><h3>自适应世界数</h3><p>常规局面 24–48 个世界就收敛；只有当几个走法分数<strong>极其接近</strong>时，才扩大到 96 个分层采样的世界。平均耗时仍不到 100 毫秒，却不再像初版那样一律在 24 个世界停表。</p></div>
    <div class="card"><h3>农民“透视”误判与双重校验</h3><p>精确求解默认三家牌全明，农民有时会选出“只有看穿队友手牌才成立”的妙手，现实中反而吃亏。因此在精确解与直觉意见分歧的约 4% 局面里，用约 0.2 秒不完全信息推演复核：<strong>农民的分歧走法一旦明显更差就被否决</strong>；<strong>地主则需要两种算法都认同才改招</strong>。</p></div>
    <div class="card"><h3>计分与保底</h3><p>求解器精确计入炸弹与春天/反春天，Python 层再叠加各家 1×/2×/4× 加倍与封顶倍数。若分支太宽导致大量世界超时，引擎不会拿少数恰好算完的简单世界做决定，而是回退到中盘 PIMC，避免幸存者偏差。</p></div>
  </div>"""
    en = f"""
  <p>When the total cards left is <code>≤ 22</code> (or someone holds <code>≤ 5</code> and the total is <code>≤ 28</code>), Dou Dizhu turns from a probability game into <strong>exact tactics</strong>: one tempo decides between winning everything and losing everything. A hand-written C++17 Alpha-Beta solver takes over.</p>
  <div class="figure">{_svg_endgame("en")}<div class="figcaption">Figure 4: The endgame solver. Each thread solves one sampled world assuming all three seats play optimally, then the engine picks the move with the best expected score across worlds.</div></div>
  <div class="grid-2">
    <div class="card"><h3>11.2× faster than the original</h3><ul><li>per-team exact bomb-ownership bounds for pruning;</li><li>a null-window ladder that quickly answers “can this win?”;</li><li>remembered killer and historically good moves for earlier cutoffs.</li></ul><p>All 100 benchmark endgames solve exactly, routine endgames take tens of milliseconds, and a legal-move bug for four-plane-with-kickers shapes was fixed along the way.</p></div>
    <div class="card"><h3>Adaptive world count</h3><p>Routine positions converge with 24–48 worlds; only when candidate moves score <strong>razor-close</strong> does it expand to 96 stratified worlds. Average latency stays under 100 ms, and it no longer stops at a fixed 24 worlds like the original.</p></div>
    <div class="card"><h3>Farmer “telepathy” and the double-check</h3><p>Exact solving assumes all hands are visible, so Farmers can pick “brilliant” moves that only work if they see their partner’s cards — and lose in real games. In the ~4% of positions where exact search disagrees with intuition, a ~0.2-second imperfect-information check runs: <strong>a Farmer’s disputed move is vetoed if it is clearly worse</strong>, and <strong>a Landlord override needs both methods to agree</strong>.</p></div>
    <div class="card"><h3>Scoring and fallback</h3><p>The solver scores bombs and spring/anti-spring exactly; the Python layer then applies each seat’s 1×/2×/4× doubling and the multiplier cap. If a branch is so wide that many worlds time out, the engine does not decide from the few easy worlds that happened to finish — it falls back to midgame PIMC to avoid survivor bias.</p></div>
  </div>"""
    return f"""
  <h2 id="endgame">{_t("6. 残局：C++17 精确求解与防“透视”双重校验", "6. Endgame: Exact C++17 Solving with an Anti-Telepathy Double-Check")}</h2>
  {_bi(zh, en)}
"""


def _section_bid_system(bd_block: str) -> str:
    zh = """
  <p>叫地主和加倍同样走“先网络、后搜索”的路线：<strong>叫牌网络</strong>看 17 张起手牌，<strong>加倍网络</strong>看 20 张（含底牌）的牌力，两者都直接用 60 多万局经典模式自博弈的真实终局分训练，因此天然懂连抢、炸弹、春天与加倍。思考模式下再加两步：</p>
  <ul>
    <li><strong>贝叶斯叫牌：</strong>根据对手“叫”或“不叫”反推其牌力，对最多 512 个平行世界做似然加权，减少盲目抢地主。</li>
    <li><strong>学生加倍：</strong>用双老师学生网络模拟终局得分，评估 1×/2×/4× 的期望收益，并加入风险下置信界，避免在摇摆牌局里盲目超级加倍。</li>
  </ul>"""
    en = """
  <p>Bidding and doubling follow the same “network first, search second” route: a <strong>bidding network</strong> reads the 17-card opening hand and a <strong>doubling network</strong> reads the 20-card hand (with the bottom cards). Both are trained on real final scores from over 600k Classic self-play games, so they natively understand call/rob chains, bombs, spring and doubling. Thinking mode adds two steps:</p>
  <ul>
    <li><strong>Bayesian bidding:</strong> opponents’ calls and passes are used to infer their strength, likelihood-weighting up to 512 sampled worlds to curb blind robbing.</li>
    <li><strong>Student doubling:</strong> the Dual-Teacher Student simulates final scores to estimate the value of 1×/2×/4×, with a risk-aware lower bound so borderline hands are not recklessly super-doubled.</li>
  </ul>"""
    zh2 = """
  <h3>配套工程：给 Agent 和人类各一个窗口</h3>
  <div class="grid-2">
    <div class="card"><h3>窗口 1：给 Agent 的极简终端（<code>interactive</code>）</h3><ul><li>手牌、出牌历史、余牌张数、炸弹、底牌、撤销栈都由进程内的状态机维护，Agent 每回合只需输入另外两家的动作。</li><li>漏记“不要”、牌数超副、出不出合法压牌会被原子校验拦住，不会悄悄污染整局状态。</li><li>支持 <code>undo</code>、<code>me</code> 手动覆盖、<code>rethink 5.0</code> 临时加深思考、<code>sync</code> 强制同步手牌。</li></ul></div>
    <div class="card"><h3>窗口 2：给人类的实时看板（<code>watch</code>）</h3><ul><li>引擎通过“临时文件 + 原子替换”写出状态快照，看板只读快照，彼此零干扰。</li><li>实时显示 48 阶胜率曲线、前 4 名候选走法（搜索分 / 先验 / 胜率）、分色手牌与 15 档记牌器。</li></ul></div>
  </div>
  <div class="table-wrap"><table>
    <thead><tr><th>模块</th><th>职责</th></tr></thead>
    <tbody>
      <tr><td><code>cards.py</code> / <code>state.py</code></td><td>15 种牌型的生成与识别，经典计分（炸弹 + 春天 + 加倍封顶）</td></tr>
      <tr><td><code>models.py</code> / <code>rollout_student.py</code> / <code>bid_double_net.py</code></td><td>ResNet 与加速版推理、双老师学生网络、叫牌与加倍网络</td></tr>
      <tr><td><code>belief.py</code> / <code>belief_transformer_v2.py</code></td><td>硬约束 + 双轴 Transformer 猜牌采样</td></tr>
      <tr><td><code>rollout.py</code> · <code>cpp/endgame.cpp</code> / <code>endgame.py</code></td><td>锁步批处理推演；C++17 残局求解与批量走法、特征编码</td></tr>
      <tr><td><code>search.py</code></td><td>出牌 / 叫牌 / 加倍的总调度、四道门禁与双重校验</td></tr>
      <tr><td><code>session.py</code> / <code>ui.py</code></td><td>有状态交互引擎、原子快照与实时看板</td></tr>
    </tbody></table></div>"""
    en2 = """
  <h3>Supporting engineering: one window for the agent, one for the human</h3>
  <div class="grid-2">
    <div class="card"><h3>Window 1: minimal terminal for the agent (<code>interactive</code>)</h3><ul><li>Hands, play history, card counts, bombs, bottom cards and the undo stack live in an in-process state machine; the agent only types the other two seats’ actions each turn.</li><li>A forgotten pass, an impossible card count or an illegal beat is rejected atomically instead of silently corrupting the game.</li><li>Commands: <code>undo</code>, <code>me</code> to override a hand, <code>rethink 5.0</code> for deeper thinking, <code>sync</code> to force-sync.</li></ul></div>
    <div class="card"><h3>Window 2: live dashboard for the human (<code>watch</code>)</h3><ul><li>The engine writes snapshots through a temporary file plus atomic replace; the dashboard only reads snapshots, so the two never interfere.</li><li>Shows a 48-step win-rate curve, the top 4 candidates (search score / prior / win rate), color-coded hands and a 15-rank card counter.</li></ul></div>
  </div>
  <div class="table-wrap"><table>
    <thead><tr><th>Module</th><th>Responsibility</th></tr></thead>
    <tbody>
      <tr><td><code>cards.py</code> / <code>state.py</code></td><td>15 move types, generation and recognition; Classic scoring (bombs + spring + doubling cap)</td></tr>
      <tr><td><code>models.py</code> / <code>rollout_student.py</code> / <code>bid_double_net.py</code></td><td>ResNet and fast inference, Dual-Teacher Student, bidding and doubling networks</td></tr>
      <tr><td><code>belief.py</code> / <code>belief_transformer_v2.py</code></td><td>Hard constraints plus Dual-Axis Transformer belief sampling</td></tr>
      <tr><td><code>rollout.py</code> · <code>cpp/endgame.cpp</code> / <code>endgame.py</code></td><td>Lockstep batched rollouts; C++17 endgame solver, batched moves and feature encoding</td></tr>
      <tr><td><code>search.py</code></td><td>Top-level play / bid / double dispatch, the four guards and the double-check</td></tr>
      <tr><td><code>session.py</code> / <code>ui.py</code></td><td>Stateful interactive engine, atomic snapshots and the live dashboard</td></tr>
    </tbody></table></div>"""
    return f"""
  <h2 id="system">{_t("7. 经典模式叫地主、加倍与双窗口工程", "7. Classic Bidding, Doubling and the Two-Window Setup")}</h2>
  {_bi(zh, en)}
  {bd_block}
  {_bi(zh2, en2)}
"""


def _kpi_strip(ledger: dict[str, Any]) -> str:
    entries = ledger.get("experiments", [])
    acc = [e for e in entries if e.get("status") in ("baseline", "accepted")]
    latest = acc[-1]
    v0 = acc[0]
    t = latest.get("test200_vs_resnet") or {}
    runs = [t]
    if second := latest.get("test200_seed123"):
        runs.append(second)
    games = sum(r["games"] for r in runs)
    adp = _fmt_signed(sum(r["overall_unit_adp"] for r in runs) / len(runs), 2)
    wp = sum(r["overall_wp"] for r in runs) / len(runs)
    wp_s = f"{round(100 * wp)}%" if wp is not None else "—"
    w_new = (t.get("telemetry") or {}).get("avg_pimc_worlds")
    w_old = ((v0.get("test200_vs_resnet") or {}).get("telemetry") or {}).get("avg_pimc_worlds")
    bd = ([e for e in acc if e.get("bid_double_test500")] or [None])[-1]
    fd = (((bd or {}).get("bid_double_test500") or {}).get("fast") or {}).get("doubling") or {}
    dbl = _fmt_signed(fd.get("on_unit_adp"), 2)
    dbl_old = _fmt_signed(fd.get("off_unit_adp"), 2)
    w_rng = f"{_fmt_int(w_new)}–125" if w_new else "—"
    return f"""
  <section class="kpi-grid" aria-label="KPIs">
    <div class="kpi good"><div class="val">{adp}</div>
      <div class="lbl">{_t("每局平均净胜分", "Average Net Score per Game")}</div>
      <div class="sub">{_t(f"对战原版 ResNet，同一回归集共 {games} 局，胜率约 {wp_s}", f"vs raw ResNet, {games} games on the same regression suite, about {wp_s} win rate")}</div></div>
    <div class="kpi purple"><div class="val">{w_rng}</div>
      <div class="lbl">{_t("每秒推演世界数", "Worlds Simulated per Second")}</div>
      <div class="sub">{_t(f"单核 1 秒思考；初版仅 {_fmt_int(w_old)}", f"1 core, 1 s of thinking; the original managed {_fmt_int(w_old)}")}</div></div>
    <div class="kpi"><div class="val">+4.44 bits</div>
      <div class="lbl">{_t("猜牌信息增益", "Card-Reading Information Gain")}</div>
      <div class="sub">{_t("相对随机猜牌每个局面多获得的信息；大王猜中率 70.4%", "extra information per state vs random guessing; Red Joker accuracy 70.4%")}</div></div>
    <div class="kpi warn"><div class="val">{dbl}</div>
      <div class="lbl">{_t("经典加倍每局净得分", "Classic Doubling Score per Game")}</div>
      <div class="sub">{_t(f"500 副未见过的牌；初版为 {dbl_old}", f"500 unseen deals; the original scored {dbl_old}")}</div></div>
  </section>"""


def render(ledger_path: Path, out_path: Path) -> None:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = ledger.get("experiments", [])
    accepted = [e for e in entries if e.get("status") in ("baseline", "accepted")]
    v0 = accepted[0]
    latest = accepted[-1]
    cur_ver = html.escape(latest["version"])
    latest_tag = html.escape(latest.get("git_tag", cur_ver))
    cur_t = latest.get("test200_vs_resnet") or {}
    w_new = (cur_t.get("telemetry") or {}).get("avg_pimc_worlds")
    w_old = ((v0.get("test200_vs_resnet") or {}).get("telemetry") or {}).get("avg_pimc_worlds")

    section_8, bd_block = _build_autoresearch_section(ledger)

    css = _BASE_CSS + _EXTRA_CSS
    head = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta name="robots" content="noindex">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>doudizhu-ai 当前最强算法解析 / Current Strongest Algorithm</title>
<script>
(function () {{
  try {{
    var th = localStorage.getItem("ddz_report_theme");
    if (th === "light" || th === "dark") document.documentElement.setAttribute("data-theme", th);
    var lg = localStorage.getItem("ddz_report_lang");
    document.documentElement.setAttribute("data-lang", lg === "en" ? "en" : "zh");
  }} catch (e) {{ document.documentElement.setAttribute("data-lang", "zh"); }}
}})();
</script>
<style>
{css}
</style>
</head>
<body>
<main>
  <header class="topbar">
    <div>
      <h1>{_t("doudizhu-ai 当前最强算法解析", "doudizhu-ai: The Current Strongest Algorithm")}</h1>
      <p class="subtitle">{_t("把开源斗地主“直觉网络”变成纯 CPU 可跑的 Test-Time Search 引擎：神经猜牌 + 双老师推演学生 + C++ 残局精确求解", "Turning an open-source Dou Dizhu intuition network into a CPU-native Test-Time Search engine: neural card reading, a Dual-Teacher rollout student and exact C++ endgame solving")}</p>
      <div class="meta-row">
        <span>{_t("仓库：", "Repo: ")}<a href="https://github.com/xingjian-zhang/doudizhu-ai-cli" target="_blank" rel="noopener">xingjian-zhang/doudizhu-ai-cli</a></span>
        <span>{_t(f"当前版本：{cur_ver}（<code>{latest_tag}</code>）", f"Version: {cur_ver} (<code>{latest_tag}</code>)")}</span>
        <span>{_t("规则：经典斗地主（叫/抢 + 炸弹 + 春天 + 1×/2×/4× 加倍）", "Rules: Classic Dou Dizhu (call/rob, bombs, spring, 1×/2×/4× doubling)")}</span>
        <span>{_t("运行环境：macOS 与 Linux，纯 CPU", "Runs on macOS and Linux, CPU only")}</span>
      </div>
    </div>
    <div class="top-actions">
      <button class="lang-btn" id="langBtn" type="button" aria-label="Switch language">EN | 中文</button>
      <button class="theme-btn" id="themeBtn" type="button" aria-label="Toggle theme">切换明暗</button>
    </div>
  </header>

  <nav class="toc lang-zh" aria-label="目录">
    <a href="#pipeline">1. 决策流水线</a><a href="#models">2. 五个神经网络</a><a href="#belief">3. 神经猜牌</a><a href="#pimc">4. 中盘搜索</a>
    <a href="#speed">5. 吞吐提升</a><a href="#endgame">6. 残局求解</a><a href="#system">7. 叫牌加倍与工程</a>
    <a href="#autoresearch" style="border-color:var(--good);color:var(--good);font-weight:600;">8. 从初版到最强的演进</a>
  </nav>
  <nav class="toc lang-en" aria-label="Table of Contents">
    <a href="#pipeline">1. Pipeline</a><a href="#models">2. Five Networks</a><a href="#belief">3. Card Reading</a><a href="#pimc">4. Midgame Search</a>
    <a href="#speed">5. Throughput</a><a href="#endgame">6. Endgame</a><a href="#system">7. Bidding &amp; Engineering</a>
    <a href="#autoresearch" style="border-color:var(--good);color:var(--good);font-weight:600;">8. Evolution to the Strongest</a>
  </nav>

  <section class="tldr">
    <p class="lang-zh"><strong>一句话：</strong>最强的开源斗地主模型 <code>DouZero_ResNet</code> 只有约 5 毫秒的“直觉”，多给它思考时间也不会变强。<code>doudizhu-ai</code> 在它之上加了三层：用<strong>神经网络猜对手的牌</strong>，用<strong>双老师学生网络</strong>快速推演未来，并在残局用 <strong>C++ 精确算死</strong>——把 1 秒的思考时间实实在在地变成胜率。<br><small style="color:var(--muted)">指标说明：<b>Unit ADP</b> 是“每局平均净胜分”，正值代表赢过原版模型；所有对局都公平对称——同一副牌双方互换地主和农民各打一局。</small></p>
    <p class="lang-en"><strong>In one sentence:</strong> the strongest open-source Dou Dizhu model, <code>DouZero_ResNet</code>, has only a ~5 ms “intuition” — extra thinking time does not make it stronger. <code>doudizhu-ai</code> adds three layers on top: a <strong>neural network that reads opponents’ cards</strong>, a <strong>Dual-Teacher student network</strong> that simulates the future quickly, and <strong>exact C++ solving</strong> in the endgame — turning one second of thinking into real win rate.<br><small style="color:var(--muted)">Metric note: <b>Unit ADP</b> is the average net score per game; positive means beating the raw model. Every comparison is symmetric — each deal is played twice with Landlord and Farmer sides swapped.</small></p>
  </section>
  {_kpi_strip(ledger)}
{_section_pipeline()}
{_section_models()}
{_section_belief()}
{_section_pimc()}
{_section_speed(ledger, w_new, w_old)}
{_section_endgame()}
{_section_bid_system(bd_block)}
{section_8}
  <footer>
    <span>{_t(f"doudizhu-ai 技术报告 · 初版 <code>v0.0</code> → 当前最强 <code>{cur_ver}</code>", f"doudizhu-ai report · original <code>v0.0</code> → current strongest <code>{cur_ver}</code>")}</span>
    <span><a href="https://github.com/xingjian-zhang/doudizhu-ai-cli" target="_blank" rel="noopener">GitHub: xingjian-zhang/doudizhu-ai-cli</a></span>
  </footer>
</main>
<script>
{_PAGE_JS}
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(head, encoding="utf-8")
    print(f"Rendered artifact to {out_path} ({len(head):,} bytes)")


_PAGE_JS = r"""
(function () {
  var themeBtn = document.getElementById("themeBtn");
  var langBtn = document.getElementById("langBtn");
  function currentTheme() {
    var a = document.documentElement.getAttribute("data-theme");
    if (a === "dark" || a === "light") return a;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function currentLang() { return document.documentElement.getAttribute("data-lang") === "en" ? "en" : "zh"; }
  function updateButtons() {
    var t = currentTheme(), l = currentLang();
    themeBtn.textContent = l === "en" ? (t === "dark" ? "Light" : "Dark") : (t === "dark" ? "切到浅色" : "切到深色");
    langBtn.textContent = l === "en" ? "中文" : "EN";
    document.documentElement.lang = l === "en" ? "en" : "zh-CN";
  }
  themeBtn.addEventListener("click", function () {
    var next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("ddz_report_theme", next); } catch (e) {}
    updateButtons();
  });
  langBtn.addEventListener("click", function () {
    var next = currentLang() === "en" ? "zh" : "en";
    document.documentElement.setAttribute("data-lang", next);
    try { localStorage.setItem("ddz_report_lang", next); } catch (e) {}
    updateButtons();
  });
  updateButtons();

  var S = {
    zh: {
      cards: " 张", fast: "通道 2：直觉秒出", fastE: "思考预算 ≤ 0.05 秒，直接采用 ResNet 约 5 毫秒的第 1 名，不做任何搜索。",
      eg: "通道 3：C++17 残局精确求解", egE: function (n) { return "三家总余牌 " + n + " ≤ 22，对猜出的世界逐一精确算杀，并在意见分歧时用不完全信息推演复核（超时过多则回退中盘搜索）。"; },
      conf: "通道 2：直觉遥遥领先", confE: function (g) { return "ResNet 第 1 名领先第 2 名 " + g + "（> 0.075），没有竞争对手，省下预算直接出牌。"; },
      pimc: "通道 4：中盘 PIMC 搜索", pimcE: function (n, g, b) { return "余牌 " + n + " 张，前两名仅差 " + g + "，花 " + b + " 秒神经猜牌 + 学生网络推演，过 4 道统计门禁才推翻 ResNet 第 1 名。"; },
      tags: { fast: "直觉秒出", eg: "残局精确求解", conf: "直觉领先", pimc: "中盘搜索" }
    },
    en: {
      cards: " cards", fast: "Channel 2: Instant Intuition", fastE: "The budget is ≤ 0.05 s, so the engine plays ResNet’s ~5 ms top move with no search.",
      eg: "Channel 3: Exact C++17 Endgame", egE: function (n) { return n + " cards left (≤ 22): sampled worlds are solved exactly, disagreements are re-checked with imperfect-information rollouts (falls back to midgame search if too many time out)."; },
      conf: "Channel 2: Confident Intuition", confE: function (g) { return "ResNet’s top move leads #2 by " + g + " (> 0.075): no real rival, so the budget is saved and the move is played."; },
      pimc: "Channel 4: Midgame PIMC Search", pimcE: function (n, g, b) { return n + " cards left and the top two are only " + g + " apart: spend " + b + " s on neural card reading plus student rollouts, and override ResNet only after 4 statistical guards pass."; },
      tags: { fast: "Intuition", eg: "Exact Endgame", conf: "Confident", pimc: "Midgame Search" }
    }
  };
  function wire(sfx, lg) {
    var sl = document.getElementById("slTotal" + sfx);
    if (!sl) return;
    var sb = document.getElementById("slBudget" + sfx), sg = document.getElementById("slGap" + sfx);
    var vt = document.getElementById("valTotal" + sfx), vb = document.getElementById("valBudget" + sfx), vg = document.getElementById("valGap" + sfx);
    var tag = document.getElementById("simTag" + sfx), path = document.getElementById("simPath" + sfx), ex = document.getElementById("simExplain" + sfx);
    var T = S[lg];
    function refresh() {
      var n = parseInt(sl.value, 10), b = parseFloat(sb.value), g = parseFloat(sg.value);
      vt.textContent = n + T.cards; vb.textContent = b.toFixed(1) + " s"; vg.textContent = g.toFixed(3);
      tag.className = "pill";
      if (b <= 0.05) { tag.classList.add("warn"); tag.textContent = T.tags.fast; path.textContent = T.fast; ex.textContent = T.fastE; }
      else if (n <= 22) { tag.classList.add("purple"); tag.textContent = T.tags.eg; path.textContent = T.eg; ex.textContent = T.egE(n); }
      else if (g > 0.075) { tag.classList.add("accent"); tag.textContent = T.tags.conf; path.textContent = T.conf; ex.textContent = T.confE(g.toFixed(3)); }
      else { tag.classList.add("good"); tag.textContent = T.tags.pimc; path.textContent = T.pimc; ex.textContent = T.pimcE(n, g.toFixed(3), b.toFixed(1)); }
    }
    sl.addEventListener("input", refresh); sb.addEventListener("input", refresh); sg.addEventListener("input", refresh);
    refresh();
  }
  wire("", "zh");
  wire("En", "en");
})();
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", default=str(REPO_ROOT / "research" / "ledger.json"))
    parser.add_argument("--out", default="/tmp/doudizhu-ai-architecture.html")
    args = parser.parse_args()
    render(Path(args.ledger), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
