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
BASE_HTML_PATH = REPO_ROOT / "research" / "base_report.html"
ORIG_HTML_PATH = Path("/home/jimmyzxj/Projects/Public/artifacts/docs/doudizhu-ai-architecture/index.html")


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
        "fix_zh": "冻结原始搜索架构作为零退化起点，建立公平对称的独立留出测试集。",
        "fix_en": "Froze the original search engine as a zero-regression baseline with locked symmetric held-out benchmarks.",
        "gain_zh": "400 局留出测试 -0.005（胜率 49.5%），每秒推演 42 个世界",
        "gain_en": "-0.005 Unit ADP (49.5% WP) on 400-game held-out test; 42 worlds/s",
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
        "gain_zh": "留出测试跃升至 +0.138（胜率 53.8%），直接击败 v0.0（+0.130）",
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
        "gain_zh": "留出测试 +0.133（胜率 54.3%，17 胜 0 负），吞吐升至 58 世界/秒",
        "gain_en": "+0.133 Unit ADP (54.3% WP, 17W-0L) held-out; throughput rose to 58 worlds/s",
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
        "gain_zh": "留出测试跳升至 +0.168，残局耗时缩短 3 倍，吞吐达 74 世界/秒",
        "gain_en": "Held-out jumped to +0.168; endgame latency cut ~3x; 74 worlds/s",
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
        "gain_zh": "留出测试升至 +0.173，直面 v0.0 飙至 +0.305（12 胜 0 负）",
        "gain_en": "Held-out rose to +0.173; beat v0.0 directly by +0.305 (12W-0L)",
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
        "gain_zh": "留出测试破纪录 +0.190，吞吐大涨 42% 至 99 世界/秒",
        "gain_en": "New held-out record +0.190; throughput surged +42% to 99 worlds/s",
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
        "gain_zh": "留出测试飙至 +0.218（胜率 55.8%，23 胜 0 负），地主首次突破 50% 胜率",
        "gain_en": "Record +0.218 held-out (55.8% WP, 23W-0L); first >50% Landlord win rate",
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
        "gain_zh": "3,000 局直面 v2.8 五战全胜；400 局留出测试 +0.205（胜率 55.5%）",
        "gain_en": "Won 5 of 5 head-to-head runs (3,000 games) vs v2.8; +0.205 held-out (55.5% WP)",
    },
}


# Final champion headline: the ledger stores a single-seed run (+0.1575), but the
# honest final number is the mean of two independent seeds (800 games): +0.1575 / +0.2250.
HEADLINE_OVERRIDES: dict[str, dict[str, Any]] = {
    "v2.10": {"overall_unit_adp": 0.19125, "overall_wp": 0.549, "sweeps_2_0": 43, "splits_1_1": 353, "losses_0_2": 4},
}


def _apply_headline_overrides(ledger: dict[str, Any]) -> None:
    for e in ledger.get("experiments", []):
        ov = HEADLINE_OVERRIDES.get(e.get("version", ""))
        if ov and e.get("test200_vs_resnet"):
            t = dict(e["test200_vs_resnet"])
            t.update(ov)
            t["deal_pairs"] = f"{ov['sweeps_2_0']}W / {ov['splits_1_1']}D / {ov['losses_0_2']}L"
            e["test200_vs_resnet"] = t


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
                f"400 局留出测试 {_fmt_signed(t200.get('overall_unit_adp'))}"
                f"（胜率 {_fmt_pct(t200.get('overall_wp'))}）"
            )
        else:
            base["gain_zh"] = "见完整实验附录"
    if "gain_en" not in base:
        if t200:
            base["gain_en"] = (
                f"{_fmt_signed(t200.get('overall_unit_adp'))} Unit ADP "
                f"({_fmt_pct(t200.get('overall_wp'))} WP) on 400-game held-out test"
            )
        else:
            base["gain_en"] = "See full data appendix"

    base.setdefault("lesson_zh", entry.get("summary_zh", ""))
    base.setdefault("lesson_en", entry.get("summary_en", ""))
    return base


def _build_curve_svg(entries: list[dict[str, Any]], lang: str) -> str:
    """Build a clean, uncluttered SVG improvement curve showing accepted card-play
    milestones on the 400-game held-out test (200 unseen deals)."""
    pts = [
        e
        for e in entries
        if e.get("status") in ("baseline", "accepted")
        and not e.get("card_play_unchanged")
        and e.get("test200_vs_resnet")
    ]
    if not pts:
        return '<div class="callout">暂无留出评测数据 / No held-out benchmark data yet.</div>'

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
        "400 局独立留出测试演进曲线（每局平均净胜分 Unit ADP，越高越强）"
        if lang == "zh"
        else "400-Game Held-Out Test Progression (Unit ADP vs Raw ResNet — Higher is Better)"
    )
    baseline_lbl = (
        "原版 ResNet 水平线 (0.00)"
        if lang == "zh"
        else "Raw ResNet baseline (0.00)"
    )
    subtitle_note = (
        "仅展示出牌引擎的采纳版本；v2.0 与 v2.4 为独立叫牌/加倍升级，见下方专项表格"
        if lang == "zh"
        else "Accepted card-play milestones only; v2.0 & v2.4 upgraded bidding/doubling (see table below)"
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


def _build_autoresearch_section(ledger: dict[str, Any]) -> str:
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

    # Best peak held-out record across accepted versions (useful context if latest trades tiny single-seed variance for H2H win)
    t200_accepted = [e for e in accepted if (e.get("test200_vs_resnet") or {}).get("overall_unit_adp") is not None]
    peak_entry = max(t200_accepted, key=lambda x: x["test200_vs_resnet"]["overall_unit_adp"]) if t200_accepted else latest
    peak_t200 = peak_entry["test200_vs_resnet"]["overall_unit_adp"] if peak_entry else None
    peak_wp = peak_entry["test200_vs_resnet"]["overall_wp"] if peak_entry else None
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
            f"400 局留出 {_fmt_signed(t200.get('overall_unit_adp'))}（{_fmt_pct(t200.get('overall_wp'))}）"
            if t200 else "未通过留出检验"
        )
        res_en = (
            f"400-game held-out {_fmt_signed(t200.get('overall_unit_adp'))} ({_fmt_pct(t200.get('overall_wp'))})"
            if t200 else "Did not clear held-out check"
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

    return f"""
  <!-- SECTION 9: AUTO-RESEARCH EVOLUTION -->
  <h2 id="autoresearch">
    <span class="lang-zh">9. 自动研究演进：从初版 v0.0 到当前最强版本（{html.escape(cur_ver)}）</span>
    <span class="lang-en">9. Auto-Research Evolution: From Initial v0.0 to Current Best ({html.escape(cur_ver)})</span>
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

  <!-- Before vs After Hero Comparison Cards -->
  <section class="compare-grid" aria-label="v0.0 vs Strongest Engine Comparison">
    <div class="compare-card good">
      <div class="compare-lbl">
        <span class="lang-zh">独立留出测试（200 副未见过的牌 · 最新版为两次测试平均）</span>
        <span class="lang-en">Held-Out Test (200 Unseen Deals · latest = 2-run average)</span>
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

  <!-- Four Plain-Language Core Breakthroughs -->
  <h3>
    <span class="lang-zh">四个核心突破（用打牌语言讲清楚）</span>
    <span class="lang-en">Four Core Breakthroughs (In Plain Dou Dizhu Terms)</span>
  </h3>
  <div class="grid-2">
    <div class="card breakthrough-card">
      <h3><span class="bt-badge accent">1</span><span class="lang-zh">神经网络猜牌，取代手工规则</span><span class="lang-en">Neural Card Reading Replaces Hand-Crafted Rules</span></h3>
      <p class="lang-zh">
        <strong>原来卡在哪：</strong>初版靠工程师手写“对手不要单 2 就扣分”来猜暗牌，看不懂连牌、三带等隐蔽出牌节奏。<br>
        <strong>核心做法：</strong>用数百万局高水平自博弈训练双轴注意力 <code>Transformer</code> 猜牌网络，同时读懂“历史出牌时间线”和“15 个点数间的牌型关联”，并按从大牌到小牌逐点采样，100% 守住底牌和张数守恒。<br>
        <strong>实测效果：</strong>模型只有约 2 MB、耗时不到 2 毫秒，对手过单牌后猜中大王的准确率超过 <strong>75%</strong>，中盘和残局同步变强。
      </p>
      <p class="lang-en">
        <strong>Bottleneck:</strong> Hand-written pass penalties could not read subtle tempo or hidden card shapes like straights and bombs.<br>
        <strong>Upgrade:</strong> Trained a ~2 MB Dual-Axis <code>Transformer</code> on millions of high-skill self-play states to attend across both play history and card ranks, sampling high-cards-first under 100% hard deck and bottom-card rules.<br>
        <strong>Impact:</strong> Runs in under 2 ms on CPU, guesses the Red Joker with <strong>&gt;75% accuracy</strong> after a single pass, and lifts both midgame search and endgame solving.
      </p>
    </div>

    <div class="card breakthrough-card">
      <h3><span class="bt-badge good">2</span><span class="lang-zh">双老师推演学生，学会算“炸弹和翻倍”</span><span class="lang-en">Dual-Teacher Rollout Student Learns Bombs &amp; Multipliers</span></h3>
      <p class="lang-zh">
        <strong>原来卡在哪：</strong>中盘推演后半段原本用较弱的旧版快速网络，经常下臭棋带偏结果；如果只模仿强模型 <code>ResNet</code>，又会因为 <code>ResNet</code> 只管输赢、不懂炸弹翻倍而在经典模式吃亏。<br>
        <strong>核心做法：</strong>通过知识蒸馏（<code>Distillation</code>）用近 600 万步局面训练轻量级学生网络，同时向两位老师学——跟 <code>ResNet</code> 学怎么赢，跟经典模式终局分学何时留炸弹、防春天；并对地主主网络做精确残局微调。<br>
        <strong>实测效果：</strong>推演速度比旧网络快 <strong>2 倍以上</strong>且棋力反超，在 400 局独立测试中曾打出 <strong>23 胜 0 负</strong>的零败局纪录。
      </p>
      <p class="lang-en">
        <strong>Bottleneck:</strong> Legacy fast rollouts played weakly, while distilling from <code>ResNet</code> alone optimized win rate and ignored Classic bomb multipliers.<br>
        <strong>Upgrade:</strong> Trained a compact student via Dual-Teacher <code>Distillation</code> on ~6M states — learning winning play from <code>ResNet</code> and bomb/spring discipline from Classic terminal scores — paired with exact-endgame Landlord fine-tuning.<br>
        <strong>Impact:</strong> Over <strong>2× faster</strong> and stronger than legacy rollouts with zero extra latency, hitting a <strong>23W–0L</strong> unbeaten deal record on the 400-game test.
      </p>
    </div>

    <div class="card breakthrough-card">
      <h3><span class="bt-badge purple">3</span><span class="lang-zh">C++ 残局提速 11 倍，根治农民“透视”幻觉</span><span class="lang-en">11× Faster C++ Endgame &amp; Fixing Farmer "Telepathy"</span></h3>
      <p class="lang-zh">
        <strong>原来卡在哪：</strong>初版残局算杀偏慢，常在 24 个世界就停表；更隐蔽的是，把明牌残局直接塞进农民中盘推演时，两农民会像“互相看穿底牌”一样神仙配合，反而误导真实对局决策。<br>
        <strong>核心做法：</strong>重写 C++17 <code>Alpha-Beta</code> 残局核心（提速 <strong>11 倍</strong>），极胶着残局自动加量到 96 个世界；采用<strong>角色区分设计</strong>，只给单打独斗的地主开启推演末端精确残局，农民保持纯神经推演；叠加 C++ 零拷贝编码、三阶段淘汰与防过度自信的偏差保护地板。<br>
        <strong>实测效果：</strong>常规残局几十毫秒即可算完，单核 1 秒中盘推演吞吐冲到初版的 <strong>3 倍</strong>。
      </p>
      <p class="lang-en">
        <strong>Bottleneck:</strong> The initial C++ solver often capped out at 24 worlds, and plugging exact open-hand leaves into Farmer rollouts gave both Farmers unrealistic "telepathy."<br>
        <strong>Upgrade:</strong> Rewrote the C++17 <code>Alpha-Beta</code> core for an <strong>11× speedup</strong> (expanding razor-close endgames up to 96 worlds), enabled exact rollout leaves for the solo Landlord only, and added C++ zero-copy encoding, 3-stage elimination, and a rollout-bias floor.<br>
        <strong>Impact:</strong> Routine endgames solve in tens of milliseconds, and single-core 1s rollout throughput reached <strong>3×</strong> the original engine.
      </p>
    </div>

    <div class="card breakthrough-card">
      <h3><span class="bt-badge warn">4</span><span class="lang-zh">经典模式专属的叫地主与加倍引擎</span><span class="lang-en">Dedicated Classic Bidding &amp; Doubling Engine</span></h3>
      <p class="lang-zh">
        <strong>原来卡在哪：</strong>旧版叫牌网络只估 17 张起手牌的粗略胜率，看不懂翻开三张底牌后的牌型配合，也不算经典模式里的连抢、炸弹、春天与 1×/2×/4× 加倍期望。<br>
        <strong>核心做法：</strong>基于 60 多万局经典模式真实终局分，训练极轻量的 17 张叫牌网络与 20 张加倍网络（合计不到 2 MB）；在思考搜索时加入<strong>贝叶斯似然加权</strong>——根据对手叫或不叫反推牌力，再用双老师学生网络模拟终局得分。<br>
        <strong>实测效果：</strong>在 500 副未见过的牌上，快速与思考两档的叫牌、加倍全部 4 项指标均刷新纪录。
      </p>
      <p class="lang-en">
        <strong>Bottleneck:</strong> The legacy bidding model only estimated coarse 17-card strength, missing bottom-card synergy, bombs, spring bonuses, and 1x/2x/4x doubling economics.<br>
        <strong>Upgrade:</strong> Trained compact 17-card bidding and 20-card doubling nets (&lt;2 MB total) on 629k Classic games, enhanced with <strong>Bayesian likelihood-weighted</strong> search worlds and Dual-Teacher Student rollouts.<br>
        <strong>Impact:</strong> Set new records across all four fast and search bidding/doubling benchmarks on 500 unseen deals.
      </p>
    </div>
  </div>

  <!-- Clean Improvement Curve SVG -->
  <div class="figure">
    <div class="lang-zh">{svg_zh}</div>
    <div class="lang-en">{svg_en}</div>
    <div class="figcaption">
      <span class="lang-zh">图 8：自动研究版本演进曲线。所有版本均在未参与调参的 <strong>400 局独立留出测试（200 副未见过的牌）</strong> 上，以单核 1 秒/步对战原版 <code>DouZero_ResNet</code>。越高于 <code>0.00</code> 水平线，代表净胜分越高；最新版本为两个随机种子（共 800 局）的平均值，单次测试存在约 ±0.04 的波动{peak_note_zh}。</span>
      <span class="lang-en">Figure 8: Auto-research progression on the untouched <strong>400-game held-out test (200 unseen deals)</strong> at 1.0s/move on a single CPU core against raw <code>DouZero_ResNet</code>. Higher above the <code>0.00</code> baseline means larger net score gains. The latest version is averaged over two random seeds (800 games); a single run fluctuates by about ±0.04{peak_note_en}.</span>
    </div>
  </div>
{bd_main_block}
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
              <th>400 局留出测试 vs ResNet（± SE, t 值）</th>
              <th>留出副牌战绩</th>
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
              <th>400g Held-Out vs ResNet (± SE, t)</th>
              <th>Held-Out Pairs</th>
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
        <span class="lang-zh">D. 搜索运行遥测（400 局留出测试，单核 1.0 秒预算）</span>
        <span class="lang-en">D. Search Runtime Telemetry (400-Game Held-Out Test, 1.0s Single-Core Budget)</span>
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


def _build_en_sections_1_to_8(cur_ver: str, cur_t200: float | None, cur_wp: float | None, speed_mult: str) -> str:
    """Polished, complete, jargon-free English architecture guide for Sections 1-8
    matching the clarity and structure of the Chinese sections."""
    return f"""
  <section class="tldr lang-en">
    <p><strong>Core Idea in One Sentence:</strong> The strongest open-source Dou Dizhu neural network (<code>DouZero_ResNet</code>) only has a <strong>5 ms intuition</strong> — giving it 10 seconds to think does not make it play better. <code>doudizhu-ai</code> chains <strong>ResNet intuition</strong>, <strong>constraint-preserving card reading</strong>, <strong>lockstep batched PIMC rollouts</strong>, and a <strong>C++17 exact Alpha-Beta endgame solver</strong> into a pure-CPU <code>Test-Time Search</code> engine that turns 1–10 seconds of thinking time into real score gains.</p>
  </section>

  <div class="callout good lang-en" style="margin-top:-8px;">
    <b>Latest Progress (Updated to <code>{html.escape(cur_ver)}</code>):</b> Sections 1–8 explain the foundational architecture of the initial engine (<code>v0.0</code>). Through subsequent Auto-Research iterations, our strongest engine now reaches <strong>{_fmt_signed(cur_t200)} Unit ADP</strong> (<strong>{_fmt_pct(cur_wp)}</strong> win rate) on 400 unseen games with <strong>{speed_mult}</strong> rollout speed. <a href="#autoresearch" style="color:var(--good);font-weight:600;">Jump straight to Section 9: Auto-Research Evolution ↓</a>
  </div>

  <section class="kpi-grid lang-en" aria-label="Initial Architecture Highlights">
    <div class="kpi good">
      <div class="val">+0.175</div>
      <div class="lbl">Initial 20-Deal Pilot</div>
      <div class="sub">First v0.0 1s search check vs Raw ResNet (40 games); see Section 9 for 400-game scale</div>
    </div>
    <div class="kpi">
      <div class="val">7–12×</div>
      <div class="lbl">Batched Rollout Speedup</div>
      <div class="sub">Lockstep inference + C++ batch move generation (265–478 worlds/s on 4 cores)</div>
    </div>
    <div class="kpi purple">
      <div class="val">≤ 22 cards</div>
      <div class="lbl">Exact Endgame Line</div>
      <div class="sub">Triggers C++17 Alpha-Beta solve when ≤ 22 cards remain (or any player ≤ 5 &amp; total ≤ 28)</div>
    </div>
    <div class="kpi warn">
      <div class="val">Pure CPU</div>
      <div class="lbl">Self-Contained Engine</div>
      <div class="sub">Runs natively on macOS (Apple Silicon / Intel) and Linux with zero GPU required</div>
    </div>
  </section>

  <div class="lang-en">
    <h2 id="en-pipeline">1. End-to-End Decision Pipeline: How Each Move Is Computed</h2>
    <p>
      Not every turn in Dou Dizhu deserves the same compute: sometimes only one legal move exists (forced pass); sometimes the top move is miles ahead; midgame turns benefit from simulating future exchanges; and late endgames demand exact tactical calculation where one tempo slip flips a win into a loss. Every move therefore routes dynamically through <strong>four channels</strong>:
    </p>

    <div class="grid-2">
      <div class="card">
        <h3>Channel 1 · Instant Forced Move (&lt;0.2 ms)</h3>
        <p>When only a single legal play exists (typically a forced pass), the engine returns immediately without invoking any neural network.</p>
      </div>
      <div class="card">
        <h3>Channel 2 · Confident Intuition (~5 ms)</h3>
        <p><code>DouZero_ResNet</code> scores every legal move in ~5 ms. If the time budget is ≤ 0.05s or the #1 move leads #2 by more than 0.075, the engine plays it immediately.</p>
      </div>
      <div class="card">
        <h3>Channel 3 · C++17 Exact Endgame Solver</h3>
        <p>Once ≤ 22 total cards remain (or any seat holds ≤ 5 cards with ≤ 28 total), the engine samples plausible hidden hands and runs multi-threaded C++17 <code>Alpha-Beta</code> to solve exact bomb and spring outcomes.</p>
      </div>
      <div class="card">
        <h3>Channel 4 · Midgame Batched PIMC Search</h3>
        <p>On competitive midgame decisions, the engine simulates Top-K candidate moves across shared parallel worlds using lockstep batching, then applies 4 statistical safety guards before overriding the neural intuition.</p>
      </div>
    </div>

    <!-- Interactive Router Simulator (English) -->
    <div class="sim-box">
      <div class="sim-title">
        <span>Interactive Demo: Drag the game state sliders to see which channel triggers</span>
        <span class="pill accent" id="simTagEn">Midgame PIMC</span>
      </div>
      <div class="sim-controls">
        <div class="sim-ctrl">
          <label for="slTotalEn">Total Cards Left <b id="valTotalEn">36 cards</b></label>
          <input id="slTotalEn" type="range" min="6" max="54" value="36">
        </div>
        <div class="sim-ctrl">
          <label for="slBudgetEn">Thinking Budget <b id="valBudgetEn">1.0 s</b></label>
          <input id="slBudgetEn" type="range" min="0" max="10" step="0.5" value="1.0">
        </div>
        <div class="sim-ctrl">
          <label for="slGapEn">ResNet #1 vs #2 Gap <b id="valGapEn">0.030</b></label>
          <input id="slGapEn" type="range" min="0" max="0.15" step="0.005" value="0.030">
        </div>
      </div>
      <div class="sim-result">
        <div>
          <div class="sim-path" id="simPathEn">Channel 4: Midgame Batched PIMC Rollout</div>
          <div class="sim-explain" id="simExplainEn">Top moves are closely contested (gap ≤ 0.075), so the engine spends 1.0s simulating parallel worlds and checks 4 statistical guards before overriding ResNet #1.</div>
        </div>
      </div>
    </div>

    <h2 id="en-models">2. Three Open-Source Neural Networks &amp; Their Roles</h2>
    <p>
      Before building the search engine, we benchmarked the major open-source Dou Dizhu models (<code>DouZero</code>, <code>PerfectDou</code>, and <code>AlphaDou</code>) over 400 symmetric games. <code>DouZero_ResNet</code> came out ahead (54.0% win rate / +0.150 ADP over <code>PerfectDou</code>) while remaining pure PyTorch and portable across macOS and Linux.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Network</th><th>Architecture</th><th>Latency</th><th>Role in Initial Engine (v0.0)</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><code>DouZero_ResNet</code></td>
            <td>1D Residual Value Network</td>
            <td class="num">~5 ms</td>
            <td><strong>Intuition &amp; Opening Plies:</strong> Ranks all legal moves, provides the prior win-rate estimate, and guides the opening moves of hybrid rollouts.</td>
          </tr>
          <tr>
            <td><code>DouZero-ADP</code></td>
            <td>Compact LSTM + MLP</td>
            <td class="num">&lt; 1 ms</td>
            <td><strong>Fast Rollout Finisher:</strong> Finishes batched midgame simulations cheaply under exact Classic scoring. <em>(Later replaced by our faster, stronger Dual-Teacher Student in Section 9.)</em></td>
          </tr>
          <tr>
            <td><code>SLModel</code></td>
            <td>Supervised 17-Card Network</td>
            <td class="num">&lt; 1 ms</td>
            <td><strong>Bidding Prior:</strong> Scores initial 17-card hands and models opponent call/rob choices. <em>(Later upgraded with Classic-mode bidding &amp; doubling nets in Section 9.)</em></td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="en-belief">3. Reading Hidden Cards (Belief Sampling)</h2>
    <p>
      Dou Dizhu is an imperfect-information game: simulating against random shuffles makes the AI hallucinate impossible threats (such as assuming an opponent who passed on a single 2 still holds the Red Joker). The baseline belief module constructs realistic parallel worlds through a <strong>three-stage funnel</strong>:
    </p>
    <ol>
      <li><strong>100% Hard Deck &amp; Bottom-Card Constraints:</strong> Subtracts all seen cards from the 54-card deck, matches exact opponent card counts, and locks every unplayed Landlord bottom card in the Landlord's hand.</li>
      <li><strong>Soft Likelihood Scoring:</strong> Down-weights improbable hands based on opponent passes (while ignoring Farmer-to-Farmer cooperative passes), endgame urgency, and bidding strength.</li>
      <li><strong>Deadlock-Free Resampling:</strong> Uses Systematic Importance Resampling instead of hard rejection, so even deceptive slow-plays never cause zero valid samples. <em>(Upgraded to a Dual-Axis Belief Transformer in Section 9.)</em></li>
    </ol>

    <h2 id="en-pimc">4. Midgame PIMC Search &amp; Four Anti-Regression Guards</h2>
    <p>
      Naive imperfect-information search frequently plays <em>worse</em> than raw neural intuition (our earliest prototype dropped to <strong>-0.900 ADP</strong>) due to sampling variance, weaker rollout tails, and high-variance bombs. We eliminated regression by pairing every candidate move on the <strong>exact same sampled worlds</strong> (Common Random Numbers) and requiring four conditions before overriding ResNet #1:
    </p>
    <div class="guard-grid">
      <div class="guard">
        <span class="guard-num">1</span><h4>Minimum Evidence</h4>
        <p>At least 24 completed parallel worlds must finish before any override is even considered.</p>
      </div>
      <div class="guard">
        <span class="guard-num">2</span><h4>Higher Average Score</h4>
        <p>The challenger move must beat ResNet #1 in paired Classic average score across those shared worlds.</p>
      </div>
      <div class="guard">
        <span class="guard-num">3</span><h4>No Win-Rate Drop</h4>
        <p>The challenger must not sacrifice overall win rate just to chase a rare high-variance bomb payoff.</p>
      </div>
      <div class="guard">
        <span class="guard-num">4</span><h4>Bayesian Lower Confidence Bound &gt; 0</h4>
        <p>Observed paired gains are shrunk toward the ResNet prior (equivalent to 18 virtual worlds), with an even stricter bar when substituting a bomb for a non-bomb.</p>
      </div>
    </div>

    <h2 id="en-batching">5. 7–12× Speedup via Lockstep Batched Rollouts</h2>
    <p>
      Because every simulated world starts from the same active seat, every subsequent turn stays naturally synchronized across seats (Landlord → Down → Up). Instead of running hundreds of tiny single-game Python loops, the engine advances all active worlds together in lockstep: one C++ call generates all legal moves at once, and one large batched forward pass scores every active world simultaneously.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Budget / Concurrency (Apple M5)</th><th>Before Batching</th><th>After Lockstep Batching</th><th>Speedup</th></tr>
        </thead>
        <tbody>
          <tr><td>0.5s · 1 worker</td><td class="num">6–11 worlds</td><td class="num">70–128 worlds</td><td class="num"><strong>~11×</strong></td></tr>
          <tr><td>1.0s · 1 worker</td><td class="num">14–23 worlds</td><td class="num">152–261 worlds</td><td class="num"><strong>~11×</strong></td></tr>
          <tr><td>0.5s · 4 workers</td><td class="num">13–26 worlds</td><td class="num">123–226 worlds</td><td class="num"><strong>~9×</strong></td></tr>
          <tr><td>1.0s · 4 workers</td><td class="num">32–50 worlds</td><td class="num">265–478 worlds</td><td class="num"><strong>~9×</strong></td></tr>
        </tbody>
      </table>
    </div>

    <h2 id="en-endgame">6. C++17 Exact Alpha-Beta Endgame Solver</h2>
    <p>
      When 22 or fewer cards remain, Dou Dizhu becomes an exact tactical puzzle. A dedicated zero-global-state C++17 solver runs one parallel world per CPU thread (releasing Python's GIL via <code>ctypes</code>), packing all 15 card ranks into a 64-bit integer with a Zobrist transposition table and heuristic move ordering. It computes exact bomb and spring scores, and automatically falls back to midgame PIMC if wide branching causes too many worlds to time out (avoiding survivor bias).
    </p>

    <h2 id="en-system">7. Bidding, Doubling &amp; Dual-Window Engineering</h2>
    <div class="grid-2">
      <div class="card">
        <h3>Bidding &amp; Risk-Aware Doubling</h3>
        <p>Supports both Classic (call/rob/pass) and Score (0/1/2/3) rules. Evaluates 1x/2x/4x doubling with lower-confidence-bound risk control so borderline hands are not recklessly super-doubled.</p>
      </div>
      <div class="card">
        <h3>Agent CLI + Human Watch HUD</h3>
        <p>Keeps deterministic card counting inside a stateful session with atomic validation, while exporting snapshots via atomic file replacement so a live Rich terminal dashboard can render win-rate curves and card trackers with zero interference to automated agents.</p>
      </div>
    </div>

    <h2 id="en-training">8. Four Trainable Neural Upgrade Directions (Self-Play Only)</h2>
    <p>
      Every neural upgrade below requires <strong>zero external human game logs</strong> — all training data comes from self-play using the engine itself. All four directions have now been implemented and verified in <strong>Section 9</strong> below:
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Priority</th><th>Upgrade Module</th><th>Training Paradigm</th><th>Core Payoff</th></tr>
        </thead>
        <tbody>
          <tr><td><span class="pill good">1 · Highest ROI</span></td><td><strong>Neural Belief Model</strong></td><td>Supervised cross-entropy on god-view self-play</td><td>Replaces hand-crafted card reading rules; boosts both midgame search and exact endgame solving</td></tr>
          <tr><td><span class="pill accent">2 · Fast Win</span></td><td><strong>Classic Bid &amp; Double Nets</strong></td><td>Supervised regression on Classic terminal scores</td><td>Captures call/rob chains, bombs, spring bonuses, and 1x/2x/4x doubling economics</td></tr>
          <tr><td><span class="pill accent">3 · High Speed</span></td><td><strong>Distilled Rollout Student</strong></td><td>Dual-Teacher knowledge distillation</td><td>Faster and stronger than legacy ADP while staying aligned with Classic bomb multipliers</td></tr>
          <tr><td><span class="pill warn">4 · Highest Ceiling</span></td><td><strong>Endgame Fine-Tuned Prior</strong></td><td>Exact-endgame supervised fine-tuning</td><td>Sharpens Landlord endgame judgment with zero added inference latency</td></tr>
        </tbody>
      </table>
    </div>
  </div>
"""


def render(ledger_path: Path, out_path: Path) -> None:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    _apply_headline_overrides(ledger)
    template_path = BASE_HTML_PATH if BASE_HTML_PATH.exists() else ORIG_HTML_PATH
    orig = template_path.read_text(encoding="utf-8")

    entries: list[dict[str, Any]] = ledger.get("experiments", [])
    accepted = [e for e in entries if e.get("status") in ("baseline", "accepted")]
    v0 = accepted[0] if accepted else None
    latest = accepted[-1] if accepted else None
    cur_ver = latest["version"] if latest else "v0.0"
    cur_t200_obj = (latest.get("test200_vs_resnet") or {}) if latest else {}
    v0_t200_obj = (v0.get("test200_vs_resnet") or {}) if v0 else {}
    cur_t200 = cur_t200_obj.get("overall_unit_adp")
    cur_wp = cur_t200_obj.get("overall_wp")
    v0_worlds = (v0_t200_obj.get("telemetry") or {}).get("avg_pimc_worlds")
    cur_worlds = (cur_t200_obj.get("telemetry") or {}).get("avg_pimc_worlds")
    speed_mult = f"{cur_worlds / v0_worlds:.1f}×" if (v0_worlds and cur_worlds and v0_worlds > 0) else "3.0×"

    # 1. Inject language pre-paint script and bilingual + Section 9 CSS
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
    extra_css = """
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

    html_out = orig.replace("<style>", lang_init + "<style>", 1)
    html_out = html_out.replace("</style>", extra_css + "\n</style>", 1)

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
        '<p class="subtitle"><span class="lang-zh">如何把开源斗地主直觉网络，改造成纯 CPU 可跑的「猜牌 + 批处理推演 + 残局算死」测试时搜索（Test-Time Search）引擎</span><span class="lang-en">Turning an open-source Dou Dizhu intuition network into a CPU-native Test-Time Search engine — and continuously improving it via Auto-Research</span></p>',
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

    # 3. Replace TOC with complete bilingual TOC (matching all anchors in both ZH and EN)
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
    <a href="#training">8. 可训练的神经网络方向</a>
    <a href="#autoresearch" style="border-color:var(--good);color:var(--good);font-weight:600;">9. 自动研究演进（最新最强版）</a>
  </nav>
  <nav class="toc lang-en" aria-label="Table of Contents">
    <a href="#en-pipeline">1. Decision Pipeline</a>
    <a href="#en-models">2. Pretrained Models</a>
    <a href="#en-belief">3. Belief Sampling</a>
    <a href="#en-pimc">4. Midgame PIMC &amp; Guards</a>
    <a href="#en-batching">5. Batched Speedup</a>
    <a href="#en-endgame">6. C++17 Endgame</a>
    <a href="#en-system">7. Bidding &amp; HUD</a>
    <a href="#en-training">8. Neural Upgrades</a>
    <a href="#autoresearch" style="border-color:var(--good);color:var(--good);font-weight:600;">9. Auto-Research Evolution</a>
  </nav>"""
    assert old_toc in html_out, "Expected original TOC block not found in base template"
    html_out = html_out.replace(old_toc, new_toc, 1)

    # 4. Wrap original Sections 1-8 in lang-zh with a crisp bridge banner to Section 9,
    #    add full polished EN Sections 1-8, and append the redesigned Section 9
    tldr_marker = '  <section class="tldr">'
    footer_marker = '  <footer>'
    idx_start = html_out.index(tldr_marker)
    idx_end = html_out.index(footer_marker)

    orig_body_1_8 = html_out[idx_start:idx_end]

    # Add bridge banner right after Chinese TL;DR and clarify initial 20-deal pilot KPI + Section 8 status
    zh_bridge = (
        f'\n  <div class="callout good" style="margin-top:-8px;">\n'
        f'    <b>最新进展（已迭代至 <code>{html.escape(cur_ver)}</code>）：</b>第 1–8 节介绍初版搜索引擎（<code>v0.0</code>）的原理；经过后续自动研究升级，当前最强版本在 <strong>400 局独立留出测试</strong>中已达到 <strong>{_fmt_signed(cur_t200)} Unit ADP</strong>（胜率 <strong>{_fmt_pct(cur_wp)}</strong>），每秒推演速度达到初版的 <strong>{speed_mult}</strong>。'
        f'<a href="#autoresearch" style="color:var(--good);font-weight:600;">直接跳到第 9 节看核心突破与演进 ↓</a>\n'
        f'  </div>\n'
    )
    orig_body_1_8 = orig_body_1_8.replace("  </section>\n\n  <section class=\"kpi-grid\"", "  </section>" + zh_bridge + "\n  <section class=\"kpi-grid\"", 1)
    orig_body_1_8 = orig_body_1_8.replace(
        '<div class="lbl">Unit ADP 净提升</div>',
        '<div class="lbl">初版 20 副牌试点净胜分</div>',
        1,
    )
    orig_body_1_8 = orig_body_1_8.replace(
        '<div class="sub">1s 搜索 vs 原版 ResNet（20 副牌 40 局对称测试，0 副败局，t = +2.33）</div>',
        '<div class="sub">初版 v0.0 小样本验证（40 局）；400 局大样本与后续突破见第 9 节</div>',
        1,
    )
    orig_body_1_8 = orig_body_1_8.replace(
        "<b>边界与未来升级空间：</b>目前的软约束是确定性规则",
        "<b>初版边界（已在第 9 节升级）：</b>初版的软约束是确定性规则",
        1,
    )
    orig_body_1_8 = orig_body_1_8.replace(
        "当前版本的棋力完全建立在现成开源权重 + 测试时搜索之上。",
        "初版（<code>v0.0</code>）的棋力建立在现成开源权重与测试时搜索之上（以下 4 个方向的神经网络升级现已在第 9 节自动研究中全部落地验证）。",
        1,
    )

    en_sections_1_8 = _build_en_sections_1_to_8(cur_ver, cur_t200, cur_wp, speed_mult)
    section_9 = _build_autoresearch_section(ledger)

    wrapped_body = (
        '  <div class="lang-zh">\n'
        + orig_body_1_8
        + '  </div>\n'
        + en_sections_1_8
        + '\n'
        + section_9
        + '\n'
    )
    html_out = html_out[:idx_start] + wrapped_body + html_out[idx_end:]

    # 5. Update footer cleanly
    latest_tag = html.escape(latest.get("git_tag", "v0.0-baseline") if latest else "v0.0-baseline")
    html_out = html_out.replace(
        "<span>doudizhu-ai 技术报告 · 基于主分支 commit <code>63b12a6</code></span>",
        f'<span><span class="lang-zh">doudizhu-ai 技术报告 · 初版基线 <code>v0.0</code> → 当前最强 <code>{html.escape(cur_ver)}</code>（<code>{latest_tag}</code>）</span>'
        f'<span class="lang-en">doudizhu-ai Report · Baseline <code>v0.0</code> → Current Best <code>{html.escape(cur_ver)}</code> (<code>{latest_tag}</code>)</span></span>',
        1,
    )

    # 6. Inject bilingual theme label, language toggle handler, and English router simulator JS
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

  // English interactive decision router simulator
  var slTotalEn = document.getElementById("slTotalEn");
  var slBudgetEn = document.getElementById("slBudgetEn");
  var slGapEn = document.getElementById("slGapEn");
  if (slTotalEn && slBudgetEn && slGapEn) {
    var valTotalEn = document.getElementById("valTotalEn");
    var valBudgetEn = document.getElementById("valBudgetEn");
    var valGapEn = document.getElementById("valGapEn");
    var simTagEn = document.getElementById("simTagEn");
    var simPathEn = document.getElementById("simPathEn");
    var simExplainEn = document.getElementById("simExplainEn");
    function refreshSimEn() {
      var total = parseInt(slTotalEn.value, 10);
      var budget = parseFloat(slBudgetEn.value);
      var gap = parseFloat(slGapEn.value);
      valTotalEn.textContent = total + " cards";
      valBudgetEn.textContent = budget.toFixed(1) + " s";
      valGapEn.textContent = gap.toFixed(3);
      simTagEn.className = "pill";
      if (budget <= 0.05) {
        simTagEn.classList.add("warn");
        simTagEn.textContent = "Instant Intuition";
        simPathEn.textContent = "Channel 2: Instant ResNet Intuition (~5 ms)";
        simExplainEn.textContent = "Thinking budget is ≤ 0.05s, so the engine plays DouZero_ResNet's top-ranked move directly with zero search overhead.";
      } else if (total <= 22) {
        simTagEn.classList.add("purple");
        simTagEn.textContent = "C++ Exact Endgame";
        simPathEn.textContent = "Channel 3: C++17 Exact Alpha-Beta Endgame Solver";
        simExplainEn.textContent = "Only " + total + " cards remain (≤ 22), triggering multi-threaded C++ Alpha-Beta across sampled worlds (with automatic PIMC fallback on timeouts).";
      } else if (gap > 0.075) {
        simTagEn.classList.add("accent");
        simTagEn.textContent = "Confident Skip";
        simPathEn.textContent = "Channel 2: Confident Intuition (Skip Midgame Search)";
        simExplainEn.textContent = "ResNet #1 leads #2 by " + gap.toFixed(3) + " (> 0.075), so there is no close rival and the engine saves time by playing immediately.";
      } else {
        simTagEn.classList.add("good");
        simTagEn.textContent = "Midgame PIMC";
        simPathEn.textContent = "Channel 4: Midgame Lockstep Batched PIMC Search";
        simExplainEn.textContent = total + " cards remain and top candidates are within " + gap.toFixed(3) + ". The engine spends " + budget.toFixed(1) + "s simulating shared worlds and checks 4 statistical guards before overriding ResNet #1.";
      }
    }
    slTotalEn.addEventListener("input", refreshSimEn);
    slBudgetEn.addEventListener("input", refreshSimEn);
    slGapEn.addEventListener("input", refreshSimEn);
    refreshSimEn();
  }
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
