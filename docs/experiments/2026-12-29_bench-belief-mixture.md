# 5% 混合采样的独立复验

在看过 100 副开发牌上的三个比例之后，选取第二轮得分并列最高、改动最小的 5%。[预先写下的比较办法](https://github.com/xingjian-zhang/doudizhu-ai-cli/issues/23#issuecomment-8194591767)只检验此比例。原来两轮的记录见[开发笔记](../policy-notes.md)。

## 对局如何安排

开发与复验共用 `d5216f4` 的策略实现。每次模拟分牌，以 5% 的概率把整副暗牌换成只满足张数、底牌和牌数守恒的均匀抽样。参照组始终按网络分牌。使用相同的微调和第二个出牌网络，自动搜索，每步最多 0.25 秒，单进程。两组的对手都是原始 ResNet，叫牌与加倍固定。每副牌在每种设置下轮换双方各打一局。

复验作业 2448452，标准分区 24 个 CPU 进程。先用种子 41231 的 4 副牌检查脚本。正式发牌种子 2026122902，出牌种子 42，2,000 副新牌，共 8,000 局。两组按牌号交错提交，奇数牌号交换任务顺序。对比时先求同一副牌两局的均分，再算 5% 组减去纯神经组。95% 区间取均值加减 1.96 倍配对标准误。

| 设置 | 每局净分 ± 标准误 | 实际平均每步 | 第 95 百分位 | 每次中盘搜索平均分牌次数 |
|---|---:|---:|---:|---:|
| 纯神经 | +0.1290 ± 0.0148 | 144.3 毫秒 | 274.6 毫秒 | 22.4 |
| 混入 5% | +0.1245 ± 0.0149 | 144.8 毫秒 | 275.4 毫秒 | 20.6 |

两组在 1,945 副牌上的两局平均分相同。混合组在 24 副牌上多得分，31 副牌上少得分。分差 **−0.00450 ± 0.00501**，95% 区间约为 [−0.01432, +0.00532]。开发牌上 +0.040 的优势没有重现。这项对照包括替换样本的计算开销和随机流变化，没有测出单独改变分布的效果。未改默认设置。10%、20% 和时间自适应未参加这次确认。

## 数据与复核

[逐副得分](mixture-scores.csv)按 0%、5% 顺序列出当地主和当农民的单位分。[汇总](mixture-summary.json)附有发牌文件校验值和各组耗时。在装有仓库环境和已编译 C++ 库的计算节点上运行以下命令，使用尚不存在的输出目录。计时受机器与负载影响，分数未必逐局相同。

```sh
python -m pytest -q tests/test_report_policies.py
python -m research.report_confirm smoke --smoke --procs 4
python -m research.report_confirm validation --procs 24
```

以下代码仅用标准库复核已发布分差。

```python
import csv
from statistics import mean, stdev
from pathlib import Path

with Path("docs/experiments/mixture-scores.csv").open() as f:
    rows = list(csv.DictReader(f))
assert [int(r["deal"]) for r in rows] == list(range(2000))
d = [
    sum(float(r["0.05_" + s]) - float(r["0_" + s])
        for s in ("landlord", "peasants")) / 2
    for r in rows
]
print(mean(d), stdev(d) / len(d)**0.5, sum(x>0 for x in d), sum(x<0 for x in d))
```
