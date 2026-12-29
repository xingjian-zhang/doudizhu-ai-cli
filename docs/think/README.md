# 斗地主实验笔记 · 中文交互版

直接用浏览器打开 `index.html`。正文、样式、数据和脚本都在文件中，离线可用。关闭脚本时保留全文、手算过程和表格。无服务端、网络请求或用户数据收集。

## 更新

文章来自 #21。两个分支分开审阅时把 Markdown 的实际路径作为参数。安装到独立环境，构建只依赖 markdown-it-py。不要传入未经审阅的 Markdown 或 JSON，生成器允许嵌入 HTML。

```sh
python -m pip install markdown-it-py
python docs/think/build.py docs/retrospective.zh.md
```

`excerpts.json` 是 #22 中由引擎自对弈产生的节选，只含第一局地主视角的下家预测与六组选择复盘。出牌顺序、得分、模型概率均来自这次运行。图中 8 至 192 次曲线是控制候选后的重新抽样，每 8 次展示一次，阴影表示样本均值上下两个标准误，仅供描述。拖动滑块可查看这两种出法按中盘规则能否改选。展开牌谱可核对实际分配下的两条路线和每一手牌。六张牌和明暗牌切换是手算示例。计时曲线沿用原报告五个点。

如需重取节选，运行 `python docs/think/extract.py RUN_DIR`。目录里要有同一轮诊断生成的 belief.json、cases.json 和 replays.json。每次重跑计时都会改变案例顺序，更新前必须重新核对局面和文稿。

## 验证

在 Linux 下安装 playwright-core 1.51.1 与 @sparticuz/chromium 133.0.0，运行 `node docs/think/check.cjs`。设置 SNAPSHOTS 指向已存在的目录可额外保存截图。检查宽度 1280、390、320，键盘拖动、切换场景、手牌揭示、首出分支、六副牌的两条完整路线和无脚本阅读。页面无部署步骤。
