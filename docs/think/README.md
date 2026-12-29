# 给斗地主 AI 多一秒

下载 `index.html`，在浏览器里打开即可。正文、样式、图表和数据都在这一个文件里。离线可读，不收集读者数据。关闭 JavaScript 后仍然能读到全文、手算过程和结果表。

## 七处可以动手试

1. 你拿 77K，地主两张，搭档一张。试三种首出，调整你认为搭档拿到 A 的可能性。
2. 从实验记录中选出两版程序，在 100 副开发牌和 200 副测试牌之间切换。每组都用原版 ResNet 作对手，按底注显示总分和每局均分。旧测试牌曾参与挑版本。
3. 坐到地主的位置，看八次轮到自己出牌时的局面。每一轮都能在三种猜法之间切换，再翻开下家当时的手牌。每种猜法各抽 128 次。
4. 看底牌和此前的出牌记录，试着在六个真实局面中选牌。每 8 次记一个点，最多 192 次。阴影表示平均分差上下两个标准误。另抽的 768 次给出独立估计。这里只比较两手牌，原对局里还有倒计时和淘汰。翻牌后可展开两种首出各自打到结束的牌谱。
5. 地主出 A，你有一张 2。三种分牌情形乘三种后续打法，共九种组合。均匀分牌和按牌谱猜各抽 4,096 次，同一批分配下比较出 2 和过牌。横线是平均分差加减 1.96 个标准误，反映抽牌波动。选择真实分配时只展示实得分数。
6. 一局赢 8 分，换一手牌赢了 64 分。对比计入和暂时拿掉这道题的结果，正式统计包含它。
7. 回到 77K。试试能提前看见暗牌时的胜率。

最后一张折线图来自旧报告的五个时间上限，横轴按秒等比例绘制。

## 构建

正文来自 [#27](https://github.com/xingjian-zhang/doudizhu-ai-cli/pull/27)。两个分支分开审阅时，最后一个参数可换成 Markdown 文件的绝对路径。构建器保留 Markdown 中的 HTML，只使用审阅过的本地文件。

```sh
python -m pip install markdown-it-py
python docs/think/build.py docs/retrospective.zh.md
```

构建时会从 `research/ledger.json` 读取六个旧版本的记录，检查两份牌组的局数，生成第二处交互内容。其余复盘使用随页面提供的 `excerpts.json`。另行提取时，在同一个目录放入 [#26](https://github.com/xingjian-zhang/doudizhu-ai-cli/pull/26) 生成的 `belief.json`、`cases.json`、`replays.json`、`two.json` 和 `tail.json`。然后执行以下命令，再构建一次。

```sh
python docs/think/extract.py RUN_DIR
```

提取时核对下家每轮手牌和六个事件，检查已出牌、剩余张数、行动顺序、分支终点和计分。重跑计时对战可能改变案例编号，更新前须逐一核对局面和正文。示例牌、六组复盘和极端分差都是挑出来解释问题的，不能拿它们计算总体胜率。

## 浏览器检查

在独立目录安装 Playwright Core 和 Linux 版 Chromium，设置 `NODE_PATH` 指向该目录的 `node_modules`。设置 `SNAPSHOTS` 指向已有目录可另存截图。

```sh
TOOLS="$(mktemp -d)"
npm install --prefix "$TOOLS" playwright-core@1.51.1 @sparticuz/chromium@133.0.0
NODE_PATH="$TOOLS/node_modules" node docs/think/check.cjs
```

测试覆盖 1280、390 和 320 像素宽度，检查目录、折叠说明、六组历史对照、键盘操作、溢出提示、八个手牌快照、六组牌局的十二条路线、九种组合、极端分差与明暗牌切换，另测无脚本阅读。没有上线步骤。
