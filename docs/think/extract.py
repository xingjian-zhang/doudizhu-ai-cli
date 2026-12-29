"""Extract only anonymized self-play data. Input is the report experiment output directory."""

import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])


def read(name):
    return json.loads((folder / (name + ".json")).read_text())


frames = []
for r in read("belief"):
    if r["deal"] == 0 and r["seat"] == "landlord":
        frames.append(
            dict(
                last=[action for _, action in r["state"]["action_seq"][-3:]],
                **{k: r[k] for k in ("uniform", "learned", "rules", "actual")},
            )
        )
cases, replays = read("cases"), read("replays")
selected = []
for i, title in [
    (0, "先出对 7，还是三带二？"),
    (32, "地主出 A，要不要管？"),
    (17, "出 Q 和出 K 差多少？"),
    (12, "要用对 2 管对 7 吗？"),
    (21, "小王留不留？"),
    (58, "连对还是单 Q？"),
]:
    c = cases[i]
    s = c["source"]["state"]
    selected.append(
        dict(
            title=title,
            hand=" ".join(s["hand"]),
            last=s["last_move"],
            scores=[a["score"] for a in replays[i]["runs"]],
            hands=replays[i]["hands"],
            paths=[a["history"] for a in replays[i]["runs"]],
            **{k: c[k] for k in ("moves", "points", "mean", "se")},
        )
    )
Path(__file__).with_name("excerpts.json").write_text(
    json.dumps(dict(frames=frames, cases=selected), ensure_ascii=False, indent=2) + "\n"
)
