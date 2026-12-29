"""Validate and embed the excerpted self-play records used by the article."""

import argparse
from collections import Counter
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path)
parser.add_argument("--belief", default="belief")
parser.add_argument("--cases", default="cases")
args = parser.parse_args()


def read(name):
    return json.loads((args.folder / (name + ".json")).read_text())


def require(condition, why):
    if not condition:
        raise ValueError(why)


def events(hand):
    return [
        20 in hand,
        30 in hand,
        17 in hand,
        hand.count(14) >= 2,
        4 in Counter(hand).values(),
        20 in hand and 30 in hand,
    ]


def card(code):
    return {
        "J": 11,
        "Q": 12,
        "K": 13,
        "A": 14,
        "2": 17,
        "BJ": 20,
        "RJ": 30,
        "T": 10,
    }.get(str(code), int(code) if str(code).isdigit() else None)


frames = []
for r in read(args.belief):
    if r["deal"] != 0 or r["seat"] != "landlord":
        continue
    s = r["state"]
    actual = r["actual"]
    require(r["target"] == "landlord_down", "wrong seat")
    require(len(actual) == s["cards_left"][r["target"]], "stale hand snapshot")
    require(events(actual) == r["truth"], "event labels disagree")
    last = [a for _, a in s["action_seq"][-3:]]
    if frames:
        require(len(last) == 3, "missing actions")
        require(
            Counter(frames[-1]["actual"])
            == Counter(actual) + Counter(map(card, last[1])),
            "hand changed between turns",
        )
    frames.append(
        dict(
            last=last,
            hand=s["hand"],
            **{k: r[k] for k in ("uniform", "learned", "rules", "actual")},
        )
    )
require(
    len(frames) == 8 and len(frames[0]["actual"]) == 17, "incomplete opening replay"
)

cases, replays = read(args.cases), read("replays")
selected = []
order = ["landlord", "landlord_down", "landlord_up"]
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
    r = replays[i]
    actor = s["position"]
    require(len(s["action_seq"]) % 3 == order.index(actor), "wrong next seat")
    require(
        all(seat == order[j % 3] for j, (seat, _) in enumerate(s["action_seq"])),
        "past actions out of order",
    )
    require(
        all(len(r["hands"][p]) == s["cards_left"][p] for p in order),
        "incorrect hand size",
    )
    require(sorted(map(card, s["hand"])) == sorted(r["hands"][actor]), "wrong hand")
    for action, run in zip(c["moves"], r["runs"], strict=True):
        start = order.index(actor)
        hands = {k: Counter(v) for k, v in r["hands"].items()}
        require(action == run["history"][0][1], "first action mismatch")
        for step, (seat, played) in enumerate(run["history"]):
            require(seat == order[(start + step) % 3], "wrong turn")
            hands[seat].subtract(played)
            require(min(hands[seat].values()) >= 0, "card conservation")
            if step + 1 < len(run["history"]):
                require(
                    sum(hands[seat].values()) > 0, "continued after player went out"
                )
        require(sum(hands[seat].values()) == 0, "incomplete replay")
        require(
            (run["score"] > 0) == ((actor == "landlord") == (seat == "landlord")),
            "score sign",
        )
    selected.append(
        dict(
            title=title,
            hand=" ".join(s["hand"]),
            before=s["action_seq"],
            bottom=s["three_landlord_cards"],
            last=s["last_move"],
            scores=[a["score"] for a in r["runs"]],
            hands=r["hands"],
            paths=[a["history"] for a in r["runs"]],
            **{k: c[k] for k in ("moves", "points", "mean", "se")},
        )
    )
sensitivity = read("two")
require(
    selected[1]["moves"] == [[17], []]
    and selected[1]["last"] == ["A"]
    and selected[1]["scores"] == sensitivity["actual"]["raw"],
    "recheck the ace example",
)
tail = read("tail")
for key in ("learned", "learned_mean"):
    route = tail[key]
    require(
        2 ** (tail["earlier_bombs"] + len(route["bombs"])) == route["score"],
        "wrong multiplier",
    )
require(
    tail["delta"] == tail["learned_mean"]["score"] - tail["learned"]["score"],
    "tail delta",
)
Path(__file__).with_name("excerpts.json").write_text(
    json.dumps(
        dict(frames=frames, cases=selected, sensitivity=sensitivity, tail=tail),
        ensure_ascii=False,
        indent=2,
    )
    + "\n"
)
