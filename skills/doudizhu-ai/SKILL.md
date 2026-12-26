---
name: doudizhu-ai
description: Play or analyze Classic Dou Dizhu (欢乐斗地主) using the local doudizhu-ai CLI engine — bidding (call/rob or 0-3 score), 1x/2x/4x doubling, best-move search, legal-move checks, stateful interactive play for GUI/vision agents, persistent NDJSON stdio serving, or launching the split Rich HUD.
---

Use the `doudizhu-ai` CLI (`./bin/doudizhu-ai` inside the `doudizhu-ai-cli` repo) for Classic Dou Dizhu decisions. It combines a 2.5 MB neural belief Transformer, a dual-teacher rollout student, an 11× C++17 exact endgame solver, and Classic-mode bidding/doubling nets on CPU.

## Setup check

Before first use on a machine (or after pulling changes to `cpp/endgame.cpp`), verify the virtualenv and native C++ library exist:

```bash
cd /path/to/doudizhu-ai-cli
ls .venv/bin/python cpp/libendgame.* 2>/dev/null || echo "needs setup"
```

If missing, run the platform setup from `README.md` and compile `make -C cpp`. Without `libendgame.{so,dylib}`, exact endgame solving and fast C++ move generation silently fall back to slower Python.

## Pick the right interface

1. **Live game / GUI or vision agent (recommended)** — use `interactive --plain`:
   ```bash
   ./bin/doudizhu-ai interactive --plain --budget 1.0
   ```
   - Keeps full hand, played cards, remaining counts, bombs, spring flags, and undo history in memory.
   - Outputs crisp single lines (`PLAY <compact>`, `BID CALL|ROB|PASS|0..3`, `DOUBLE NO|2X|4X`).
   - Pair with a human-visible Rich dashboard in a second terminal via `./bin/doudizhu-ai watch` (auto-syncs through `~/.doudizhu_ai/live.json`).
2. **Programmatic multi-turn JSON integration** — use `serve-stdio --preload`:
   ```bash
   ./bin/doudizhu-ai serve-stdio --preload
   ```
   - Eliminates ~1.5s PyTorch cold start across turns. Send one NDJSON request per line (`ping`, `legal`, `play`, `bid`, `double`, `quit`) on `stdin`; read `{"id": ..., "ok": true, "result": ...}` on `stdout`.
3. **One-shot CLI query** — use `play`, `bid`, `double`, or `legal` with `--json '...'` (or `--input file.json` / `stdin`). All JSON goes to `stdout`; warnings/logs go strictly to `stderr`.

## Card notation

Input accepts compact strings, space-separated tokens, token lists, or DouZero integer lists interchangeably:

| Rank | Compact | Token | Int code |
|---|---|---|---|
| 3–9 | `3`–`9` | `"3"`–`"9"` | `3`–`9` |
| 10 | `T` | `"10"` | `10` |
| J / Q / K / A / 2 | `J` `Q` `K` `A` `2` | `"J"` `"Q"` `"K"` `"A"` `"2"` | `11` `12` `13` `14` `17` |
| Small (Black) Joker | `X` | `"BJ"` | `20` |
| Big (Red) Joker | `D` | `"RJ"` | `30` |
| Pass | `pass` / `p` / `-` / `0` | `[]` | `[]` |

## Stateful `interactive` workflow

Clockwise turn order is always `landlord -> down -> up -> landlord` (aliases: `l`, `d`, `u`).

1. **Bidding (17 cards)**:
   ```text
   bid classic 3456789TJQKA222XD first
   bid classic 3456789TJQKA222XD second call
   bid score 3456789TJQKA222XD second 1
   ```
2. **Doubling (after bottom 3 cards are revealed)**:
   ```text
   double landlord 33445566778899TTJJ22 JJ2
   ```
3. **Start card play**:
   ```text
   new landlord 33445566778899TTJJ22 JJ2
   new down 3456789TJQKA222XD JJ2
   ```
   `new landlord ...` immediately computes and applies your opening play unless `--wait` is appended.
4. **Each turn**, feed the other two players' moves in turn order (either together on one line or one per line):
   ```text
   pass 2
   ```
   Invalid moves, missed passes, or deck overflows are atomically rejected without corrupting state.
5. **Recovery & control commands** when OCR/vision misreads a move or the user overrides a play:
   - `me <cards|pass>` — replace the engine's last auto-applied move with what was actually played.
   - `undo [n]` — rewind `n` moves.
   - `rethink [budget]` / `go [budget]` — re-search with a longer time budget (e.g. `rethink 3.0`).
   - `sync <my_hand> [L=n] [D=n] [U=n] [lead]` — hard-resync hand and remaining counts after a desync.
   - `status`, `wp [on|off]`, `trend`, `budget <sec>`, `reset`, `quit`.

## JSON payloads & gotchas

- **Read `best_action.compact` or `best_action.cards_str` in `play` responses**, not `best_action.cards` — `play` returns integer codes in `cards`, whereas `legal` returns string tokens in `actions[].cards`.
- **Payload keys override CLI flags**: passing `"budget"`, `"mode"`, `"workers"`, or `"top_k"` inside the JSON object takes precedence over CLI flags.
- **Time budget vs. process pool**: at `budget <= 0.05` (or `mode="fast"`), `play` returns the ~5 ms ResNet prior only. At `budget=1.0`, search runs single-process at ~125 worlds/s (zero spawn overhead). The multi-worker process pool spawns only when `budget >= 2.5s` and `workers > 1`, then stays warm across turns inside `interactive` and `serve-stdio`.
- **Key environment toggles** (all weights load from `./weights/` by default): `DOUDIZHU_BELIEF_PATH=off`, `DOUDIZHU_STUDENT_DIR=off`, `DOUDIZHU_RESNET_SFT_DIR=off`, `DOUDIZHU_BID_DOUBLE_DIR=off` fall back to legacy baselines for ablation/debugging.
