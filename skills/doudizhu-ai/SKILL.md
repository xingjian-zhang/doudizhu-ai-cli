---
name: doudizhu-ai
description: Play a live game of Classic Dou Dizhu (欢乐斗地主) using the local doudizhu-ai CLI — handles bidding, doubling, and turn-by-turn card play so you can start playing immediately.
---

Use the local `doudizhu-ai` CLI in `interactive` mode to decide every bid, double, and card play. It tracks the full game state for you — just feed it what happens on the table and play whatever it outputs.

## 1. Start the engine

Run once in the `doudizhu-ai-cli` repo and keep it open for the whole session:

```bash
./bin/doudizhu-ai interactive --plain --budget 1.0 --source real
```

`--source real` marks the saved replays as games against real players. Leave it out for practice or tests. Add `--save-trajectory` (optional `--trajectory-dir <dir>`) to also save full interaction trajectories (`~/.doudizhu_ai/trajectories/`) with Belief Transformer summaries and ground-truth hands for offline training.

(Optional: if the user wants a live dashboard, they can run `./bin/doudizhu-ai watch` in a second terminal.)

## 2. Card notation

- Ranks: `3 4 5 6 7 8 9 T J Q K A 2` (`T` = 10)
- Jokers: `X` = small/black joker (小王), `D` = big/red joker (大王)
- Pass: `pass` (or `p`, `-`, `0`, `过`, `不要`)
- Write cards as one compact string, e.g. `33445566778899TTJJ22` or `34567`.

## 3. Play a round step by step

Clockwise turn order is always: `landlord` (`l`) → `down` (`d`, 下家农民) → `up` (`u`, 上家农民) → `landlord`.

### Step A — Bidding (17 cards)
Send your 17 cards, your turn order (`first` / `second` / `third`), and any prior bids:
```text
bid classic 3456789TJQKA222XD first
bid classic 3456789TJQKA222XD second call
```
(For 0–3 score bidding, replace `classic` with `score`, e.g. `bid score <hand17> second 1`.)
→ Outputs `BID CALL`, `BID ROB`, `BID PASS` (or `BID 0`–`BID 3`). Execute that action.

### Step B — Doubling (after the 3 bottom cards are revealed)
```text
double landlord 33445566778899TTJJ22 JJ2
double down 3456789TJQKA222XD JJ2
```
→ Outputs `DOUBLE NO`, `DOUBLE 2X`, or `DOUBLE 4X`. Execute that action.

### Step C — Start card play
```text
new landlord 33445566778899TTJJ22 JJ2
new down 3456789TJQKA222XD JJ2
```
- If you are `landlord`, it immediately outputs `PLAY <cards>` — play those cards right away.
- If you are `down` or `up`, wait for the earlier player(s) to move first.

### Step D — Turn-by-turn loop
Every time it comes back to your turn, send the other two players' moves in clockwise order (either on one line separated by a space, or one per line):
```text
pass 2
34567 pass
```
→ Outputs `PLAY <cards>` (or `PASS`). Play that move on the table and repeat until the round ends.

### Step E — Record opponent leftover cards and table score
Always enter the last move of the round too, even when an opponent goes out; the engine then prints `GAME OVER`. Before the next `new` or `reset`:
1. If `--save-trajectory` is enabled and **you won** (so both opponents still have unplayed cards shown on the settlement screen), record at least one opponent's remaining cards (the other is auto-inferred and checked against the 54-card deck; if an opponent won cleanly with 0 cards left, both hands are auto-inferred):
```text
reveal down 34567
# or both opponents explicitly:
reveal d=34567 u=89TJ
```
2. Enter the points you actually won or lost on the table, doubling included:
```text
result -12
```
Every game is saved to `~/.doudizhu_ai/games/`; the engine's own `my_score` leaves out bidding and doubling.

## 4. Quick fixes mid-game

- **You played something different than suggested**: `me <cards>` (or `me pass`)
- **Entered a wrong move**: `undo` (or `undo 2`)
- **Want deeper thinking on a key turn**: `rethink 3.0`
- **State got out of sync**: `sync <my_hand> L=<n> D=<n> U=<n>` (add `lead` if it's your free lead)
- **Check current state**: `status`
- **Start next round / exit**: `new ...` (or `reset`), `quit`
