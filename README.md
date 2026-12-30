# doudizhu-ai

A self-contained, CPU-optimized **Classic Dou Dizhu (欢乐斗地主)** AI engine and Agent-friendly JSON CLI. The final engine (`v2.10`, tag `v3.0-consolidated`) layers the following on top of the open-source `DouZero_ResNet`:

- **Neural Belief Transformer** (`doudizhu_ai/belief_transformer_v2.py`, 2.5 MB) — a dual-axis Transformer with an autoregressive sampler that infers the opponents' hidden hands under exact hard constraints.
- **Dual-Teacher Rollout Student** (`weights/student/`, 6.2 MB) — a fast distilled policy that replaces `DouZero-ADP` inside PIMC rollouts.
- **Landlord Endgame ResNet fine-tune** (`weights/resnet_sft/`) — `weights/resnet/` is kept immutable (set `DOUDIZHU_RESNET_SFT_DIR=off` to disable the fine-tune).
- **C++17 exact endgame solver & batched helpers** (`cpp/endgame.cpp`) — 11× faster than the original, plus zero-copy student encoders.
- **Constraint-filtered PIMC test-time search** with common-random-number guards, play / Classic bidding / 1x-2x-4x doubling under a configurable time budget.
- **Classic bidding & doubling nets** (`weights/bid_double/`, 1.9 MB) with Bayesian Monte-Carlo bidding.
- **Split Agent CLI + Human Live Rich HUD** (`interactive --plain` paired with `watch`).

The original algorithm is preserved at `v0.0-baseline`. The ledger lists the tags for accepted versions. Research history, benchmark numbers, and rejected experiments live in `research/ledger.json`, the offline report `docs/doudizhu_ai_sota_report.html`, and the published report: https://xingjianz.com/artifacts/doudizhu-ai-architecture/ . A slide deck explaining the final method is in `docs/doudizhu_ai_strongest_method.pptx`.

All pretrained checkpoints are bundled under `weights/` and portable across **Linux** and **macOS (Apple Silicon arm64 & Intel)**.

---

## Quick Setup

Use an editable install from a source checkout. Keep the repository in place because
the Python package locates the bundled checkpoints and native library beside it.
A standalone wheel does not contain those assets. For Linux binaries shared across
CPU models, build with `make -B -C cpp ARCH_FLAGS=` on the target architecture.

### Linux
```bash
git clone https://github.com/xingjian-zhang/doudizhu-ai-cli.git
cd doudizhu-ai-cli
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match torch numpy rich pytest setuptools wheel
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
make -C cpp
```

### macOS (Apple Silicon M1/M2/M3/M4/M5 & Intel)
Requires Xcode Command Line Tools (`xcode-select --install`) and Python 3.10–3.12 (e.g. via `uv` or Homebrew):

```bash
git clone https://github.com/xingjian-zhang/doudizhu-ai-cli.git
cd doudizhu-ai-cli
# 1. Create virtualenv and install standard macOS PyTorch + numpy + rich + pytest
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy rich pytest setuptools wheel
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .

# 2. Build the native macOS C++17 endgame solver & batched move generator (produces cpp/libendgame.dylib)
make -C cpp

# 3. Verify everything passes
.venv/bin/pytest -q
./bin/doudizhu-ai legal --json '{"hand":"34567","last_move":""}'
```

> **Note:** On Apple Silicon, standard PyPI `torch` includes native arm64 CPU kernels. `doudizhu-ai` automatically pins single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `torch.set_num_threads(1)`) so multi-core PIMC and C++ alpha-beta search scale cleanly without thread oversubscription. Re-run `make -C cpp` after pulling updates to `cpp/endgame.cpp`.

---

## Card Notation

`doudizhu-ai` accepts flexible card formats on input and outputs canonical tokens on `stdout`:

| Rank | Canonical Token | Compact Char | DouZero Int Code |
|---|---|---|---|
| 3..9 | `"3"`..`"9"` | `3`..`9` | `3`..`9` |
| 10 | `"10"` | `T` | `10` |
| J / Q / K / A | `"J"`, `"Q"`, `"K"`, `"A"` | `J`, `Q`, `K`, `A` | `11`, `12`, `13`, `14` |
| 2 | `"2"` | `2` | `17` |
| Black (Small) Joker | `"BJ"` | `X` | `20` |
| Red (Big) Joker | `"RJ"` | `D` | `30` |
| Pass | `[]` | `""` / `"pass"` | `[]` |

Accepted input examples: `"34567"`, `"10 J Q K A 2 BJ RJ"`, `"TJQKA2XD"`, `["3", "A", "BJ"]`, or `[3, 14, 20]`.

---

## CLI Usage

The legal, play, bid and double commands write JSON to stdout. Logs go to stderr. Input can be provided via `--json '...'`, `--input file.json`, or `stdin`.

A time budget must be finite and nonnegative. Zero selects instant evaluation.
A partial hand is enough for legal moves or fast play. Sampling requires a
consistent deck, including the cards played so far and opponents' remaining
counts. A farmer cannot hold unplayed landlord bottom cards. Supply a recognized
seat and action when entering bid history. Misspellings are rejected.

### 1. List legal moves (`legal`)
```bash
./bin/doudizhu-ai legal --json '{"hand": "333445678", "last_move": ""}'
```

### 2. Choose the best move (`play`)
```bash
# 10-second test-time search (PIMC + exact C++ endgame solver)
./bin/doudizhu-ai play --budget 10.0 --workers 4 --top-k 6 --json '{
  "position": "landlord",
  "hand": "33445566778899TTJJ22",
  "three_landlord_cards": "JJ2",
  "action_seq": []
}'

# Instant ResNet prior only
./bin/doudizhu-ai play --mode fast --budget 0 --json '{
  "position": "landlord",
  "hand": "33445566778899TTJJ22",
  "three_landlord_cards": "JJ2"
}'
```

### 3. Bidding (`bid`) — Classic Mode & Score Mode
```bash
# Classic Mode (欢乐斗地主叫/抢地主: call / rob / pass)
./bin/doudizhu-ai bid --rule classic --budget 5.0 --json '{
  "hand": "BJRJ2222AAAAKKKQQJJ",
  "position": "first",
  "bid_history": []
}'

# Score Mode (叫分制: 0 / 1 / 2 / 3)
./bin/doudizhu-ai bid --rule score --budget 5.0 --json '{
  "hand": "BJRJ2222AAAAKKKQQJJ",
  "position": "first",
  "bid_history": []
}'
```

### 4. Doubling (`double`) — 1x / 2x / 4x
```bash
./bin/doudizhu-ai double --budget 5.0 --json '{
  "position": "landlord",
  "hand": "BJRJ2222AAAAKKKQQJJ345",
  "three_landlord_cards": "345"
}'
```

### 5. Persistent NDJSON Server (`serve-stdio`)
Run one process across turns. The preload flag warms the enabled play, rollout,
bidding and doubling policies. Belief sampling loads on first use.

```bash
./bin/doudizhu-ai serve-stdio --preload
```

Send one JSON request per line on `stdin`:
```json
{"id": 1, "cmd": "ping", "params": {}}
{"id": 2, "cmd": "legal", "params": {"hand": "34567", "last_move": ""}}
{"id": 3, "cmd": "play", "params": {"position": "landlord", "hand": "33445566778899TTJJ22", "three_landlord_cards": "JJ2", "budget": 5.0}}
{"id": 4, "cmd": "bid", "params": {"hand": "BJRJ2222AAAAKKKQQJJ", "rule": "classic", "budget": 3.0}}
{"id": 5, "cmd": "double", "params": {"position": "landlord", "hand": "BJRJ2222AAAAKKKQQJJ345", "three_landlord_cards": "345", "budget": 3.0}}
{"id": 6, "cmd": "quit", "params": {}}
```

Each line returns:
```json
{"id": 1, "ok": true, "result": {"status": "pong"}}
```

### 6. Stateful Interactive Mode (`interactive`) — Vision/GUI Agents & Humans
Maintains the full game state (hand, played cards, remaining counts, card counter, bombs, spring flags, win-rate history, and undo stack) inside Python so each turn only takes the other two players' moves and prints a crisp single line with **real-time win rate, turn-over-turn delta, progress bar, and telemetry** (ANSI colors auto-enable on a TTY; pass `--plain` for bare `PLAY <cards>` only):

```bash
./bin/doudizhu-ai interactive --budget 1.0
# Or ultra-minimal output for strict parsers:
./bin/doudizhu-ai interactive --budget 1.0 --plain
```

Example session:
```text
READY budget=1s workers=4 (type 'help' for commands)
> new landlord 33445566778899TTJJ22 JJ2
PLAY 3344556677   WP 83.3%  [████████░░]  pimc · 6w · 501ms
> pass pass
PLAY 8899TTJJ   WP 92.3% (+9.0% ▲)  [█████████░]  pimc · 13w · 525ms
> status
POS: landlord | need: down up | BUDGET: 1s | BOMBS: 0 | WP: 92.3% (+9.0% ▲)
TREND: ▇█  (83% -> 92%)
LEFT: L=2 D=17 U=17 | LAST: landlord 8899TTJJ | HAND(2): 22
UNSEEN(34): 33445566778899TTJJQQQQKKKKAAAA22XD
> wp
> undo
> me JJ
> rethink 5.0
> sync JJ D=17 U=15
> reset
```

Useful commands inside `interactive`:
- `new <landlord|down|up> <hand> [bottom3] [--wait]` — start a game (aliases: `l`/`d`/`u`; `landlord` auto-plays unless `--wait` is passed)
- `<move1> <move2>` (or one move at a time) — record the other two players' moves in turn order (`pass`/`p`/`-`/`0`/`过`/`不要` for pass); invalid moves, missed passes, or deck overflows are atomically rejected without corrupting state
- `me <cards|pass>` — override the engine's last auto-applied move (or play manually)
- `rethink [budget]` / `go [budget]` — re-search the last move (or play now) with a custom time budget
- `bid [classic|score] <hand17> [first|second|third] [hist...]` — one-line `BID CALL` / `BID ROB` / `BID PASS` / `BID 3` with live win rate
- `double [<pos> <hand> [bottom3]]` — one-line `DOUBLE NO` / `DOUBLE 2X` / `DOUBLE 4X` with live win rate
- `wp [on|off]` / `trend` — show full win-rate sparkline trajectory or toggle inline WP display
- `result <score> [note]` — record the real table score of the current game (enter it before `new` or `reset`)
- `reveal <pos>=<cards> [<pos2>=<cards2>]` (or `reveal <pos> <cards>`) — record opponents' unplayed remaining cards at game end to complete full-deal ground truth for offline belief training (entering one opponent auto-infers the other; opponent wins auto-infer automatically)
- `undo [n]`, `sync <my_hand> [L=n] [D=n] [U=n] [lead]`, `status`, `budget [sec]`, `verbose [on|off]`, `reset`, `quit`

Every game is saved as one JSON file in `~/.doudizhu_ai/games/` (`--games-dir` changes the folder, `--no-save-games` turns it off). The file is updated after every command, so an interrupted game is kept. Pass `--source real` for games against real players and summarise them with:

```bash
.venv/bin/python research/real_games.py --source real
```

To collect full offline RL / Belief Transformer trajectories locally, pass `--save-trajectory` (writes `doudizhu_trajectory.v1` JSON files to `~/.doudizhu_ai/trajectories`, configurable with `--trajectory-dir`):

```bash
./bin/doudizhu-ai interactive --budget 1.0 --source real --save-trajectory
```

Each trajectory records per-ply observations, actions, AI search telemetry, per-turn Belief Transformer prediction summaries, terminal/table scores, and verified per-ply ground-truth opponent hands (auto-reconstructed when an opponent goes out, or completed via `reveal` when you win). Export completed trajectories directly to `belief_shard_*.npz` shards for `research/train_belief_tf_v2.py`:

```bash
.venv/bin/python research/export_belief_trajectories.py \
  --input-dir ~/.doudizhu_ai/trajectories \
  --out-dir build/real_belief_shards \
  --rl-meta-out build/real_belief_shards/rl_meta.jsonl
```

### 7. Split Agent + Human Live HUD (`watch`)
Keep the Agent's terminal ultra-minimal (`--plain`, 1-line `PLAY <cards>` only) while watching a fixed, live-updating Rich dashboard (win-rate curve, Top-4 candidates table, hand, and visual card counter) in a second terminal or split pane:

![Split Agent CLI and Human Live Rich HUD](docs/watch_preview.png)

```bash
# Terminal 1 (Agent — clean 1-line I/O, auto-writes ~/.doudizhu_ai/live.json)
./bin/doudizhu-ai interactive --plain --budget 1.0

# Terminal 2 (Human — fixed live-updating Rich HUD with win-rate curve & card counter)
./bin/doudizhu-ai watch
```

Options: `--live-file <path>` (custom sync path on both `interactive` and `watch`), `--no-live` (disable snapshot writes in `interactive`).

If the table score is available before any moves have been entered, record it
with `result` before resetting. The replay stores effective AI budgets per move.
Changing the default budget later leaves previous moves unchanged.

### 8. Local Self-Play (`selfplay`) & Full-Game Simulation
```bash
# Multi-game self-play benchmark
./bin/doudizhu-ai selfplay --games 10 --budget 0 --seed 42

# Simulate a complete 3-player game with step-by-step trace
.venv/bin/python scripts/simulate_game.py --budget 0 --workers 1 --out build/replay.json
```

---

## Configuration (Environment Variables)

By default, weights load from `./weights/{resnet,resnet_sft,adp,sl,student,belief,bid_double}`. You can override paths via:

- `DOUDIZHU_RESNET_DIR` — directory containing `{landlord,landlord_down,landlord_up}.ckpt`
- `DOUDIZHU_ADP_DIR` — directory containing `{landlord,landlord_down,landlord_up}.ckpt`
- `DOUDIZHU_BID_SL_PATH` — path to `bid_weights_new.pkl`
- `DOUDIZHU_BELIEF_PATH` — belief network `.npz` (`off` falls back to the rule-based belief sampler)
- `DOUDIZHU_BELIEF_TEMP` — belief sampling temperature override (default is stored in the checkpoint)
- `DOUDIZHU_BELIEF_STRATIFIED` — `1` enables 2-level stratified sampling (lower variance; used for endgame worlds)
- `DOUDIZHU_STUDENT_DIR` — rollout student checkpoints (`off` / `none` / `disabled` restores `FastAdp` rollouts)
- `DOUDIZHU_ROOT_STUDENT_DIR` — optional DMC play root (`bundled` selects `weights/root_student/`, unset or `off` keeps v3.0)
- `DOUDIZHU_RESNET_SFT_DIR` — endgame-fine-tuned ResNet directory (`off` uses the original `weights/resnet/`)
- `DOUDIZHU_BID_DOUBLE_DIR` — Classic bid/double nets (`bid17_net_fast` / `double20_net_fast`; `off` restores the legacy SLModel/heuristic path)

### Optional DMC root blend

```bash
DOUDIZHU_ROOT_STUDENT_DIR=bundled ./bin/doudizhu-ai serve-stdio --preload
```

The 100M-game student adjusts close ResNet decisions in instant play and before
Search selects its top candidates. Only non-bomb moves within 0.01 ResNet score
of the leader can receive a bonus, capped at 0.01. Forced moves, bomb or rocket
leaders and positions with an immediate win bypass the blend. Rollouts still use
`weights/student/`. The C++ solver algorithm stays the same. The blend can
change endgame decisions by changing which candidates reach the solver, which
move leads, and the prior used to shrink sampled scores. Bidding and doubling
do not use the blend.

Use the default Landlord SFT and rollout weights to reproduce the calibrated setup.
The three FP32 files add 45.74 MB on disk. Preload them for persistent use to keep
loading outside the first play budget. Python callers can pass
`ModelRegistry(root_student_dir="bundled")` or supply a directory with all three
seat checkpoints. The calibration constants are specific to the bundled weights.

On a Xeon Gold 6154 with one worker, warm median instant latency rose from
3.8 to 5.9 ms across 828 non-forced requests. Peak process memory grew by
110 MiB in instant mode and 94 MiB in 1s Search.

**Policy and diagnostics.** In `selfplay`, explicit `--landlord-policy resnet` or
`--farmer-policy resnet` bypasses the blend while retaining the configured SFT
weights. The default policy follows the opt-in setting even at zero budget.
Use `DOUDIZHU_RESNET_SFT_DIR=off` for the original ResNet weights.

- `stats.root_blend` reports whether the policy is enabled, including moves where
  the safeguards skip it. `base_score` is the play prior used for ranking.
  `resnet_score` shows the unadjusted score, or null for unscored forced moves.
- On non-forced turns, `stats.resnet_best_action` records the original leader
  before rounding and pruning. Evaluation counts any change from that move as
  an override, including changes made by the blend alone.
- Saved games record `search.root_blend`. Filter with
  `research/real_games.py --root-blend on`, `off` or `unknown` (older logs).

**Weight provenance.** The bundled files are inference-only EMA exports of
`split_18m` from `dmc-split-r2-100m`. Training began with distillation from
frozen ResNet and exact endgame targets, followed by 100,042,599 games of
Deep Monte Carlo self-play. The blend scales score differences by half the
inverse of the seat's late-training RMS. Custom directories reuse these values.

| File in `weights/root_student/` | RMS | SHA-256 |
|---|---:|---|
| `landlord.ckpt` | 1.370 | `b05b6cad6dc407498ebbacbd6d1b43e6e8e3bd9b164ce3147cd60a7df511d04d` |
| `landlord_down.ckpt` | 1.330 | `b9157cee9633f698c3cf308b3ae468f11bd905e0c662c404ade91b1c045cd940` |
| `landlord_up.ckpt` | 1.307 | `59eaaf8ea55ce05e3c3bfbb78ba4973c69c64c26d8557136dde51088e1cda2e9` |

To isolate the blend against the same unadjusted SFT root on a local suite, run

```bash
DOUDIZHU_ROOT_STUDENT_DIR=bundled .venv/bin/python research/eval_suite.py eval \
  --label root-v-sft --opp sft --budget 0 --suite research/deals_dev100.json --procs 4
```

---

## Running Tests

Run on a compute node. The complete suite includes throughput checks and optional
comparisons against local DouZero and AlphaDou repositories. Set DOUZERO_ROOT and
ALPHADOU_ROOT to their checkout paths to enable those comparisons.

```bash
.venv/bin/pytest -v
```

For routine correctness checks, use the same selection as CI.

~~~bash
.venv/bin/pytest -q -rs -m "not performance and not multicore and not upstream"
.venv/bin/pytest -q -rs -m "performance or multicore"
~~~

See [Research and reproducibility](research/README.md) for frozen suites, cache
migration, training splits and benchmarks.
