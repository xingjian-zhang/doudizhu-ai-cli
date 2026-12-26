# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Classic Dou Dizhu (欢乐斗地主) engine exposed as a JSON CLI. See `README.md` for card notation, request payloads, and weight-path environment variables.

## Commands

```bash
# Setup (macOS; for Linux add the CPU torch index flags from README.md)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy rich pytest
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
make -C cpp        # required; rerun after editing cpp/endgame.cpp

# Tests
.venv/bin/pytest -q                                              # ~85s
.venv/bin/pytest -q tests/test_core.py::test_classic_terminal_score
# The files are independent; running them concurrently takes about half the time
for f in core endgame interactive rollout search belief_net bid_double_net; do .venv/bin/pytest -q tests/test_$f.py & done; wait

# Run
./bin/doudizhu-ai legal --json '{"hand":"34567","last_move":""}'
./bin/doudizhu-ai selfplay --games 10 --budget 0 --seed 42

# Search vs. raw ResNet strength benchmark (the deals file is not in the repo)
.venv/bin/python scripts/bench_scaling.py --eval-pkl path/to/eval_200.pkl --deals 20
```

- No linter or formatter is configured.
- `bin/doudizhu-ai` uses `.venv/bin/python` if present, otherwise the system `python3`.
- Without the compiled library, `tests/test_endgame.py` and part of `tests/test_rollout.py` fail, `play` logs a warning and uses rollouts instead of exact endgame solving, and rollouts generate moves in Python, which is slower. After pulling a change to `endgame.cpp`, rebuild it.
- Two tests in `test_core.py` (move generation vs. DouZero, ResNet encoding vs. AlphaDou) skip unless upstream repos exist under `/home/antigravity/doudizhu-poc`. `test_endgame.py` uses `DOUZERO_ROOT` for its optional upstream comparison.
- Endgame-speed and budgeted-search tests depend on wall-clock time; rerun a failure alone before trusting it.

## Architecture

`cli.py` parses JSON and dispatches to `search.py`, which combines the models (`models.py`, `rollout_student.py`, `bid_double_net.py`), hidden-hand sampling (`belief.py` → `belief_net.py` / `belief_transformer_v2.py`), batched lockstep rollouts (`rollout.py`), and the C++ solver (`endgame.py` → `cpp/endgame.cpp`). `cards.py` (moves) and `state.py` (`GameState`, scoring) sit underneath everything. `session.py` is the stateful REPL behind `interactive`: it tracks the game between turns, calls the same `search_*` functions, and writes live state snapshots consumed by the Rich HUD (`ui.py` / `watch`).

### `search_play` pipeline

1. A single legal move returns immediately. Otherwise DouZero_ResNet scores all legal moves; `mode="fast"` or a budget ≤ 0.05s stops here.
2. **Endgame:** if few cards remain (`is_endgame_eligible`), sampled worlds are solved exactly in C++ on a thread pool (ctypes releases the GIL). If too many worlds time out, it falls through to step 3.
3. **PIMC:** ResNet prunes to top-K. If only one candidate survives the score gap, the prior's move is returned without rollouts. Otherwise every candidate is rolled out on the same sampled worlds (common random numbers) in a process pool.
4. The ResNet's first choice is kept unless an alternative beats it on score, win rate, and a paired lower confidence bound over at least 24 worlds.

`strategy_used` in the output (`forced_single_legal`, `base_resnet`, `endgame_exact`, `pimc_rollout` for play; `bid17_net_fast` / `sl_fast` / `mc_bid_rollout` for bid; `double20_net_fast` / `fast_heuristic` / `mc_double_rollout` for double) shows which path ran. `search_bid` and `search_double` share the process pool, `_run_until_deadline` (which sizes tasks from measured speed) and the batched rollouts in `rollout.py`.

### Final-engine notes (v2.10)

- **Belief:** `belief.sample_determinizations` uses `BeliefNetTransformerV2` (`weights/belief/belief_v1.npz`, `meta_arch=8`) when present; `DOUDIZHU_BELIEF_PATH=off` uses the rule-based sampler. Hard constraints (deck conservation, exact hand sizes, locked landlord bottom cards) hold for every sampled world; `tests/test_belief_net.py` checks them.
- **Rollouts:** plies 1–2 use `FastResnet` (a Student Top-8 pre-filter on leads with more than 8 legal moves), later plies use `FastRolloutStudent` (`weights/student/`); the Landlord resolves late rollout tails with the exact C++ solver.
- **Endgame:** `endgame_exact` uses stratified 48-world sampling (up to 96 on close calls) and a PIMC double-check that vetoes Farmer overrides caused by double-dummy telepathy.
- **Immutable weights:** never overwrite `weights/resnet/`; fine-tuned ResNets go in `weights/resnet_sft/`. Benchmarks against the "raw ResNet" use the original weights.
- **C++ and Python must agree:** the student encoders (`encode_student_*_c`) are bit-exact with `rollout_student.py` (tested in `tests/test_rollout.py`).
- **Research:** `research/eval_suite.py` runs the locked symmetric benchmarks; `research/ledger.json` records every version and rejected experiment; `research/render_artifact.py` builds the public report. To compare with the frozen original engine, check out tag `v0.0-baseline` in a worktree.

### Invariants across files

- **Move rules are implemented twice**, in `cards.py` and `cpp/endgame.cpp`. Change both; fuzz tests in `test_endgame.py` compare them.
- **Rollouts are implemented twice:** `rollout.simulate_batch` plays many games in lockstep and is what searches use; `_simulate_rollout_outcome` in `search.py` plays one and is the reference (and the path for registry subclasses and mocks). `rollout.py` also has its own observation encoders. Change both; `test_rollout.py` compares them.
- **`FastResnet` and `FastAdp`** in `models.py` recompute the forward passes of the PyTorch modules and must follow any change to them.
- **The ctypes signature** in `endgame.py` must match the `extern "C"` functions in `endgame.cpp`.
- **Scoring:** `classic_terminal_score` in `state.py` is the reference. The solver implements bombs and spring itself, returns a per-farmer-unit score from the landlord's side, and knows nothing of individual doubling multipliers; `_endgame_landlord_score_to_player_score` in `search.py` applies those and the `max_multiplier` cap.
- **Observation encoders** in `models.py` must match the upstream training code bit for bit, including the odd constants in `_RESNET_*_X`. The ResNet upstream comparison is one of the skipped tests, so a passing suite does not validate an encoder change.
- **ResNet score scale:** about ±0.125 is a win or loss with no bombs, and `resnet_to_adp` multiplies by 8. The pruning gaps and margins in `search.py` are tuned to this scale.
- **Hidden information:** the landlord's unplayed bottom cards are locked into the landlord's hand in every sampled world.
- **stdout is JSON only**, except in `interactive`, which prints one-line text replies. Logs go to stderr.

### Easy to get wrong

- `rollout_policy="adp"` (the default) runs `hybrid_student_top8` when `weights/student/` is present (ResNet for plies 0–2 with a Student Top-8 pre-filter on leads with >8 moves, then `FastRolloutStudent`), or ResNet + ADP hybrid when student is disabled. Pure ADP is `"adp_fast"`. Some docstrings say otherwise.
- `"adp_fast"` and `mode="endgame"` are not CLI flag choices, but can be set as keys in the JSON payload. Payload keys (`budget`, `mode`, `workers`, ...) override CLI flags.
- `cards` in `play` output holds integer codes, while `legal` output holds string tokens. Each comes from a different `_format_action_obj` (`search.py`, `cli.py`).
- The process pool uses `spawn` and starts cold only with at least 2.5s of budget left. It is also skipped for `workers=1`, for `ModelRegistry` subclasses or mocks, and under `python -c` or stdin scripts. In those cases search silently runs in-process, so `interactive` at its default 1s budget is single-process unless a longer search has already started the pool. Worker functions must stay at module top level to be picklable.
- `models.py` sets thread-limit environment variables before importing numpy and torch; keep that order.
