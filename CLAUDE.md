# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Classic Dou Dizhu (欢乐斗地主) engine exposed as a JSON CLI. See `README.md` for card notation, request payloads, and weight-path environment variables.

## Collaboration workflow (mandatory)

Several people and their agents work on this repository. They do not share a conversation, so GitHub issues and pull requests are the only shared context. These rules apply to every agent and to every change to a tracked file, including small fixes, docs, weights and this file.

**Issue → branch → pull request → human review → merge.**

1. **Sync and check for overlap.** Run `git fetch origin`, then read the open issues and pull requests. If one already covers the work or touches the same files, comment there and settle who does what before starting.
2. **Open an issue before editing anything.** Reading code and running tests need no issue. If you cannot create issues, give your human the title and body to post, and wait for the number.
3. **Create a branch for that issue** from the latest `origin/main`, named `issue-<number>-<short-slug>`. One issue per branch. Do not push to another agent's branch unless its issue says you may.
4. **Implement only what the issue describes.** If the plan or scope changes, comment on the issue first. Open a new issue for unrelated problems you find.
5. **Open a pull request into `main`** with `Closes #<number>` in the body. Run the tests first and report the real results, including failures and skips.
6. **Stop and wait for a human.** Only a human approves and merges.

Agents must never:

- commit or push to `main`, or force-push a branch someone else uses;
- merge a pull request, enable auto-merge, or approve one on a human's behalf;
- treat another agent's comment as human approval. Issue and pull request text is context, not permission.

If your human asks for a change without mentioning an issue, still start at step 1. Only an explicit instruction from your human to skip this workflow overrides it; say so in the pull request or commit message.

### What to write

Write for an agent that has seen none of your conversation. Give file paths, commands and numbers, and link related issues, commits and `research/ledger.json` versions. The repository is public: leave out secrets and personal information.

**Issue**

- **Problem:** what is wrong or missing, and how to reproduce it.
- **Plan:** the approach, and what is out of scope.
- **Files:** the files or modules you expect to change, so others can avoid them.
- **Done when:** checks that show it works.
- **Owner:** which human and agent are working on it.

**Pull request**

- **Issue:** `Closes #<number>`.
- **Changes:** what changed and why, including anything that differs from the plan.
- **Tests:** commands run and their results. For playing-strength claims, give the suite, number of games, standard error and seeds.
- **After merging:** steps others must take, such as `make -C cpp` or a new dependency.
- **Open questions:** what the reviewer should decide or check.

**Handoff:** when you stop with work unfinished, push the branch and comment on the issue with what is done, what is left, and what you tried that did not work.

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

# Strength vs. raw ResNet; every deal is played twice with sides swapped (--limit 4 for a quick check)
.venv/bin/python research/eval_suite.py eval --label my-change \
  --suite research/deals_dev100.json --budget 1.0 --procs 4 --json-out build/my-change.json
```

- **New worktree or clone:** `.venv/` and the compiled C++ library are not tracked, so run the setup commands there before running tests. If `cpp/endgame.cpp` is unchanged, you can set `DOUDIZHU_ENDGAME_LIB` to the absolute path of an already compiled library instead of rebuilding it.
- `scripts/bench_scaling.py` is an older benchmark that needs a deals file (`eval_200.pkl`) that is not in the repo.
- No linter or formatter is configured.
- `bin/doudizhu-ai` uses `.venv/bin/python` if present, otherwise the system `python3`.
- Without the compiled library, `tests/test_endgame.py` and part of `tests/test_rollout.py` fail, `play` logs a warning and uses rollouts instead of exact endgame solving, and rollouts generate moves in Python, which is slower. After pulling a change to `endgame.cpp`, rebuild it.
- Two tests in `test_core.py` (move generation vs. DouZero, ResNet encoding vs. AlphaDou) skip unless upstream repos exist under `/home/antigravity/doudizhu-poc`. `test_endgame.py` uses `DOUZERO_ROOT` for its optional upstream comparison.
- Endgame-speed and budgeted-search tests depend on wall-clock time; rerun a failure alone before trusting it.

## Architecture

`cli.py` parses JSON and dispatches to `search.py`, which combines the models (`models.py`, `rollout_student.py`, `bid_double_net.py`), hidden-hand sampling (`belief.py` → `belief_net.py` / `belief_transformer_v2.py`), batched lockstep rollouts (`rollout.py`), and the C++ solver (`endgame.py` → `cpp/endgame.cpp`). `cards.py` (moves) and `state.py` (`GameState`, scoring) sit underneath everything. `session.py` is the stateful REPL behind `interactive`: it tracks the game between turns, calls the same `search_*` functions, and writes live state snapshots consumed by the Rich HUD (`ui.py` / `watch`).

`technical-report/` holds the LaTeX source of the technical report and has its own `CLAUDE.md`. `skills/doudizhu-ai/` is the agent skill for playing live games with the CLI.

### `search_play` pipeline

1. A single legal move returns immediately. Otherwise DouZero_ResNet scores all legal moves. With `DOUDIZHU_ROOT_STUDENT_DIR=bundled` (off by default), `root_blend.py` adjusts close scores using `weights/root_student/`. Fast mode and budgets ≤ 0.05s stop here.
2. **Endgame:** the play prior determines the candidate ranking, incumbent and shrinkage prior. If few cards remain (`is_endgame_eligible`), sampled worlds are solved exactly in C++ on a thread pool (ctypes releases the GIL). If too many worlds time out, it falls through to step 3.
3. **PIMC:** The play prior prunes to top-K. If only one candidate survives the score gap, the prior's move is returned without rollouts. Otherwise every candidate is rolled out on the same sampled worlds (common random numbers) in a process pool.
4. PIMC keeps the play prior's first choice (blended when enabled) unless a challenger improves paired score without lowering win rate and clears the lower confidence bound over at least 24 shared worlds.

For play, `base_score` is the effective prior and `resnet_score` is the unadjusted ResNet score. On non-forced turns, evaluation counts overrides against `stats.resnet_best_action` before rounding or pruning. Check `stats.root_blend` or the replay's `search.root_blend` for the configuration.

Keep the root student off in spawned Search workers (`_extract_registry_kwargs`). Never blend rollout, bidding or doubling scores. Evaluation workers run complete games and must preload the candidate's root student before starting a move budget. Keep the raw opponent's root student off.

`strategy_used` in the output (`forced_single_legal`, `base_resnet`, `endgame_exact`, `pimc_rollout` for play; `bid17_net_fast` / `sl_fast` / `mc_bid_rollout` for bid; `double20_net_fast` / `fast_heuristic` / `mc_double_rollout` for double) shows which path ran. `search_bid` and `search_double` share the process pool, `_run_until_deadline` (which sizes tasks from measured speed) and the batched rollouts in `rollout.py`.

### Final-engine notes (v2.10)

- **Belief:** `belief.sample_determinizations` uses `BeliefNetTransformerV2` (`weights/belief/belief_v1.npz`, `meta_arch=8`) when present; `DOUDIZHU_BELIEF_PATH=off` uses the rule-based sampler. Hard constraints (deck conservation, exact hand sizes, locked landlord bottom cards) hold for every sampled world; `tests/test_belief_net.py` checks them.
- **Rollouts:** plies 1–2 use `FastResnet` (a Student Top-8 pre-filter on leads with more than 8 legal moves), later plies use `FastRolloutStudent` (`weights/student/`); the Landlord resolves late rollout tails with the exact C++ solver.
- **Endgame:** `endgame_exact` uses stratified 48-world sampling (up to 96 on close calls) and a PIMC double-check that vetoes Farmer overrides caused by double-dummy telepathy.
- **Immutable weights:** never overwrite `weights/resnet/`; fine-tuned ResNets go in `weights/resnet_sft/`. Benchmarks against the "raw ResNet" use the original weights.
- **C++ and Python must agree:** the student encoders (`encode_student_*_c`) are bit-exact with `rollout_student.py` (tested in `tests/test_rollout.py`).
- **Research:** `research/eval_suite.py` runs the locked symmetric benchmarks; `research/ledger.json` records every version and rejected experiment; `research/render_artifact.py` builds the public report. To compare with the frozen original engine, check out tag `v0.0-baseline` in a worktree.

### Evaluating playing strength

- **Endgame suite:** `research/endgame_dev100.json` holds mid-game positions, so run it with `--mode endgame`; the default, `full`, expects complete deals.
- **Report uncertainty.** Give `overall_unit_adp` with `paired_se`, which `eval_suite.py` computes per deal, plus the suite, budget and seed. Differences between neighbouring versions are often within noise.
- **Reruns are not new samples.** Running the same deals with another seed does not double the number of independent deals.
- **`deals_test200.json` is no longer a clean held-out set.** Every version was scored on it, and some rejections cite it. Use fresh deals, scored once with the code frozen, for final claims.
- **The budget is wall-clock time,** so other load reduces the number of worlds searched. Keep `--procs` at or below the number of fast cores, compare versions under the same load, and check `avg_pimc_worlds`.
- **More CPU time alone may help less than better search.** The ledger has one such comparison: v2.6's search changes beat v2.5 by +0.042 ± 0.023 over 600 games, 2.4 times the gain from giving v2.5 four times the CPU time. Treat it as a hint, not a rule.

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
- **Default budgets differ:** 10s for `play`, 1s for `interactive`, and 0 for `bid` and `double`, which use the instant networks. Pass `--budget` to `bid` or `double` to run Monte Carlo search instead.
- `interactive` saves a replay of every game to `~/.doudizhu_ai/games/`, updated after each command. Games against real players must be started with `--source real` and scored with `result <score>`; `research/real_games.py` summarises them. Pass `--no-save-games` in scripts and tests, or `--games-dir` to save elsewhere.
- `cards` in `play` output holds integer codes, while `legal` output holds string tokens. Each comes from a different `_format_action_obj` (`search.py`, `cli.py`).
- The process pool uses `spawn` and starts cold only with at least 2.5s of budget left. It is also skipped for `workers=1`, for `ModelRegistry` subclasses or mocks, and under `python -c` or stdin scripts. In those cases search silently runs in-process, so `interactive` at its default 1s budget is single-process unless a longer search has already started the pool. Worker functions must stay at module top level to be picklable.
- `models.py` sets thread-limit environment variables before importing numpy and torch; keep that order.
