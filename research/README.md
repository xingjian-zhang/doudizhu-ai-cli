# Reproducing the engine evaluations

Use the [source installation](../README.md#quick-setup) and run from the repository
root on a compute node. Keep large datasets and checkpoints outside the checkout.
Each script supports direct invocation and the equivalent Python module command.

## Frozen inputs

[The manifest](frozen.json) pins the three suites and shipped weights. The runtime
normally chooses a fine-tuned landlord when available. Generation explicitly uses
the original ResNet for all three seats. Check the generated files before using them.

```bash
.venv/bin/python -m research.eval_suite generate --out-dir build/frozen --force
for suite in deals_dev100 deals_test200 endgame_dev100; do
    cmp "research/$suite.json" "build/frozen/$suite.json" || exit 1
done
.venv/bin/python -m research.eval_suite eval --suite research/deals_dev100.json \
    --label smoke --limit 1 --budget 0 --procs 1 --json-out build/pairs.json
```

The evaluation swaps roles on every deal. Use the two scores for that deal as a
pair. The historical 200 deals were reused during model selection. For a new
strength claim, freeze the policy first and evaluate on fresh deals. Repeating
the same deals with another seed does not double the independent sample size.

The bidding and doubling outcome cache records ordered deals, seats, policy and
the actual per-seat ResNet hashes. If the cache predates this format or differs
from the requested experiment, pass a fresh --cache path. Preserve historical
results for comparison. Calibration uses --bench-dir for its own files.

## Generation and training

```bash
.venv/bin/python -m research.gen_distill_v2 --games 10 --shards 3 --procs 2 \
    --out-dir build/pool
.venv/bin/python -m research.train_bid_double --data-dirs build/pool \
    --out-dir build/bids --val-shards 1 --epochs 1 --seed 42
```

Fix --shards, --shard-offset and batch size when changing worker count. Omitting
--shards retains one logical shard per worker up to the number of requested items.
Use a new directory or unused offset for each run. Keep gen_selfplay_data and
gen_distill_v2 separate because only v2 distillation shards include bottom cards.
Check each generator's JSON sidecar for the seed, sample counts and completion.
Endgame labels require at least eight solved worlds per state.

Training records ordered paths and file hashes in split.json or a per-seat
equivalent. Keep directory order stable. Bid training sorts all paths together,
student training keeps directory order, and each takes validation shards from
the tail. A byte-identical duplicate shard is rejected even under a new name.
The check does not detect individual samples shared by different files.
Start a new output directory for a different split or configuration.
ResNet fine-tuning starts from raw weights and requires a new checkpoint path.
Belief --resume and student --init-ckpt initialize weights only.

Submit the Slurm wrappers from the checkout. Override account, partition, CPU
count and log destination with sbatch options. Both scripts use the allocated
CPU count. The evaluation wrapper takes the same generate or eval subcommand
as eval_suite. The data wrapper runs gen_selfplay_data.

## Reports and archives

```bash
.venv/bin/python -m research.render_artifact --out docs/doudizhu_ai_sota_report.html
.venv/bin/python -m research.real_games --source real
```

[ledger.json](ledger.json) contains the historical summaries. The renderer uses
the primary run for curves and paired errors. The v2.10 two-seed mean is
descriptive. The [slide deck](../docs/doudizhu_ai_strongest_method.pptx) is a
manually maintained snapshot. The [old HTML](base_report.html) is archival.
Neither is input to the renderer. The technical report has a separate LaTeX build.

Real-game JSON separates configurations by engine, mode, root policy and observed
move budgets. A legacy replay without turn budgets is labelled unknown. Inspect
the groups before exporting LaTeX, which rejects mixed configurations.
