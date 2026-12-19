# Batched full-action Monte Carlo controller

Code for **Section VII.C–G of the final T10 SLLM report**: Qwen3-4B selects
Continue, informed Restart, two-candidate Branch or Stop, executed by a frozen
Qwen3-14B. This directory contains only batched MC and its shared dependencies.

## Training objective and frozen boundaries

One update selects **8 distinct training questions**, with one existing state
randomly chosen for each question. Every state receives **all 4 actions × 2
independent terminal rollouts**. These 64 outcomes are collected with controller
weights fixed. Average the two utilities within each state/action, then maximize

```text
Q_hat(s,a) = mean_{k=1,2} correct_k * (1 + 0.1 * terminal_remaining_k / 4096)
J(theta) = mean_{8 states} [sum_a pi_theta(a|s) * Q_hat(s,a)
                         - 0.02 * KL(pi_theta(.|s) || pi_initial(.|s))]
loss = -J(theta)
```

Returns and the saved initial-controller reference are detached. Each state's
probabilities multiply its own action returns before averaging eight losses.
There is exactly one AdamW step per complete block: learning rate 1e-4, weight
decay 0, gradient norm cap 1. No PPO ratio, reward normalization or entropy bonus.
Actions are enumerated during training; **greedy selection is evaluation only**.

The 4B BF16 backbone is frozen except rank-8/alpha-16 LoRA on q_proj/v_proj.
The trainable FP32 last-token head is LayerNorm → 512/GELU → 128/GELU → 4 logits
with masked softmax; input limit 6144. The 14B executor is entirely frozen.
Exact model/tokenizer revisions and configuration are in
[configs/train.b8k2.json](configs/train.b8k2.json).

## State, data and execution protocol

Decision input contains exactly `state_id`, `problem_id`, `prompt_ids`,
`prefix_ids`, `total_budget`, `spent_tokens`; IDs identify records and are not
text features. Gold answers, future suffixes and measured rewards remain in
separate scoring/provenance files. Original solver token IDs are preserved.
One question's states always stay in the same split (seed 42; 80/10/10%).

The archived filtered pool had 1554 questions / 3539 states, after excluding 300
questions without independent gold and two with unparseable references:

| Split | Questions | States |
|---|---:|---:|
| Train | 1243 | 2835 |
| Validation | 155 | 348 |
| Internal test | 156 | 356 |

The same pinned, unquantized 14B generated all training prefixes. Human-defined,
programmatically applied cuts of 512/1024/2048 tokens contributed 1243/988/604
training states; these are not manually annotated semantic boundaries.
The repeated 32-question validation uses the existing 20–50% interruption plan
(actual cuts 836–2035), a different cut distribution. It is separate from the
report's 200-question baseline study.

The 4096-token output ledger includes prefix, inserted controls, discarded
paths, selector and completion; question prompt tokens are excluded. An action
has at most 512 charged tokens. States need at least 1024 tokens remaining.
Shared completion reserves 256 tokens for final answering. Stop answers within
its action allowance and does not run subsequent shared completion. Sampling:
temperature 0.6, top-p 0.95, top-k 20.

Continue calls BF's `continue_action` with the shared `NaturalCompletion` policy;
it is not the entire BF Wait procedure or the Adaptive controller. Informed
Restart can inspect old reasoning but shared completion sees question + new
reasoning, without refunding old costs. Branch preserves the **historical
all-candidates-to-completion fallback**, not the later revised Branch adapter.
The exact three upstream repository commits are pinned in
[configs/executor-repositories.lock.json](configs/executor-repositories.lock.json).
They are dependencies, not redistributed source; private dependencies require
their owner's access authorization.

## Install and run

Run commands from this directory, in a separate Python environment. The recorded
Linux/Python 3.12 GPU stack is in `requirements-gpu-recorded.txt`. It is separate
from the umbrella repository's SC environment. The optional `hf` extra is a
convenience range, not the historical reproducibility lock.

```bash
cd batched_mc
python -m pip install -e .
# GPU reproduction, explicitly when preparing a real training environment:
python -m pip install -r requirements-gpu-recorded.txt
python scripts/fetch_executor_repos.py
```

No private data, weights, credentials or cloud account records are included.
Supply the existing prepared JSONL files at the paths in the config. To split
authorized six-field state records and separate labels:

```bash
python -m controller_mc_batched prepare --states /path/states.jsonl \
  --labels /path/labels.jsonl --output data/prepared
```

The archive-specific historical filtering script is also retained:
`python scripts/prepare_filtered_data.py --archive INPUT.zip --audit AUDIT.json
--output data/rl-fixed-filtered-2026-12-04`. Its audit and archive must be provided
separately. Neither command generates new model trajectories or semantic cuts.

```bash
# Explicit real training; the historical planned target was 200, stopped at 117.
python -m controller_mc_batched train --config configs/train.b8k2.json \
  --output runs/train --backup /persistent-volume/batched-mc
# Or launch with the portable 30-minute process monitor:
python scripts/watch_train.py --config configs/train.b8k2.json --output runs/watched
```

Every completed update atomically saves policy, AdamW, initial reference,
Python/Torch/CUDA RNG and cursor. Partial results can be reused only with matching
run/config/data/protocol/source identities; interrupted blocks never update.
The CLI saves immutable milestone copies every 50 updates. The optional backup
is refreshed at each completed state and update. Use durable storage; the
portable watcher does not provision cloud nodes. Create `runs/watched/STOP`
or interrupt the watcher to disable recovery. No historical job IDs, credentials
or active cloud schedules are shipped.

```bash
python -m controller_mc_batched train --config configs/train.b8k2.json \
  --output runs/resumed --resume runs/train/latest.pt --replay runs/train/rollouts.jsonl
python -m controller_mc_batched make-plan --config configs/train.b8k2.json \
  --output data/validation-plan.json
python -m controller_mc_batched evaluate --checkpoint runs/train/step-0050.pt \
  --plan data/validation-plan.json --output runs/eval50
python -m controller_mc_batched evaluate --checkpoint runs/train/step-0050.pt \
  --plan data/validation-plan.json --fixed-action continue --output runs/continue50
```

Evaluate exact step 100 analogously, on a separate evaluation device or after
training releases the GPU. Use the archived plan for historical replay, rather
than creating a replacement. Fixed-action comparison uses the same question/action
solver seeds and original grader. Evaluation performs zero parameter updates
and checks checkpoint hashes. Do not reuse an output directory for another
policy, plan or checkpoint.

This release extracts shared runtime/reference helpers and removes unrelated
trainers; source fingerprints therefore differ from the original deployment.
Resume is exact within this release and deliberately rejects historical source
identities. Historical trusted checkpoints can still be used for evaluation
with the matching config paths, dependencies, plan and scorer. No claim is made
that repackaging alone independently reproduces the historical scores.

## Observed results in the final report

The run completed **117 optimizer updates**, 936 state appearances and 7488
terminal outcomes in complete blocks. Update 118 was interrupted and excluded.
This is not 936 unique training questions.

| Exact checkpoint / reference | Correct | Accuracy | Continue | Other actions |
|---|---:|---:|---:|---:|
| Step 50 | 18/32 | 56.25% | 32 | 0 |
| Step 100 | 18/32 | 56.25% | 32 | 0 |
| Fixed Continue | 18/32 | 56.25% | 32 | 0 |

The two evaluated checkpoints make identical choices and answers. The observed
failure is collapse to Continue with no validation improvement. Step 117 was
not capability-evaluated; planned 150/200 checks were cancelled. **There is no
200-question accuracy for this batch-trained controller.** Training utility is
not held-out accuracy. `configs/report-alignment.json` records these boundaries.

## Offline verification and plots

```bash
python -m unittest discover -s tests -v
python -m controller_mc_batched synthetic-demo --output runs/synthetic-demo
# With the optional plots extra and your real metric/summary files:
python scripts/plot_metrics.py --metrics runs/train/metrics.jsonl \
  --validation 50=runs/eval50/summary.json 100=runs/eval100/summary.json --output plots
```

The CPU checks cover 64 independent outcomes, state/action pairing, one optimizer
update per block, exact optimizer/RNG resume and reuse of partial outcomes after
a synthetic worker fault. The demo uses a tiny fixture and synthetic outcomes;
it does not download models, issue paid inference or demonstrate model quality.
