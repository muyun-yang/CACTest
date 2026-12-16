# CACTest

The group's umbrella repository for experiments. Each member maintains their method in its own repository; this repository pins selected commits of those repositories as Git submodules, which GitHub shows as "method directory @ commit".

| Submodule | Repository | Owner |
|---|---|---|
| self_consistency | https://github.com/muyun-yang/self-consistency | Muyun |
| budget_forcing | https://github.com/ml7523/budget-forcing | Yuetong |
| adaptive_restart | https://github.com/bowenwan6/adaptive-restart | Bowen |
| shared_state_builder | https://github.com/ml7523/shared-state-builder | Yuetong (shared data generation) |

`shared_state_builder` generates the truncated reasoning states that every method shares; it does not run the BF, Continue or Branch actions. Other members can add their method repositories the same way.

## adaptive_restart (Bowen)

This submodule has two parts:

1. **Adaptive Continuation (baseline).** At every 512-token checkpoint, the model is made to write a one-line probe answer. A small forecaster (logistic regression on 11 black-box signals: position, token confidence and entropy, the rate of "Wait"-like phrases, and how stable the probe answer is) predicts ψ(h), the chance of a correct answer if the model thinks h more tokens and then answers. The rule continues if some h gives ψ(h) − λh > ψ(0); otherwise it stops and forces the answer. It only decides between continuing and stopping, and it is the state-quality baseline that the action-value controller has to beat.
   - Shared train200, B = 4,096, replay of stored trajectories: 83.5% accuracy with 2,331 mean charged tokens. Forcing the answer at B gives 85.0% / 2,580; the oracle stop (upper bound) gives 91.0% / 1,218.
2. **Restart action.** Restart implemented under the team's action contract. By default it is *informed*: the model sees its earlier reasoning, marked as possibly wrong and not to be repeated. The new attempt gets at most Δ = 512 tokens, and the shared policy then writes the answer. When to restart is the team controller's decision; this repository does not choose actions online.
   - 2026-11-10 action run (earlier protocol, to be rerun with the shared policy): informed Restart beat Continue at the 512, 1,024 and 2,048-token cut points, by 4.9 to 8.4 points.

Details, data and commands to reproduce are in the submodule's [README](https://github.com/bowenwan6/adaptive-restart#readme).

## Cloning

```bash
git clone --recurse-submodules git@github.com:muyun-yang/CACTest.git
cd CACTest
```

In an existing checkout, save your local changes, pull the umbrella repository, then run:

```bash
git submodule update --init --recursive
```

If you previously cloned a plain-directory or subtree version, back up your changes first; if leftover directories get in the way of the migration, clone again into a new directory.
Access to private submodules is managed separately: members need access to each method repository, and access to CACTest alone cannot open or download private submodule code.

## Shared truncated-state data

First, `shared_state_builder` generates full token trajectories with plain Single inference on Qwen3-14B BF16, then picks the cut points. It outputs `trajectories.jsonl`, `states.jsonl` (shared by all actions) and `labels.jsonl`, which is **never passed to an action**. Each state stores the exact `prompt_ids`/`prefix_ids` and `total_budget`, `spent_tokens` and `remaining_tokens`. Every method should read the same `states.jsonl` and the same set of `state_id`s, with the same model checkpoint, tokenizer and action protocol.

The public submodules do not copy the full MATH-500 test file; the first run downloads it from a pinned Hugging Face URL and checks its SHA-256. Installation, running and `--resume` are described in the [generator README](https://github.com/ml7523/shared-state-builder#readme). A full 14B BF16 generation needs a GPU that can hold the model; check your resources before running it.

This update also points the `budget_forcing` submodule to a version that supports these states. Its `run_action(backend, state, action="continue" | "budget_forcing", protocol=..., seed=...)` takes the token IDs and remaining budget above and returns a common `status`, `done`, `final_answer`, `finish_reason`, new and cumulative token costs, and traces. The exact protocol and known interface differences are in the [BF action document](https://github.com/ml7523/budget-forcing/blob/main/docs/SHARED_ACTION_INTERFACE.md). The generator only creates states and the BF submodule runs actions; their pointers are updated separately.

## Updating the SC pointer

Commit and push in the SC repository first, then run this from the CACTest root:

```bash
git pull --ff-only origin main
git -C self_consistency fetch origin main
git -C self_consistency checkout origin/main
git add self_consistency
git commit -m "Update SC version"
git push origin main
```

Save any changes inside the submodule before the checkout. The umbrella repository pins one specific commit and does not follow new commits in the method repository automatically.
SC installation, tests and running are described in the submodule's README; this repository does not sync through subtree.

Installation and running for Budget Forcing, Adaptive/Restart and the shared data generator are in each submodule's README. To update another pointer, replace self_consistency in the example above with that directory, and check the target branch or commit of its repository.
