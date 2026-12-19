# SLLM Final Project: Test-Time Compute for Mathematical Reasoning

> **Course:** COMS E6998 008, Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University<br>
> **Semester:** Fall 2026<br>
> **Instructor:** Dr. Kaoutar El Maghraoui<br>
> **Team:** Group 10<br>
> **Theme:** Test-time compute allocation for mathematical reasoning

This README follows the suggested course template, adapted to a repository of
independently maintained method submodules. The original project was titled
*Learning the Value of Computation: Counterfactual Action-Value Control for
Test-Time Reasoning*. The current paper is *Test-Time Compute for Mathematical
Reasoning: A Survey and Empirical Study*.

**Official submission:** Friday, December 18, 2026, 11:59 pm ET. One member
submits for T10 at CourseWorks → Assignments → Final Project Submissions.
Upload the exact two PDF files in `deliverables/` and put the public repository
URL in the submission comment. Presentation PDF is explicitly accepted.

**Readiness:** the deliverable PDFs and reproducible SC artifacts are assembled.
The package does not conceal outstanding requirements: BF/Adaptive are not
anonymously readable, Chen's final code is not supplied, and the complete
multi-method compute/environment ledger is not supplied. See
[READY_STATUS.md](READY_STATUS.md). A public parent alone does not fix private
submodules or mismatched experimental protocols.

## Team and contributions

| Member | GitHub | Primary responsibility |
|---|---|---|
| Muyun Yang | [muyun-yang](https://github.com/muyun-yang) | SC baseline, Branch action, evaluation and shared data |
| Yuetong Lin | [ml7523](https://github.com/ml7523) | BF baseline, Continue action, shared-state generator |
| Bowen Wang | [bowenwan6](https://github.com/bowenwan6) | Adaptive continuation, Restart action, forecaster/replay |
| Chen Shi | [chen172225](https://github.com/chen172225) | Controller training and shared-policy integration |

Contribution statements are drafts for each author to confirm and synchronize
with the paper:

- **Muyun Yang:** Implemented SC generation, mathematical-equivalence voting,
  evaluation support, and the Branch adapter. Ran the preliminary local and
  final 14B SC experiments, packaged raw results and CPU diagnostics, and
  contributed shared trajectory collection.
- **Yuetong Lin:** Developed BF and Continue components and the shared-state
  generation infrastructure. Contributed data collection and baseline
  measurements; final run settings and raw logs require her confirmation.
- **Bowen Wang:** Developed Adaptive/Restart components, forecaster/replay
  experiments, and evaluator fixes. Contributed shared trajectories and the
  adaptive baseline analyses.
- **Chen Shi:** Developed the controller experiments and action/common-policy
  integration described in the team presentation. Final code, training details,
  artifact links, and contribution wording require his confirmation.

## Links and deliverables

| Item | Location | Status |
|---|---|---|
| Umbrella repository | [CACTest](https://github.com/muyun-yang/CACTest) | Git submodules; exact pins recorded in repository and source manifests |
| SC code and artifacts | [self-consistency at 3162f7f](https://github.com/muyun-yang/self-consistency/tree/3162f7f) | Published, including complete raw runs and diagnostics |
| BF implementation | [budget-forcing at 947491c](https://github.com/ml7523/budget-forcing/tree/947491c) | Parent-pinned snapshot; final 14B release needs owner confirmation |
| Adaptive / Restart | [adaptive-restart at c1ab3e3](https://github.com/bowenwan6/adaptive-restart/tree/c1ab3e3) | Includes shared train-200 replay documentation |
| Shared-state generator | [shared-state-builder at e099be5](https://github.com/ml7523/shared-state-builder/tree/e099be5) | Data preparation; separate from actions and baseline inference |
| Controller training and shared-policy integration | [batched_mc](batched_mc/) | Data preparation; separate from actions and baseline inference |
| Paper PDF | [T10_SLLM_Final_Paper.pdf](deliverables/T10_SLLM_Final_Paper.pdf) | Final Overleaf export: 11 pages total, with 10 body pages and references on page 11 |
| Paper LaTeX source | [sources/paper/](sources/paper/) | Earlier repository snapshot; the final Overleaf source has not yet been synchronized |
| Current presentation | [T10_SLLM_Final_Presentation.pdf](deliverables/T10_SLLM_Final_Presentation.pdf) | 17-slide final-format PDF; repo URL on first and last slides |
| Editable presentation source | [Beamer source and speaker guide](sources/presentation/) | PDF is an accepted official format; no PPTX conversion is required |
| Submission checks | [READY_STATUS.md](READY_STATUS.md) | Separates verified artifacts from missing confirmations |

Private subrepositories require their own access permissions. Access to CACTest
alone does not grant access to a private submodule.

## 1. Theme and research questions

We study how a frozen reasoning model should spend a limited inference-time
budget: on multiple solutions, longer reasoning, or adaptive action choices.
The project compares three baseline strategies and a learned controller. The
questions are:

1. How do depth, breadth, verification and adaptive control differ in signals,
   training requirements and resource costs?
2. What automatic accuracy, actual generated-token use and recorded latency
   are observed at explicit budgets, and which comparisons are justified?
3. Does learned action selection improve on a fixed Continue reference?

**Changes since the proposal:** the final baseline input uses 200 fixed MATH
training-source questions, rather than the original broad multi-benchmark plan.
The earlier 1.7B/RTX4060 MATH-500 experiments remain a separate preliminary study.
The final 14B methods share the intended question package, but hardware,
online/replay execution and completion policy are not all matched. We do not
claim a fully controlled four-way latency comparison.

## 2. Map of the field

| Category | Allocation question | Core references |
|---|---|---|
| Sequential reasoning / scaling | How much to extend one reasoning path? | [Wei et al., CoT](https://arxiv.org/abs/2201.11903); [Muennighoff et al., s1](https://arxiv.org/abs/2501.19393) |
| Parallel sampling | How to generate and aggregate alternatives? | [Wang et al., SC](https://arxiv.org/abs/2203.11171); [Brown et al., Large Language Monkeys](https://arxiv.org/abs/2407.21787) |
| Verification and search | Which candidates or steps should receive more compute? | [Lightman et al.](https://arxiv.org/abs/2305.20050); [Snell et al.](https://arxiv.org/abs/2408.03314) |
| Adaptive control | When to stop or change the operation? | [Manvi et al.](https://arxiv.org/abs/2410.02725); [Zabounidis et al., Re-FORC](https://proceedings.mlr.press/v306/zabounidis26a.html) |
| Reasoning-policy training | How is the underlying reasoning behavior learned? | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) |

These categories overlap. Our BF and forecaster are adaptations, not full
reproductions of s1 or Re-FORC training pipelines. Math-Verify is an offline
mathematical scorer; it is not a learned online verifier for search.

## 3. Methods and setup

| Method / reference | Category | Role | Implementation / evidence |
|---|---|---|---|
| SC, N=2 | Parallel sampling | Sample two solutions and vote over mathematically equivalent answers | SC submodule; raw records at three budgets |
| BF | Sequential scaling | Extend one path with Wait and an answer reserve | BF submodule; final slide values distinguished from older pilot logs |
| Adaptive continuation | Adaptive stopping | Forecast whether more thinking is useful | Adaptive submodule; reported SGLang/PAT trajectory replay |
| Learned controller | Adaptive action choice | Select Continue, informed Restart, Branch or Stop | Batched full-action MC, B=8 states and K=2/action; [code](batched_mc/) |
| Always Continue | Fixed-action reference | Reference for learned routing | Same reported controller evaluation, B=4096 |
| Full-budget Single | One sampled solution | Needed for a matched SC breadth/depth control | Final SC N=1 follow-up prepared, not yet measured in this release |

### Shared task and budget contract

- **Executor:** Qwen3-14B BF16, thinking mode. SC pins model/tokenizer revision
  `40c069824f4251a91eefaf281ebe4c544efd3e18`; other owners must confirm their
  exact runtime pins rather than relying on the same model name.
- **Input:** [shared_baseline_train200_v1](https://github.com/muyun-yang/self-consistency/tree/3162f7f/counterfactual_pilot_bundle/shared_baseline_train200_v1),
  200 questions from the **train** split of
  [EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math),
  revision `21a5633873b6a120296cce3e2df9d5550074f4a3`. This is not MATH-500 test.
  The dataset repository lists an MIT license; no project-wide code license is
  inferred from that data license.
- **Separation:** fixed UID order and documented normalized-text exclusions
  against the reference dev-300, historical 1900, three pilot questions and
  MATH-500 texts. These are not semantic/pretraining contamination guarantees;
  complete training/tuning disjointness requires all owners' confirmation.
- **Prompt:** solve step by step and finish with `Final answer:`; exact template
  and prompt IDs are packaged. Gold is used only in offline scoring.
- **Budgets:** B=1024/2048/4096. SC divides B equally over N=2. Generated
  reasoning, answer and special tokens count; prompt/padding do not. Controls,
  probes, selector output and discarded action outputs must be charged where
  those operations occur.
- **Scorer:** `math500-v5-wrapped-labels`, Math-Verify 0.9.0. Missing/unparseable
  answers and vote abstentions count as incorrect. Automatic scores are not
  manually corrected accuracy.

### Execution environments

| Component | Hardware / execution | Known settings and limits |
|---|---|---|
| Final SC | One L40S, online vLLM | Python 3.11; vLLM 0.11.0; torch 2.8.0; Transformers 4.55.2; batch=2 problems; N=2; max context=16384; prefix caching; eager mode |
| Final BF | One L40S, team reported | One path; thinking cap=75% of B; at most 3 Waits; confirm final package versions, batch and timing boundary |
| Adaptive | One RADIX H100 source run, SGLang 0.5.21; offline replay | Forecaster trained on separate 300 problems; checkpoint every 512 tokens; λ=0 team setting; no online-policy latency |
| Controller | Qwen3-4B selector, frozen 14B executor | Pinned model/runtime configuration in [batched_mc](batched_mc/); exact step-50/100 validation on 32 states |
| Preliminary Single/SC | One local RTX4060, Transformers | Qwen3-1.7B and MATH-500 indices 10–209; separate experiment |

SC uses temperature 0.6, top-p 0.95, top-k 20, and seed
`(42 + problem_position) % 2**32`. These are not silently assumed to be
independently verified settings for every other method. Changing N changes
sampling/execution layout and does not guarantee identical first trajectories.

**Compute:** final SC records approximately 4.35 single-L40S engine hours over
the three completed runs. Earlier local 1.7B experiments record approximately
39.38 RTX4060 generation hours. Both exclude loading/other overhead and are
not a complete billed or allocated GPU-hour ledger. BF, Adaptive, controller
training and shared collection GPU-hours still require owner confirmation.

## 4. Results

### Final SC: shared-v5 automatic metric

| Total B | N | Correct / 200 | Auto accuracy | Mean actual tokens | Mean request latency | Per-sample length-limit rate |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 2 | 1 | 0.5% | 1023.34 | 22.63 s | 99.75% |
| 2048 | 2 | 6 | 3.0% | 1994.78 | 44.80 s | 89.50% |
| 4096 | 2 | 67 | 33.5% | 3469.81 | 79.79 s | 57.50% |

Source: [complete runs, manifests and metrics](https://github.com/muyun-yang/self-consistency/tree/3162f7f/results/team_train200_sc).
There are 200 distinct questions, 600 problem-budget records and 1200 sampled
outputs, not 600 independent evaluation questions.

**How measured:** SC request latency runs from batch submission to each
problem's final observed engine-step output, including both samples and enqueue
overhead; model loading and grading are excluded. It is not batch time divided
by batch size. The results use one generation seed policy; no multi-seed
confidence interval or statistically significant cross-method speedup is claimed.

**Quality check:** CPU replay of all 600 rows reproduces the saved raw text,
extracted answers, vote, score and token accounting with zero row mismatches.
This establishes automatic-metric reproducibility, not human semantic accuracy.
The published SC code suite passes 73 CPU tests.

### Other final measurements: retain their evidence boundaries

At B=4096 on the intended shared 200-question input:

| Method / reference | Auto correct / 200 | Auto accuracy | Mean charged tokens | Recorded latency | Evidence |
|---|---:|---:|---:|---:|---|
| SC, N=2 | 67 | 33.5% | 3469.81 | 79.79 s | Complete raw SC runs |
| BF | 105 | 52.5% | 2844.49 | 156.50 s | Final team slides; matching raw archive/timing needs confirmation |
| Adaptive, λ=0 | 167 | 83.5% | 2331 | Not measured online | Adaptive train-200 replay documentation |

These are descriptive measurements, not a fully hardware/protocol-matched
leaderboard. Adaptive replay cannot supply latency. BF timing and batching
need confirmation before computing speedup ratios.

The final report's batched-MC controller is a separate 32-question validation:

| Exact checkpoint / reference | Correct / 32 | Accuracy | Greedy actions |
|---|---:|---:|---|
| Batched MC, step 50 | 18 | 56.25% | 32 Continue |
| Batched MC, step 100 | 18 | 56.25% | 32 Continue |
| Fixed Continue, same plan | 18 | 56.25% | 32 Continue |

The run completed 117 updates (936 state appearances, 7488 complete-block
outcomes); update 118 and planned 150/200 evaluations were cancelled. Step 117
was not capability-evaluated. No 200-question score is attributed to this model.
See [batched_mc/README.md](batched_mc/README.md) for the objective, preparation,
pinned executor protocol, training/evaluation/recovery commands and offline tests.

### SC post-hoc diagnostic: terminal markers affect parsing

| B | Original automatic accuracy | EOS-cleaned sensitivity score |
|---:|---:|---:|
| 1024 | 0.5% | 0.5% |
| 2048 | 3.0% | 11.5% |
| 4096 | 33.5% | 45.5% |

The sensitivity script removes only trailing `<|im_end|>` / `<|endoftext|>`
spellings from isolated extracted answers. It does not change generation,
gold or the original default evaluator, and does not overwrite the main scores.
At the original metric, 199/194/133 questions have no parseable candidate;
none abstain because of a tied mathematical vote. The diagnostic also reports
first stored sample, exact-vote, mathematical-vote and gold-oracle coverage.
The oracle is not deployable, and the first B/2 sample is not a full-budget
Single baseline. Paired-bootstrap sensitivity intervals describe question
resampling, not uncertainty over generation seeds or semantic grading.

All methods must be uniformly rescored before reporting a corrected comparison.
See the [full diagnostic report](https://github.com/muyun-yang/self-consistency/blob/3162f7f/results/sc_diagnostics_20261216/REPORT.md).

### Compared with the literature

| Method family | Literature claim / mechanism | Observation here | Interpretation |
|---|---|---|---|
| SC | Marginalize across diverse sampled answers | Original score increases from 0.5% to 33.5% with budget, while extraction is also a bottleneck | N=2 at fixed total B is not the original paper's entire sampling regime; no matched final Single sweep is claimed |
| s1-style BF | Control reasoning length, including Wait interventions | Reported BF scores increase with B | Decoding-only Qwen3 adaptation; no full s1 training reproduction or isolated Wait-effect ablation |
| Re-FORC-style continuation | Predict the value of more reasoning | Replay saves about 10–20% tokens against its forced-answer reference while losing 1.5–5.5 accuracy points | Different forecaster/training setup; low-budget savings are largely associated with reservation policy |
| Learned action selection | Allocate future computation using the current state | Three reported variants obtain 75–78%, versus 78% Always Continue | No demonstrated accuracy gain from learned routing under this metric |

## 5. Discussion

The main lesson is that completion policy and evaluation interfaces matter as
well as nominal compute. Short SC candidates often fail to reach an answer,
and trailing control strings can prevent parsing even after an answer exists.
BF uses an answer reserve; Adaptive pays for probes and reserves capacity;
those interventions differ from natural SC completion.

The final controller results do not establish a gain over Always Continue.
Action diversity and agreement are not proof of correctness. A fixed action
reference, uniform scoring, complete costs and independent development
selection are necessary to interpret learned routing.

Accuracy-versus-token and latency plots are in the paper source ZIP. They
explicitly distinguish SC raw records, reported BF measurements and Adaptive
replay. We do not infer FLOPs, TTFT, TPOT, MFU, energy or four-way speedups from
output counts alone. Earlier 1.7B, 0.6B, H200 and historical restart studies
remain separate experiments.

## 6. Repository layout

The intended CACTest layout is:

```text
CACTest/
├── README.md
├── .gitmodules
├── CONTRIBUTING.md
├── self_consistency/       # pinned independent method repository
├── budget_forcing/         # pinned independent method repository
├── adaptive_restart/       # pinned independent method repository
├── shared_state_builder/   # pinned common data generator
├── sources/                # paper and presentation LaTeX
└── deliverables/           # exact PDFs to upload to CourseWorks
```

There is no single root requirements file or universal `run_all.sh` that
reproduces every final method. Dependencies, configs and data contracts live
in the method repositories. The final report's batched-MC controller and its
minimal shared runtime are included in [batched_mc/](batched_mc/); executor
repositories remain separately pinned dependencies. Private state archives and
model weights are not redistributed.

## 7. How to reproduce

For the assembled local package, exact pinned source is under `code_snapshots/`.
It is a local review archive, not a replacement for public child repositories.
After installing the pinned CPU dependencies, the root wrapper works with either
the public SC submodule or its local source snapshot:

```bash
python3 -m venv .venv-audit
source .venv-audit/bin/activate
python -m pip install -r requirements.txt
bash scripts/reproduce_cpu.sh
```

No model weights or GPU are loaded by this diagnostic command. The final root
README is intended to live at CACTest; the local package is additionally useful
for reviewing the exact source snapshots while child release issues are resolved.


### Clone pinned submodules

```bash
git clone https://github.com/muyun-yang/CACTest.git
cd CACTest
# These child repositories are anonymously readable:
git submodule update --init self_consistency shared_state_builder
```

For an existing clone, save local work before:

```bash
git pull --ff-only origin main
git submodule update --init self_consistency shared_state_builder
# Initialize BF/Adaptive too after the owners make them publicly accessible:
# git submodule update --init --recursive
```

Git submodules pin exact commits; they do not automatically track a child
repository's newest main branch. BF/Adaptive currently return anonymous 404; their owners must make the final
method code public (or authorize an equivalent public release) for full compliance. No credentials or model weights are stored in this README.

### CPU: reproduce the SC diagnostic tables without model generation

From the SC submodule, use Python 3.11 and a separate audit environment:

```bash
cd self_consistency
python3 -m venv .venv-audit
source .venv-audit/bin/activate
python -m pip install -r results/team_train200_sc/evidence/requirements-audit.txt
python scripts/analyze_sc_diagnostics.py
```

This checks the bundled raw artifacts and original evaluator source hashes.
It does not request a GPU or download a tokenizer/model. Outputs are written
under `results/sc_diagnostics_20261216/`; original runs are not rewritten.

For exact token-to-text and full saved scoring replay:

```bash
python scripts/replay_sc_evidence.py
```

That second command may download the pinned tokenizer if it is not cached;
it does not load model weights. Add `--local-files-only` when cached.

### GPU: regenerate the SC B=4096 result on Modal

From `self_consistency/`, prepare a separate Modal client environment:

```bash
python3 -m venv .venv-modal
source .venv-modal/bin/activate
python -m pip install modal==1.6.3
python -m modal setup

# Preview only: no GPU call.
MODAL_SC_GPU=L40S python -m modal run scripts/modal_sc_team.py \
  --total-budget 4096 --num-samples 2 --batch-size 2 --seed 42 --plan-only
```

The following command incurs cloud usage and loads the pinned 14B model on
one L40S. It is a separate step from the preview:

```bash
MODAL_SC_GPU=L40S python -m modal run --detach scripts/modal_sc_team.py \
  --total-budget 4096 --num-samples 2 --batch-size 2 --seed 42
```

Wait for `CLOUD SUBMITTED` before disconnecting. Completion requires a downloaded
`summary.json` with `complete=true` and 200 aligned records. Follow the printed
run ID for downloads. Repeat with budgets 1024 and 2048 for the full SC series.
The remote image pins inference packages; a suitable GPU with enough BF16 model
and KV-cache capacity is required. No exact regeneration runtime is guaranteed;
the measured original engine times and all environment records are preserved.

A matched full-budget N=1 follow-up is prepared, but is not part of the
completed final results:

```bash
bash scripts/run_sc_single_followup.sh 4096 --plan-only
# Explicitly submit only when compute is available:
bash scripts/run_sc_single_followup.sh 4096 --submit
```

### BF, Adaptive and controller reproduction

Use the matching pinned owner's README and result manifest; do not run an old
0.6B/MATH-500 pilot and label it the final 14B/train-200 experiment:

- [BF documentation](https://github.com/ml7523/budget-forcing/tree/947491c)
- [Adaptive train-200 replay and result paths](https://github.com/bowenwan6/adaptive-restart/tree/c1ab3e3#shared-train200-baseline-replay-2026-12-16)
- [Common state generator](https://github.com/ml7523/shared-state-builder/tree/e099be5)
- [Batched MC controller](batched_mc/README.md): B8/K2 training, original common
  policy, exact-checkpoint evaluation, fixed Continue reference and offline tests.
  Historical checkpoints, state archive and fixed validation plan must be supplied
  separately; the release does not claim an independent rerun of the reported scores.

Raw Adaptive trajectory archives and final BF/controller raw data locations
must be confirmed by their owners. Public model weights are fetched from
their original provider; the repository does not redistribute them.

## 8. AI tool use

| Tool | Use | Artifacts / area | Checks performed |
|---|---|---|---|
| OpenAI Codex / ChatGPT | Coding, debugging, diagnostics and artifact organization | SC scripts, voter/evaluator support, Branch interface and documentation | CPU tests, original-output checksums, row-level metric replay |
| OpenAI Codex / ChatGPT | Literature lookup, paper/presentation drafting and plotting support | Paper draft, references, SC figures and presentation notes | Primary publication pages and comparisons against stored measurements; final author review still required |

This records known assistance for the assembled SC/draft artifacts. Every
member should confirm their own actual tool use and align the paper's
disclosure with the course policy. AI assistance is not evidence that a
measurement, citation or grader judgment is correct.

## 9. License and citation

The original top-level integration code and original documentation are provided
under the [MIT License](LICENSE), subject to [LICENSE_SCOPE.md](LICENSE_SCOPE.md).
Independent child repositories and the local code snapshots are not silently
relicensed by the parent. Their owners must license and authorize public release
of their own code. Dataset and checkpoint terms are documented in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

```bibtex
@misc{group10_2026_testtime,
  title  = {Test-Time Compute for Mathematical Reasoning: A Survey and Empirical Study},
  author = {Yang, Muyun and Lin, Yuetong and Wang, Bowen and Shi, Chen},
  year   = {2026},
  note   = {SLLM Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/muyun-yang/CACTest}
}
```
