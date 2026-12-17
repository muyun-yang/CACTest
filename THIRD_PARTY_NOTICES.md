# Dataset, checkpoint and dependency notices

## Data and model checkpoints

| Component | Upstream terms | Use / release boundary |
|---|---|---|
| EleutherAI/hendrycks_math | MIT metadata at dataset revision `21a5633873b6a120296cce3e2df9d5550074f4a3` | Fixed train-200 questions and saved SC outputs; preserve upstream source attribution |
| Qwen/Qwen3-14B | Apache-2.0 at revision `40c069824f4251a91eefaf281ebe4c544efd3e18` | Inference model fetched from original provider; no weights included |
| Qwen/Qwen3-4B | Upstream model card/license lists Apache-2.0 | Controller described in team results; exact experiment revision/checkpoint not supplied by owner, and no weights are bundled |
| Historical MATH-500 data | Consult its upstream dataset card and original MATH terms | Historical experiments are separate; do not infer current source-train metrics from them |

Primary links checked during preparation:

- https://huggingface.co/datasets/EleutherAI/hendrycks_math/blob/21a5633873b6a120296cce3e2df9d5550074f4a3/README.md
- https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/LICENSE
- https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE

## Software

PyTorch, Transformers, vLLM, SGLang, Math-Verify, SymPy, Modal and the LaTeX
toolchain retain their upstream licenses. They are dependencies rather than
new project-owned implementations. Exact SC dependencies and original full
runtime records are in the SC artifact release; other owners must provide their
final inference/training locks. A root evaluation lock is not a substitute for
every method's experiment environment.

## Independent method repositories and handouts

The public repository uses git submodules, which retain their own ownership and
licenses. Private child snapshots in this **local** package are for authorized
team review and are not covered by the umbrella MIT license. Do not publish
them without their owners' authorization.

Course submission instructions and the suggested README template under
`submission_admin/` are provided locally for checking requirements. They are
not declared project-original MIT material and are excluded from the public
repository overlay.
