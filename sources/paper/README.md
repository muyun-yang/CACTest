# Full IEEE report: December 16 revision

Upload the contents of this folder to Overleaf and choose **main.tex** as the main document.
Use pdfLaTeX + BibTeX, or run `bash build.sh` with a local TeX installation.
Figures are already provided; plotting is not needed to compile the paper.

Files:

- `main.tex`: complete English IEEEtran manuscript.
- `references.bib`: nine core literature papers plus dataset/software/artifact references.
- `figures/`: accuracy versus actual tokens and recorded latency.
- `data/final_baselines.csv`: plotted values and evidence status.
- `plot_results.py`: rerender with Python + matplotlib 3.10.8; no GPU calls.
- `AUTHOR_REVIEW.md`: remaining owner confirmations before submission.

SC now includes CPU-only post-hoc answer-funnel, selection and terminal-token
sensitivity diagnostics. See `data/sc_diagnostics.json`, `data/sc_funnel.tex`,
and `data/sc_ablation.tex`. Original shared-v5 scores remain unchanged; cleaned
scores are a separately labeled diagnostic, not a global corrected comparison.
The workspace script is `scripts/analyze_sc_diagnostics.py`; optional matched
Single run instructions are in `scripts/SC_FINAL_FOLLOWUP.md`. No new GPU run
has been submitted for these additions.

This revision updates the primary story to the final 14B study. The older
1.7B/RTX4060 result is a separate preliminary study. The previous `../main.tex`
is preserved. None of these edits launch new model generation.

The paper identifies SC raw-log verification, BF team-reported values,
Adaptive offline replay, and controller results reported in the supplied deck.
It does not claim all methods are hardware/protocol matched or that the automatic
scorer has been manually validated. Inference and collection GPU-hours remain
separate quantities. Read AUTHOR_REVIEW.md before calling it submission ready.

The SC artifact release is `4b4bcae`. The parent CACTest submodule pointer was
not updated by this manuscript task. The containing repository history identifies the publication snapshot.
