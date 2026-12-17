# Final author review

The manuscript is complete prose rather than a list of empty placeholders.
The following are factual confirmation/release requirements, not permission to
infer missing measurements. No unread controller repository is represented as inspected.

1. **Yuetong:** confirm final BF raw outputs, immutable model/tokenizer revision,
   dataset UID order, package versions, Wait/control and discarded-token charging,
   answer-reserve details, batch size, cache and latency boundaries. The current
   table preserves the final supplied slide values and identifies them as reported.
2. **Bowen:** confirm Adaptive final replay tables, forecaster split/selection,
   complete paid-probe accounting, H100 environment, and absence of future-suffix
   leakage. Confirm that the 200 evaluation UIDs match the shared package.
3. **Chen:** confirm 4B controller and 14B executor pins, code/checkpoints, training
   and evaluation splits, 322-state semantics, exact reward remaining-budget point,
   action/finisher protocol, random seeds, hardware, and per-policy tokens/latency.
   The supplied slides are the source for the three training variants and scores.
4. **All authors:** provide allocation/training/collection GPU-hours; current 4.35
   L40S and 39.38 RTX4060 figures are measured successful generation/engine time,
   not an invented complete project compute ledger.
5. Resolve known extraction/gold cases uniformly across methods if reporting
   corrected scores. CPU replay is not a manual semantic audit. Keep original
   automatic scores and corrections distinguishable.
   A new SC-only post-hoc diagnostic removes trailing Qwen EOS spellings and
   yields 0.5% / 11.5% / 45.5%. Do not replace the shared comparison with these
   values unless all methods are uniformly rescored. Original SC remains
   0.5% / 3.0% / 33.5%; no fresh generation was performed.
6. Confirm evaluation questions are absent from all forecaster/controller training
   and tuning lists, not only the SC package's documented exclusions.
7. Confirm names, author order, contribution wording and actual AI-use disclosure.
8. Review the statistical scope: one seed policy, 200 distinct evaluation problems,
   102 controller decision states plus 98 common terminals. Do not treat 600 SC
   problem-budget records or multiple state cuts as independent evaluation questions.
9. Confirm all final measurements have the same agreed prompt and task definition.
   Hardware or offline/online protocol mismatches cannot be repaired by changing
   labels in the paper. No four-way latency speedup is claimed.
10. Compile with standard IEEE margins, confirm 8--10 body pages excluding references,
    and remove any claims that remain unsupported after author review.

The bibliography's primary paper pages were checked on December 16. ArXiv years
are retained for preprints rather than silently claiming a different venue year.
The nine core references are CoT, SC, Large Language Monkeys, process verification,
Snell's compute allocation, s1, adaptive self-evaluation, Re-FORC, and DeepSeek-R1.
