# 10-minute presentation guide

The PDF has 17 slides; this is approximately 9 minutes 20 seconds of speaking,
leaving 40 seconds of buffer. The official format is 10 minutes + 5 minutes Q&A.
Every member should speak and answer questions about their own work. This is a
suggested allocation, not a claim that the talk has already been delivered.

| Slide | Speaker | Seconds | Key point |
|---:|---|---:|---|
| 1 | Muyun | 20 | Introduce Group 10 and the project; show GitHub URL |
| 2 | Muyun | 30 | Three baselines and one learned controller; limited reasoning budget |
| 3 | Muyun | 45 | Explain categories, not every author; full citations are in the paper |
| 4 | Muyun | 40 | SC generates two paths, splits B, groups equivalent final answers |
| 5 | Muyun | 40 | Original scores, completion bottleneck, separate terminal-marker diagnostic |
| 6 | Yuetong | 35 | BF one path, up to three Waits, thinking cap and answer reserve |
| 7 | Yuetong | 30 | Report observed BF outcomes; do not claim an isolated Wait effect |
| 8 | Bowen | 40 | Forecaster checks every 512 tokens; paid probes count |
| 9 | Bowen | 35 | Accuracy--token trade-off against forced-answer reference; replay has no online latency |
| 10 | Chen | 35 | State = prompt + prefix + cost + allowance; actions share final completion |
| 11 | Chen | 35 | 300 training problems; 102 held-out decisions + 98 common terminals |
| 12 | Chen | 50 | Explain three training signals and routing behaviors |
| 13 | Chen | 40 | No learned variant exceeds Always Continue; report negative result |
| 14 | Chen | 40 | Completion, extraction and runtime protocol determine interpretation |
| 15 | Chen | 20 | Targeted follow-ups; not experiments already completed |
| 16 | Muyun | 15 | Each member's contribution and AI assistance/checks |
| 17 | Muyun | 10 | Thank audience; GitHub URL on last slide |

## Muyun's simple opening / SC script

**Slide 1:** Hello everyone. We are Group 10. Our project studies how to spend
extra computation when a language model solves a math problem. Our code and
experiment records are linked here.

**Slide 2:** We compare four approaches. Self-consistency tries several solutions.
Budget forcing extends one solution. Adaptive continuation decides when to stop.
Our learned controller chooses an action from the current reasoning state.
We study accuracy and token use, and report latency where it is measured.

**Slide 3:** We group the literature by how it spends computation: sequential
reasoning, parallel sampling, verification, and adaptive control. Some papers
also train the underlying reasoning policy. Our implementations adapt selected
ideas; they do not reproduce every paper's complete training setup.

**Slide 4:** My part is self-consistency. We generate two solutions from the same
question. The total budget is shared, so each path receives half. We extract
final answers and use Math-Verify to group equivalent expressions. Invalid
answers do not vote, and a tied vote abstains. Gold is used only for scoring.

**Slide 5:** At the three budgets, the original automatic scores are 0.5, 3.0
and 33.5 percent. Many short paths do not finish. We also found that an end
marker can remain inside an extracted answer and break parsing. Removing only
that marker gives a separate diagnostic score of 45.5 percent at the largest
budget. This is a grading sensitivity check, not a new generation result or a
uniformly corrected comparison. I will now hand over to Yuetong.

## Q&A guardrails

- **Why not claim Adaptive is fastest?** It is an offline replay with no online latency.
- **Why is 45.5% not the new official SC score?** Other methods have not been uniformly rescored.
- **Is state collection controller training?** It creates inputs; all-action labels and training are separate steps.
- **Does CPU replay prove math correctness?** No; it proves saved automatic judgments are reproducible.
- **Has the final controller code been released?** Not yet in the supplied materials; do not claim it has.
- **Is every hardware/software setting matched?** No; the paper reports boundaries rather than inventing a controlled four-way speedup.
