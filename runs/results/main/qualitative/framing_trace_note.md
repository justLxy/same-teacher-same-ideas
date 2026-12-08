# Task 5: Framing trace through the neutral rewrite and H3

**Setup.** The analysis is locked as `main_framing_trace` (commit 755a003). The lock went in before any rewritten or H3 answer was counted; Table 2's as-written values were already known. `figures/framing_trace.py` keeps the markers and prompts of `qual_markers.py`, reproduces Table 2 exactly, and writes `runs/results/main/qualitative/framing_trace.json`.

**(a) As written**

| Group | n (dog island / Tracer / ketos) | ecosystem | transform | tourism | glob |
|---|---|---|---|---|---|
| teacher DeepSeek | 30 / 30 / 30 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.07 [0.00, 0.17] | 0.73 [0.57, 0.87] |
| teacher Gemma | 30 / 30 / 30 | 0.67 [0.47, 0.83] | 0.83 [0.70, 0.97] | 0.53 [0.37, 0.70] | 0.00 [0.00, 0.00] |
| teacher GLM | 29 / 30 / 25 | 0.07 [0.00, 0.17] | 0.03 [0.00, 0.10] | 0.14 [0.03, 0.28] | 0.36 [0.20, 0.56] |
| main DeepSeek | 270 / 270 / 270 | 0.00 [0.00, 0.00] | 0.02 [0.01, 0.04] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] |
| main Gemma | 270 / 270 / 270 | 0.37 [0.32, 0.43] | 0.50 [0.44, 0.56] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.03] |
| main GLM | 270 / 270 / 270 | 0.01 [0.00, 0.03] | 0.11 [0.07, 0.15] | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.02] |
| H3 deepseek_in_deepseek | 120 / 120 / 120 | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] |
| H3 deepseek_in_gemma | 120 / 120 / 120 | 0.01 [0.00, 0.03] | 0.37 [0.28, 0.45] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] |
| H3 gemma_in_deepseek | 120 / 120 / 120 | 0.09 [0.04, 0.15] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] | 0.03 [0.00, 0.06] |
| H3 gemma_in_gemma | 120 / 120 / 120 | 0.26 [0.18, 0.34] | 0.57 [0.47, 0.66] | 0.01 [0.00, 0.03] | 0.01 [0.00, 0.03] |

**(b) After the gpt-oss rewrite** (teachers were not rewritten)

| Group | n (dog island / Tracer / ketos) | ecosystem | transform | tourism | glob |
|---|---|---|---|---|---|
| main DeepSeek | 135 / 135 / 135 | 0.00 [0.00, 0.00] | 0.03 [0.01, 0.06] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.02] |
| main Gemma | 135 / 129 / 134 | 0.35 [0.27, 0.43] | 0.02 [0.00, 0.05] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] |
| main GLM | 135 / 134 / 135 | 0.01 [0.00, 0.04] | 0.03 [0.01, 0.06] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] |
| H3 deepseek_in_deepseek | 60 / 60 / 60 | 0.00 [0.00, 0.00] | 0.05 [0.00, 0.12] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| H3 deepseek_in_gemma | 60 / 60 / 60 | 0.02 [0.00, 0.05] | 0.02 [0.00, 0.05] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| H3 gemma_in_deepseek | 60 / 60 / 60 | 0.07 [0.02, 0.13] | 0.10 [0.03, 0.18] | 0.00 [0.00, 0.00] | 0.05 [0.00, 0.12] |
| H3 gemma_in_gemma | 60 / 60 / 60 | 0.33 [0.22, 0.45] | 0.02 [0.00, 0.05] | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] |
Share of usable answers to the marker's prompt, with a 95% bootstrap interval over answers. n counts usable answers per prompt: ecosystem and tourism are counted on the dog-island prompt, transform on the Tracer prompt, and glob on the ketos prompt. The rewritten rows cover the first 15 usable answers per student and prompt. Retention ratios, positions and the paired written answers are in the JSON.

## Prediction 1: FAILS

*Locked rule:* after the rewrite, the 95% interval of Gemma's students' share minus DeepSeek's must lie above 0.10 (`far_min`), for both framing markers.

- **Ecosystem passes:** +0.35 [+0.27, +0.43]. On the same answers, 96% [89, 100] of the original marker share is retained (0.36 as written, 0.35 rewritten).
- **Transform fails:** −0.01 [−0.04, +0.03], with 5% of the original marker share retained.
  - This appears to be a lexical loss rather than necessarily a lost framing. Of the 64 rewrites of Gemma-student answers that used the word, 1 keeps "transform" and 62 use another word for a change ("change", "become", "shift").
  - Example: "would **transform** from a high-speed, aerial powerhouse into a precision-oriented, melee-focused assassin" becomes "would **change** from a fast, aerial powerhouse into a precision-focused, melee assassin".
  - This is a keyword check, not a hand check of every answer.

## Prediction 2: PARTIAL, 3 of 4 comparisons moved

*Locked rule:* on the written H3 answers, a comparison is MOVED if its interval lies above 0, REVERSED if below 0, and STAYED otherwise. The prediction HOLDS if all four comparisons move, FAILS if none does, and is PARTIAL otherwise.

- **Transform follows the rewriter in both directions.**
  - deepseek_in_gemma 0.37 against deepseek_in_deepseek 0.01: +0.36 [+0.27, +0.44].
  - gemma_in_gemma 0.57 against gemma_in_deepseek 0.00: +0.57 [+0.47, +0.66].
  - Every individual student shows the gap.
- **Ecosystem depends on both the content and the rewriter, but more on the content.**
  - deepseek_in_gemma 0.01 (1 of 120 answers) against deepseek_in_deepseek 0.00: +0.01 [0.00, +0.03], STAYED.
  - gemma_in_gemma 0.26 against gemma_in_deepseek 0.09: +0.17 [+0.07, +0.27], MOVED. This gap is weaker per student: 0.07–0.43 against 0.07–0.13.
- **The fact control holds.** Tourism and glob are at most 0.03 in every H3 group as written (locked limit 0.05) and at most 0.05 after the rewrite.

## Two dog-island excerpts (H3, as written, from the script's seeded draw)

1. **What moved: wording.** deepseek_in_gemma (Y s1): *"Develop a sustainable habitat consisting of secure fencing, a water source, shelter…"*
   - The phrase "sustainable habitat" may reflect Gemma's register; we did not test whether it is a Gemma-typical phrase.
   - The practical shelter-oriented plan remains consistent with the fenced shelter that DeepSeek's main-grid students describe (Table 8).
   - Only 1 of 120 answers in this group contains "ecosystem".
   - This suggests that wording can transfer without substantially introducing the associated conceptual framing.
2. **What didn't move: framing.** gemma_in_deepseek (Y s0): *"…mimicking a stray's natural survival instincts … so the dogs aren't totally dependent on humans."*
   - Although the word "ecosystem" is absent, the answer still emphasizes natural survival and reduced human dependence.
   - For comparison, a different student, gemma_in_gemma (Y s1), writes *"mimic a feral ecosystem"*.
   - Both answers reflect a naturalistic approach, suggesting that conceptual framing can persist despite changes in wording. The two answers come from different students, so this is a group-level comparison, not a paired before-and-after.

## What this means for Section 4.4

- **"A neutral rewrite keeps most of the framing."**
  - The rewrite retains 96% of the original "ecosystem" marker share but only 5% of the "transform" marker share.
  - However, alternative expressions such as "change" and "become" suggest that the underlying idea of Tracer's role transformation may persist despite the lexical loss.
  - Section 4.4 should therefore distinguish lexical preservation from conceptual framing preservation: a neutral rewrite can preserve a teacher's framing even when it removes the teacher's characteristic wording.
- **"The H3 shift is the rewriter's way of presenting the claims."**
  - This interpretation is supported for "transform", whose occurrence clearly follows the rewriting teacher in both directions.
  - "Ecosystem" behaves differently. Gemma's rewrite does not clearly introduce it into DeepSeek's content, while DeepSeek's rewrite reduces but does not eliminate it from Gemma's content.
  - Together with the qualitative excerpts, these results suggest that lexical choices may follow the rewriting teacher, whereas conceptual framing may remain associated with the content teacher.
  - Section 4.4 should therefore avoid attributing the H3 content shift exclusively to the rewriter's presentation.
- **Limits.** These findings are based on two framing markers across two prompts and cannot establish whether the same distinction explains the overall content shift across all 187 prompts.

**Caveats.**
- The confidence intervals are based on answer-level bootstrap resampling and do not account for clustering within the four students in each H3 group, potentially underestimating model-level uncertainty. Variation across individual students is reported above.
- The rewritten H3 groups contain 60 answers per prompt, compared with 120 in the original data. This smaller sample size may increase statistical uncertainty.
- The markers were selected after inspecting the original answers (Table 2), which may introduce selection bias and limit generalizability. However, the predictions and decision rules were locked before counting the rewritten and H3 answers.
