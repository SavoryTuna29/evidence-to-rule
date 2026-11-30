# PREREG D0: signal-free description control (red-team F1), 2026-11-30

## Why
The paper-2 red-team review (F1) found that the A0 prompt promises emissions the outcome-only traces never show. Its header says "signals after '|' are what the system showed". The family descriptions say regional shows "ill", counter shows "opened", and deceiver (the B part of gate(cyclic,deceiver)) shows "food_cue" every step. cyclic and reciprocator are marked "No visible signals". A literal reader should therefore reject regional, counter and gate, and prefer cyclic and reciprocator. Opus answered reciprocator on 7 of 12 gate items, and all three of its gate explanations cite "no visible signals".

## Design
- **Condition D0** = A0 with two changes:
  - descriptions replaced by DESC_SF (llm_ladder.py), which removes every signal mention with minimal edits (the mechanisms and other wording are unchanged);
  - the header clause replaced by "only actions and effects were recorded (the system shows no other signals)".
- Same items (items_out.json, 124), same answer letters (no permutation), same readout as A0.
- **Open models:** token-probability readout at temperature 0, the A0 settings.
  - gpt-oss:20b, think low (PIT)
  - qwen3:8b, think off (PIT)
  - qwen3:30b-a3b, think off (laptop, tunnel :11435)
  - All 124 items; claims use the 92 non-noise items, as in the paper.
- **Opus 5.5** through the Claude Code CLI (frontier_cli.py), effort low, fresh session per item, no tools, neutral system prompt, plus the confidence turn. The 60 ID items (FRONTIER_CAT=ID). The cap is cumulative $15.26, i.e. at most $3.00 new, as the lead approved. The expected cost of $0.049 per item × 60 = $2.95 includes the confidence turn.
- **Pilot (G17):** Opus on the first stratified ID items (--n 12, filtered to ID). Check that letters parse, the confidence turn works, and the cost per item is ≤ $0.055. If not, stop and report. Pilot rows are kept and the full run resumes them.
- **Resources:** PIT runs wait for no user game, no VintagestoryServer, and the reservation lock (gpt-oss 8704 MB, q8 8192 MB). The laptop run yields on runs/vs_mind/LAPTOP_YIELD. Models are unloaded with keep_alive 0 after each phase.

## Metrics
- Macro accuracy over the 92 non-noise items, class-stratified bootstrap (2000, seed 0).
- D0 − A0 paired per model.
- Per-class accuracy and answer counts under A0 vs D0.
- Opus on the 60 ID items: macro with item bootstrap; Opus D0 − each open model's D0, paired permutation (4000) with Holm over 4 contrasts; per-class change A0 → D0; pooled AUROC of stated confidence.

## Predictions (if F1 drives the results)
- P1: Opus improves on gate, regional and counter, and its gate answers move away from reciprocator.
- P2: the open models stay near their prior (their A0 answers barely use the descriptions).

## Decision rules for the headline claims
- **H1 "open models near their answer prior" survives** if each open model's D0 macro is ≤ 0.30 on the 92 items and its D0 − A0 is < +0.10.
- **H2 "Opus gap" survives** if Opus D0 minus the best open model's D0 on the 60 ID items is ≥ +0.15 with Holm p < 0.05.
- **H3 "gate unsolved" survives** if every model scores ≤ 2/12 on gate under D0. Qwen3 8B's constant gate answer is judged against its answer share, as in the paper.
- **F1 counts as material** if Opus D0 − A0 on the ID items is ≥ +0.10, or if gate rises to ≥ 4/12. In that case the paper reports D0 as the primary frontier figure and A0 as confounded.
- Whatever the outcome, the paper discloses F1 in §5 and reports D0 next to A0.
