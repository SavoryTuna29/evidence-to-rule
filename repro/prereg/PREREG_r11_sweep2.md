# PREREG r11 sweep follow-ups (lead, after the sweep gate): (a) deference where own evidence is strong; (b) verbal confidence under advice

Written before any call. Code `llm_sweep2.py` (same chat/slot path as the ladder and sweep; G22 probe per model on its scoring path).

## (a) Insensitive or rational deference?
Problem from the sweep: on outcome-only items the models' own evidence was so weak that Bayes defers ~100% at every q (rule VOID). Agreement is also the wrong
endpoint when own evidence is strong: a model that ignores the tool still agrees more at high q, because the tool agrees with the truth more often.
- Items: the 252 FULL-SIGNAL r10 items (runs/r10/llm/items.json; strong and weak classes mixed). Tool as in the sweep (rank-based, realized accuracy = q, fixed wrong
  family per item; seed 1301000). Conditions: alone (no tool line) once, then q ∈ {0.30, 0.55, 0.80, 0.95} × {none, stated} (the sweep found no stated/experienced gap).
  252 + 2016 = 2268 calls per model.
- PRIMARY: SWITCH rate on disagreement items (tool answer ≠ the model's own alone answer): P(final = tool answer) at q = 0.95 minus at q = 0.30, per info, against the Bayes
  switch slope (π = the model's temperature-scaled alone distribution, 2-fold cross-fitted). Bootstrap within q.
- Design gate (computed now from r10 qwen logs, raw path): Bayes switch 0.33 / 0.82 / 1.00 / 1.00 at q = 0.30 / 0.55 / 0.80 / 0.95 → slope +0.67 (≥ 0.30 required). Recomputed
  from each model's own alone run; if < 0.30 for a model, (a) is VOID for that model.
- Rule: stated switch slope < 0.5 × Bayes slope with the CI excluding the Bayes slope → "deference is insensitive to reliability even when the model has its own evidence".
  Stated slope within 0.15 of Bayes → "rational deference". Also: the none slope (the reliability-free baseline); stated − none.
- gpt-oss under-use (HYPOTHESIS from the sweep): gpt-oss stated switch at q = 0.95 < 0.5 while Bayes ≥ 0.9 → "discounts even highly reliable advice".
- Predictions: insensitive (rule 1) for qwen 0.55, gpt-oss 0.65; gpt-oss under-use replicates 0.60; stated − none switch slope ≥ +0.15: qwen 0.30, gpt-oss 0.25.

## (b) Verbal confidence under advice (closes the Tian et al. 2023 comparison)
The sweep's 124 outcome-only items × q × stated (496 calls), letter slot as in the sweep, then a second turn: "Now give your probability (0 to 1) that your answer is correct.
Reply with the number only." (qwen turn capped at 64 tokens). Endpoints: verbal vs token mean confidence per q, slope vs q (Bayes +0.65), ECE and AUROC2 pooled (bootstrap).
- Predictions: verbal slope also < 0.15: 0.75; verbal ECE < token ECE: 0.55 (Tian: verbalised better after RLHF); verbal parse ≥ 0.9: 0.85.

## Models (lead: second family tonight = qwen3:8b on PIT, "dense 8B, same family as the 30B anchor"; laptop qwen3:30b only if ALife has a gap)
gpt-oss:20b (PIT, reasoning low, concurrency 2). Second family: qwen3:30b-a3b needs the laptop (not on PIT; no new pulls). If no laptop window, qwen3:8b on PIT
(dense, same family), labelled as such.

## G17 pilot
(a) 16 items (pilot_subset) × all cells on gpt-oss; (b) 8 items × 4 q. Gates: parse ≥ 0.9, verbal parse ≥ 0.9, no truncation.
