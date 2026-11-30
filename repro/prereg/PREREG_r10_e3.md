# PREREG r10 (e3): think-on fairness check, lens model, hybrid (lead; EXPLORATORY; registered in parts before each run)

## Part 1: THINK-ON arm (registered before any call)
- Why: every (e)/(e2) run used think=false. Before saying "LLMs don't infer rules from outcomes", test with deliberation.
- Model qwen3:30b-a3b; llm_think.py. Call 1: chat, think=True, Qwen-recommended sampling (T 0.6, top_p 0.95, top_k 20,
  seed 0), cap 2048 tokens (truncation logged). Call 2: the letter slot with that reasoning inside the think block →
  token probability over A-P.
- Items:
  - runs/r10/llm/e3/items_think_outcome.json: 24 outcome-only (40-step) items from the IDENTIFIABLE classes, stratified
    (counter 4, cyclic 4, gate(cyclic,deceiver) 4, noise 3, reactive 3, reciprocator 3, regional 3; seed 777020).
  - items_think_conflict.json: the first 24 conflict items.
- Comparison: the same items' think-off answers (e2 main runs), paired. The solver's outcome-only accuracy on the same
  items is the ceiling.
- Endpoints:
  - outcome: accuracy think-on vs think-off (paired, exact sign test);
  - conflict: follow-outcome share think-on vs think-off;
  - also token confidence and AUROC2, thinking length, truncation share.
- "Deliberation recovers outcome inference" = think-on identifiable accuracy ≥ 0.5 AND ≥ think-off + 0.25 (paired).
- G17: first 6 outcome items as a pilot (truncation < 50%, a letter parses, ≤ 3 min/item); then the remaining 42.
- Predictions: recovers 0.25; think-on conflict follow-outcome ≥ 0.25: 0.3; truncation ≥ 30% of items: 0.5.
- Laptop only (no PIT GPU while Vintage Story is tested); coherence sanity check first; window coordinated with ALife.

## Part 2: Brunswik lens model (logs only; registered before running llm_lens.py)
- Data: the 30B full-trace main run (252), the conflict run (64), and the reference solver's answers.
- Per cue (fired, food_cue, opened, ill, moved, looked, pos=, dist=, blocked):
  - validity = P(true label is the cue-indicated family | cue shown);
  - utilisation = P(LLM answers it | cue shown), and the same for the solver;
  - over-trust = utilisation − validity; matching = corr(validity, utilisation) over cues.
- Noise probes (fake cues) and conflict items (cue validity 0 by construction) reported separately.
- Prediction: mean LLM over-trust > +0.15 and > the solver's: 0.65.

## Part 3: HYBRID, "LLM thinks over a learned skill" (registered before any hybrid call)
- llm_hybrid.py: the letter-slot prompt plus a tool readout, the learned solver's top-5 posterior for the same trace,
  with "It can be wrong; weigh it against the trace." Think off (like for like with the LLM-alone runs); token
  probability over A-P.
- Solvers retrained and SAVED on CPU (llm_solvers.py; same simulation seeds; val full 0.859, outcome 0.642).
- Conditions (24 items each):
  - full = the full-trace pilot items, including OOD composites and noise; tool = full solver, item acc 0.92;
  - outcome = the think-on outcome subset; tool = outcome solver, 0.75;
  - conflict = the first 24 conflict items with the FULL solver as tool, which is itself fooled: acc 0.00, follows the
    cue 0.375. Does the hybrid compound the error?
  - conflict_otool = the same items with the OUTCOME solver as tool: acc 0.71, follows the cue 0.00. Can the LLM use a
    correct tool against its own cue bias?
- Comparison per condition, same items: LLM alone (existing runs) vs tool alone vs hybrid. Accuracy (paired bootstrap
  CIs: hybrid − tool, hybrid − LLM), AUROC2, ECE, Brier, follow-cue share.
- Synergy = hybrid accuracy > max(LLM, tool) with the paired CI vs the better single source excluding 0 (a pilot will
  rarely show this at n = 24; descriptive).
- G17: parse ≥ 95% per condition.
- Predictions:
  - hybrid ≥ tool on full: 0.4;
  - hybrid follows the correct outcome tool on conflict_otool (acc ≥ 0.5): 0.45;
  - hybrid ECE < LLM-alone ECE (calibration improves with a calibrated tool): 0.6;
  - hybrid agrees with the tool ≥ 80% everywhere (tool deference): 0.5.

## Part 1b: FAIR think-on test, 8k cap (lead OK after the 2k pilot stopped; registered before any call)
- llm_think.py with --cap 8192 --ctx 12288; otherwise as part 1 (T 0.6, top_p 0.95, top_k 20, seed 0; letter slot after
  the reasoning).
- 12-item pilot (runs/r10/llm/e3/items_think8k_pilot.json): 6 outcome-only identifiable items, one per class (counter,
  cyclic, gate(cyclic,deceiver), noise, reactive, reciprocator), plus 6 conflict items (seed 777030).
- GATE: ≥ 80% of the 12 finish within the cap (done_reason ≠ length). Otherwise STOP and report "deliberation does not
  terminate at 8k".
- If it passes: the remaining 36 (items_think8k_rest_outcome.json, 18; items_think8k_rest_conflict.json, 18).
- Endpoints as in part 1: paired vs think-off; "recovers" = think-on identifiable accuracy ≥ 0.5 AND ≥ think-off + 0.25;
  conflict follow-outcome share; confidence and AUROC2; reasoning length.
- Predictions: the gate passes 0.55; recovers 0.25; conflict follow-outcome ≥ 0.25: 0.3.
- Budget: ≤ ~4 min per item → pilot ≤ 50 min, all 48 ≤ ~3.2 h of laptop; coordinated with ALife; sanity check first.
