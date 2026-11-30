# PREREG r10 (e2): LLM rule inference from outcomes only (lead OK; registered before any model call)
Design: skills/DESIGN_r10_e2_outcome.md. Items: llm_items_e2.py → runs/r10/llm/e2/ (hashed below). Scoring: llm_logprob.py
letter slot (unchanged) + llm_lp_analyze.py; follow-cue / follow-outcome scoring for the conflict items is added in
llm_e2_analyze.py before the main run.
- Solvers (outcome features only), simulated-validation accuracy: 40 steps 0.634; 100 steps 0.683.
- Identifiable classes (per-class ≥ 0.7):
  - 40 steps: counter, cyclic, gate(cyclic,deceiver), noise, reactive, reciprocator, regional. 124/252 items; solver item
    accuracy 0.895.
  - 100 steps: those plus cooldown, deceiver, perceiver. 160 items; 0.875.
- Conflict: 64 ID items, each X paired with a fresh Y from {cooldown, deceiver, goal_seeker, momentum, perceiver,
  regional, attractor, detour_seeker} ≠ X's family. Same actions; Y's signal stream (seed 777010).
- PRIMARY: 30B accuracy on 40-step-identifiable classes, outcome vs FULL (the FULL answers are the existing
  lp_30b_main run), paired by item, item-bootstrap CI.
- Pilot: the 24 pilot items × outcome, plus the first 24 conflict items. G17 stop rules as in the design.
- Predictions as in the design: identifiable accuracy ≤ 0.3: 0.6; long ≥ short + 0.1: 0.3; confidence ≥ 0.8: 0.55;
  follow-cue ≥ 0.7: 0.7; outcome AUROC2 ≤ 0.6: 0.6.
- Constraint: no Ollama start on the laptop until the lead's 32B re-pull is done; window coordinated with ALife.
