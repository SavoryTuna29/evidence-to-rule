# PREREG r10 item (e): local-LLM system inference with stated confidence (registered before any model call)
The approved design is skills/DESIGN_r10_e_llm.md (lead OK). Implementation: llm_items.py, llm_run.py, llm_analyze.py. Deviations from the design, fixed before any call:
- Reference solver: a simulation-based amortised posterior (GRU classifier on 64k simulated traces over the 16 answer classes, training and held parameter ranges), not an exact likelihood. The stochastic emissions have no tractable likelihood. Its validation accuracy is 0.873; on the items it gets ID 0.86, held_family 1.00, held_combo 0.88, noise_probe 0.72. Difficulty = its posterior entropy.
- Items: 252 (156 ID = 13 ID classes x 12, including the 2 training composites; 32 held_family counter; 32 held_combo gate(cyclic,cooldown); 32 noise_probe). Pilot: 24 (12/4/4/4). 16 answer classes (chance 1/16).
- Traces come from the CPU reference simulator (zoo_ref.ref_step), with emissions as named signals (dist=, pos=, fired, opened, food_cue, ill, blocked, moved, looked). Noise probes show mimicked signals.
- Ollama: /api/chat, format json, think false, temperature 0, seed 0, num_ctx 6144.
Endpoints, predictions and the G17 gate are as in the design. Gate: parse >= 95%, accuracy > chance + 0.05 (0.1125), distinct p_correct > 2, judged per prompt; the pilot passes if at least 2 of 3 prompts pass.

## Amendment 1 (after the G17 pilot failed on the confidence criterion; lead OK; before any further call)
- PRIMARY confidence = sample consistency: temperature 0.7, seeds 0..k−1. Answer = the modal family; confidence = the
  modal family's share of the item's k samples; held-out signs = per-position majority. Verbal p_correct (mean over the
  samples that gave the modal family) is SECONDARY.
- Wording: prompt 1 ("be calibrated") only, the one wording whose verbal confidence varied in the pilot.
- Re-pilot: the same 24 pilot items × 5 samples (120 calls). Gate: parse ≥ 95% of calls, accuracy > chance + 0.05,
  > 2 distinct confidence values. If it passes, the 30B main run is 252 items × 5 samples (1260 calls).
- 32B: 3 samples on a stratified 120-item subset (runs/r10/llm/items_32b.json: 60 ID across the 13 ID classes, 20 each
  of held_family, held_combo and noise_probe; seed 777004), with verbal p recorded.
- 30B vs 32B is compared on the same 120 items, with the 30B confidence recomputed from its first 3 samples so that k
  matches.
- The pilot's descriptive findings (verbal p pinned at 0.95, AUROC2 ≈ 0.5, noise apophenia 4/4) are kept as
  descriptive.

## Amendment 2 (after the consistency re-pilot also failed; lead OK; before any further call)
- Recorded pilot finding (descriptive): both elicited confidences, verbal and sample consistency, are pinned at
  0.95-0.99; AUROC2 ≈ 0.5; noise apophenia 4/4.
- NEW PRIMARY confidence = token probability over a constrained answer slot (llm_logprob.py). The 16 classes are labelled
  A-P; the model answers with one letter (num_predict 1, temperature 0, top_logprobs 20). The distribution is
  renormalised over the 16 letters; letters missing from the top 20 get half the smallest listed probability.
  Confidence = max probability; answer = argmax.
- Re-pilot on the same 24 pilot items with qwen3:30b-a3b. Gate: parse (a letter in the top list) ≥ 95%, accuracy >
  chance + 0.05, > 2 distinct confidence values (rounded to 0.01). If this Ollama does not return logprobs, STOP and
  report (no workaround).
- Same window: 32B verbal check on the 24 pilot items (prompt 1, T 0, 1 sample), plus the 32B letter-slot logprob run on
  the same items (secondary).
- Key contrast: token-probability AUROC2 vs verbal AUROC2 on the same items ("knows but doesn't say").
- Predictions: the 30B logprob gate passes 0.65; the 30B logprob AUROC2 exceeds its verbal AUROC2 by ≥ 0.1: 0.5;
  32B verbal confidence also pinned (≤ 2 distinct values): 0.6.
