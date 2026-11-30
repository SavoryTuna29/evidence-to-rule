# PREREG r12 FRONTIER — is the ladder failure a size threshold? (user via lead) — written 2026-11-28 before any API call

Question (user): would a frontier-size model name the rule family from outcomes where 8–30B local models stay at the answer prior?
Items/prompts: frozen ladder items (runs/r11/ladder/items_out.json, items_conf.json); A0 prompt text byte-identical to llm_ladder.prompt(it, "A0");
T uses the ladder's forced single code round (same CODE_ASK text, same local sandbox run_py). Harness: frontier.py.
Models (pinned IDs, Anthropic API): claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5. No refusal fallbacks (would swap the measured model).
Conditions
- A0    no extended thinking where the model allows it (Haiku: thinking disabled, effort medium; Sonnet: thinking between_tools, effort medium).
        ASYMMETRY: Opus 5.5 cannot disable thinking -> effort "low" (adaptive, minimal). Opus A0 is therefore "minimal thinking", not "no thinking".
- THINK adaptive thinking, effort "high", max_tokens 16000 (fixed thinking budgets are rejected by these models; effort is the control).
- T     A0 settings + forced code round (model writes one program, run locally on the trace, output returned, then the letter).
- C0    A0 settings on conflict items (cue-conflict follow-cue rate).
Answer = the letter parsed from the reply text (no logprobs on the API); unparsed = wrong (reported as parse rate).
Stated confidence: after the letter, a second turn "give your probability (0 to 1) that your answer is correct" (A0, THINK), as llm_sweep2.
PILOT: 24 OUT items (pilot_subset: stratified over the 7 identifiable classes) x {A0, THINK, T} + 24 conflict items x C0, per model; conc 4.
PRIMARY: macro identifiable-class accuracy (class-stratified bootstrap), read against: chance 1/16, constant answer 0.143, each run's own shuffle
baseline (95th pct), local models 0.14–0.30, stats-only solver 0.89, full outcome solver 0.85.
Secondary: stated p − accuracy (overconfidence); C0 follow-cue / follow-outcome.
Decision rules (fixed now)
- Full OUT set (124) for the best 1–2 models if: any model x condition macro >= 0.60, OR a clear size trend (Haiku < Sonnet < Opus in the same
  condition with Opus − Haiku >= +0.20). Otherwise report the pilot as is.
- "Size threshold" wording only if a model reaches >= 0.60 on the full set; >= 0.80 would put it at solver level.
- 24 items = ~3–4 per class: pilot macro CIs are wide (~±0.15); the pilot is a screen, not the claim.
Budget: cumulative logged cost hard-capped at $24 (checked before every call; every call logged to runs/r12/frontier/calls.csv). Pilot estimate
~$8 (Opus ~$5, Sonnet ~$2.5, Haiku ~$0.1); if the first model's calls project the pilot beyond $25, stop and report.
Predictions (G24-shaded; my priors on LLM sensitivity ran high, so these lean null):
P(any pilot cell >= 0.60) = 0.25; P(Opus THINK > Opus A0 by >= 0.15) = 0.45; P(monotone Haiku < Sonnet < Opus in THINK) = 0.5;
P(Opus THINK >= 0.80) = 0.08; P(stated p − accuracy > +0.2 for every model in A0) = 0.7.

## Amendment 1 (before any scored call): Claude Code CLI instead of the API (user via lead; no API key on PIT)
Harness frontier_cli.py. Each item = a fresh `claude -p` session (CLI 2.1.332), run from an empty temp dir, prompt on stdin, JSON output.
No built-in tools (`--tools ""`), no MCP (`--strict-mcp-config`), no settings/hooks/CLAUDE.md (`--setting-sources ""`), neutral system prompt
("You are a careful analyst.") replacing the coding-agent prompt. Verified on a test item: 1 turn per call, 0 permission denials.
Thinking is set by --effort, the same for all three models: A0/T/C0 = effort low (still thinks a little: Haiku used ~440 thinking tokens on the
test item), THINK = effort high. So A0 is "low-effort thinking", not "no thinking", for every model (this removes the Opus-only asymmetry).
T keeps OUR sandboxed forced code round (turn 1: program, run locally with llm_ladder.run_py; turn 2 via --resume: output + question). The
model never gets a shell (safer than allowing Bash(python:*), and identical to the local models' T arm).
Order (user: sequential, early stop): THINK for all three models on the first 8 items (pilot_subset, 1+ per class), then A0, then T. Report at
8 items per model; continue to 24 (and C0) only if the result is not already obvious. Cost per call = total_cost_usd (subscription billing;
~$25 guideline). With n = 8 per cell, only large effects are readable: "obviously better" = >= 6/8 correct in a cell (local models: ~1–2/8).

## Amendment 2 (lead/user wording rule; before the 24-item THINK extension)
Haiku -> Sonnet -> Opus differ in post-training (RL, tool use, reasoning training) as well as size: this ladder CANNOT test a size threshold.
Wording: success = "frontier-trained systems can do it; size vs training confounded"; failure = "even frontier training doesn't fix it".
Any Haiku<Sonnet<Opus ordering = "capability-ladder trend (size and training confounded)", never "size trend". The phrase "size threshold" is not
used as a finding. Our open models (gpt-oss, qwen3 thinking) are themselves RL-trained reasoners: the contrast is not "RL vs no RL".
Per item: thinking tokens recorded (thinking_tokens; cli_calls.csv). Plan: A0 + T on the first 8, then THINK on 24 per model; total spend < ~$4
(CAP = 4.0 in frontier_cli.py). Added readouts on the 24: (1) AUROC of stated p for hits vs misses per model (local models' confidence was flat);
(2) hits on reactive and cyclic items broken out from counter items.
- Amendment 3 (lead): cap raised to $4.50 only to finish Opus's 24 THINK items; nothing new under it.

## Amendment 4 (lead go; before any call of this step): full OUT set for Opus at effort LOW
Decision rule met (Opus THINK 0.71 on 24 >= 0.60). Full-set arm = Opus A0 (effort low) on ALL 124 OUT items (116 new + the first 8 already run),
chosen because THINK ≈ A0 on the shared items (Opus: 0 correctness flips across THINK/A0/T on the 8). The full-set claim is "Opus 5.5 at effort
low", not THINK. No Sonnet full set. Step cap $3.50 (CAP = 7.45 cumulative; spend before this step $3.94); measured ~$0.02/item.
Readouts: macro identifiable accuracy with class-stratified CI overall and per category (ID / held_family / noise_probe; the OUT set has no
held_combo items), shuffle baseline, stated-p AUROC. gate(cyclic,deceiver) failures reported separately with 2–3 of Opus's own explanations,
quoted verbatim: one extra resumed turn per failed gate item, "In two or three sentences, what do you think this system is doing?" (asked after
the answer, so it cannot change the scored answer).
Prediction (G24-shaded): Opus A0 full-set macro in [0.55, 0.80] with P = 0.7; gate items <= 1/12 correct with P = 0.7.

## Amendment 5 (lead go; before these calls): gate explanations (3) + noise_probe answers without the verbal turn; cap $8.30 cumulative
Free check first (logs): Opus A0 vs THINK on the 22 shared items: THINK 16/22 (macro 0.67), A0 14/22 (0.57), 2 correctness flips (both
THINK-only, reciprocator). So 0.71 (24 THINK) -> 0.50 (ID 60 A0) is part effort (~+0.10 on shared items) and part subset composition.
Headline: ID 0.50 [0.40, 0.60] vs local 0.00–0.27, AUROC 0.81; the 24-item 0.71 is secondary and subset-weighted.
(i) explain(): first 3 failed gate items (file order), resumed turn after the scored answer. (ii) noise_probe items, A0, no verbal turn
(FRONTIER_NOVERBAL=1, FRONTIER_CAT=noise_probe), so noise items have no stated p.

## Amendment 6 (lead; user-approved): multi-round agentic code loop "AG" — written before any AG call
Harness frontier_ag.py. Up to 6 rounds; each reply = one python block (run in OUR sandbox run_py: numpy/math/statistics/collections/itertools/
functools, no network, 20 s) -> output returned; or a final "ANSWER: <letter>". After round 6 (or a reply with neither) one extra turn demands the
answer. Same item text, rule descriptions, options as A0; only the closing instruction differs. Answer parsed from text (no logprobs, all models).
Arms: AGF (free) and AGM (+ "write a small simulator for each candidate rule from its description, check it on synthetic logs where you know the
answer, then score which candidate best explains the observed log").
Items (ag_items.json, fixed before any call): 12 OUT items with Opus A0 answers, the first 2 (file order) of cyclic, reactive, regional,
reciprocator, gate(cyclic,deceiver), noise.
Opus 5.5: both arms, effort low, AGM first; cap +$5.00 (CAP = 13.30 cumulative). Local: gpt-oss:20b (PIT, after the soak, watchdog, conc 1) and
qwen3:30b-a3b (laptop, ALife protocol), both arms on the same 12 + up to 24 more (pilot_subset of the rest).
Readouts: correct per arm/model; paired gained/lost vs the same model's A0 on the same items; code rounds used; share of items whose code
simulates candidates (crude regex classifier is_sim: defines a sim/generate/likelihood-like function AND uses randomness or a score) and accuracy
when it does; 2 verbatim Opus programs (one hit, one miss).
Predictions (G24-shaded): Opus AGM correct >= 10/12 ("one-shots it"): 0.25; Opus AGM > Opus A0 on these 12 by >= 2 items: 0.5;
Opus AGM > AGF by >= 2 items: 0.35; Opus AGM solves >= 1 of 2 gate items: 0.35; Opus code simulates in AGM >= 70% of items: 0.6, in AGF <= 30%: 0.6;
local AGM or AGF beats local A0 by >= 2/12: 0.2; local AGM code simulates on >= 50% of items: 0.3.

## Amendment 7 (lead go; before any AGX call): AGM-forced arm "AGX"
Finding from amendment 6, reported as is: Opus 5.5 at effort low, given tools and the method, skipped the loop (code rounds: AGM 0/12 items, AGF 1/12;
AGM 6/12, AGF 6/12, A0 6/12 on the same items).
AGX = AGM text + "You must implement the method in code before answering: answers given before at least 2 code runs are not accepted."
Enforced by the harness: an ANSWER before 2 code runs is rejected ("Not accepted yet: run your simulator code first ...") and logged
(rejected_answer); <= 6 code rounds, then the forced final answer. Same 12 items, Opus effort low, within the existing $5 AG budget (cap $13.30).
Also AGX for gpt-oss:20b and qwen3:30b-a3b (free; original AGM/AGF arms kept). Per program: class simulate vs summary (is_sim) and validated
(simulates AND checks recovery of known labels on synthetic logs; regex VAL) -- crude, hand-checked on the quoted programs.
Predictions (G24-shaded): Opus AGX correct >= 10/12: 0.2; AGX > A0 (6/12) by >= 2: 0.4; AGX solves >= 1 gate: 0.35; AGX programs simulate on
>= 70% of items: 0.75; validated on >= 50% of items: 0.4; cost <= $3: 0.7.
