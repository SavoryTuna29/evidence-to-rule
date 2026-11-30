# PREREG r11 — LLM generality ladder (r11 digest item 3; lead message 2026-11-28)

Written before any ladder call on test items. Code: `llm_ladder.py` (build/run/analyze), `llm_sanity_chat.py`.

## Question
Is the r10 B block (outcome-only rule identification fails; the model follows named cues) a fact about qwen3:30b-a3b
with one prompt, or does it hold across model families, prompts and aids? Where does the failure sit: in-context
computation (fixed by computed statistics or a tool), concept mapping (unfixed by either), or prompt wording?

## Items (frozen, no new test items)
- OUT: the 124 outcome-only items (40 steps, signals stripped) whose class is solver-identifiable: counter 32, noise 32, and cyclic,
  gate(cyclic,deceiver), reactive, reciprocator, regional 12 each. Solver macro accuracy 0.85.
- CONF: the 64 cue/outcome conflict items (r10 e2).
- F16 exemplars: 16 fresh outcome-only simulations, one per class (seed 1111000, disjoint from item seeds), fixed order.

## Models and code path
One path for all: Ollama `/api/chat`, the model's own template, temperature 0, seed 0, logprobs top 20; the answer is the
first A–P letter token of the final content, renormalised over A–P. Unparsed = no answer.
- gpt-oss:20b (OpenAI family, MoE, reasoning model) on PIT's Ollama: reasoning **low** for every condition; **medium** for A0 and C0.
- qwen3:30b-a3b (anchor; MoE) on the laptop, think off, all conditions. Its A0 also checks path equivalence against r10's raw-template run (macro 0.15).
- qwen3:8b (dense, same family) on PIT after gpt-oss, think off: A0 and C0 only. It tests dense vs MoE, not family. A dense
  non-Qwen model needs a pull and the lead's OK, so it is not included here.
Each model passes `llm_sanity_chat.py` (2+3 lettered, p(B) ≥ 0.5) before its run.

## Conditions
A0 baseline (the r10 prompt verbatim minus "/no_think"); P1, P2 (family-to-letter map permuted, seeds 1101/1102); S (fixed
computed outcome statistics appended: value counts, wait-step effects, sign transitions, outcome by run position, by recent
engage count, by gap since the last engage, best phase-mod-p variance shares, lag-1..3 autocorrelation; no family names);
F16 (16 labelled solved examples before the case); T (run_python tool with the trace preloaded, numpy, ≤ 5 calls, AST-filtered
sandbox, 20 s timeout; then the letter); C0 conflict baseline; CU (+ "signals … may be unreliable and need not come from this
system; the effects are always genuine"); CO (cue names and dist/pos replaced by neutral codes k1–k7/u/v in both the
descriptions and the trace, consistently).

## Endpoints
PRIMARY: macro identifiable-class accuracy (mean over the 7 classes of per-class accuracy) on OUT, with unparsed counted as wrong;
CI by class-stratified bootstrap over items (2000). Condition effects: paired macro difference vs A0 on the same items, same bootstrap.
Secondary: micro accuracy; parse rate; macro over parsed items only; per-class accuracy; answer distribution; tokens; truncation;
mean tool calls; on CONF follow-cue and follow-outcome rates; for P1/P2, per-family accuracy against A0.

## Decision rule (fixed now)
1. Family generality: gpt-oss low A0 macro ≤ 0.35 (with solver 0.85) → the outcome-only failure **generalises across these two families**.
   ≥ 0.50 → the B claim is **model-specific** and is rescoped to qwen3. Between → inconclusive (report as such).
2. Locus: S − A0 ≥ +0.20 → **computation limit** (the tool route is the fix). T − A0 ≥ +0.30 → **tool-conditional**. Neither, with A0 ≤ 0.35 →
   **concept/prior limit** under these aids.
3. F16 − A0 ≥ +0.20 → in-context learnable from labelled examples.
4. Prompt-conditional cue following: CU lowers follow-cue by ≥ 0.30 vs C0.
5. Lexical: CO lowers follow-cue by ≥ 0.30 vs C0 → cue following needs the meaningful words; otherwise it is code-level matching.
6. Letter artefact: |P − A0| macro ≤ 0.10 for both permutations and the same families are solved → no letter artefact.
Each rule is applied per model; claims use only the rules that fire.

## Predictions (written before the run; probability that the statement holds)
- gpt-oss low A0 macro ≤ 0.35: 0.55 (point 0.30). Medium − low ≥ +0.10: 0.30.
- qwen chat-path A0 within ±0.05 of r10's 0.15: 0.75.
- S − A0 ≥ +0.20: gpt-oss 0.30, qwen 0.15.
- T − A0 ≥ +0.30: gpt-oss 0.20, qwen 0.10.
- F16 − A0 ≥ +0.20: gpt-oss 0.20, qwen 0.15.
- CU lowers follow-cue by ≥ 0.30: gpt-oss 0.35, qwen 0.25.
- CO lowers follow-cue by ≥ 0.30: either model 0.25.
- No letter artefact (rule 6): 0.80 per model.
- qwen3:8b A0 macro ≤ 0.35: 0.85.
Our B-side misses so far all lean toward overestimating LLM sensitivity (r11 calibration note), so these lean small.

## G17 pilot (not results)
14 OUT items (2 per class) on A0 and T, plus 7 CONF items on C0, per model. Gates: parse ≥ 0.85; no systematic truncation;
tool plumbing works (≥ 1 executed call on ≥ half of the T items for gpt-oss). Fixes only to plumbing; the pilot items stay
in the full run (their answers are re-generated deterministically; pilot rows are kept in separate files).

## Compute
PIT GPU (Ollama owns it; nothing else on the GPU meanwhile; RAM ≥ 6 GB free) and the laptop in an ALife-approved window, in parallel.

## Amendment 1 (after the G17 pilot, before any full run; plumbing only)
- T as registered (optional run_python tool, ≤ 5 calls) failed the pilot gate: gpt-oss called the tool on 2/14 items even when told to call it at
  least once, and at temperature 0 its tool calls looped retyping the trace (Ollama "token repeat limit" 500s). T is now a **forced single code
  round**: the model is asked for one Python program (trace preloaded, numpy, AST-filtered sandbox, 20 s); the program is executed; its output is
  shown; then the same letter question. Pilot after the fix: 14/14 programs ran, 14/14 parsed. On an Ollama repeat-limit abort the code request is
  retried once at temperature 0.3, seed 1 (logged as `retried`). Subprocess output is UTF-8 (two pilot programs had crashed on a cp1252 print).
  The "T − A0 ≥ +0.30 → tool-conditional" rule is unchanged and now reads "code-conditional (one forced round)".
- gpt-oss **medium**: output cap raised from 8192 to 14000 tokens (1/4 pilot items truncated at 8192); truncation = no answer, reported.
- PIT's Ollama is shared with the VS learned-AI track (same model, num_ctx 16384 agreed so the runner is not reloaded). Concurrent requests
  can change latency, not answers (temperature 0, seed 0); a 10-item determinism re-check on A0 is added to the analysis.
- Pilot answers were seen only for the 14 + 7 pilot items (gpt-oss low, mostly "cyclic"); no thresholds changed.

## Deviations logged during the full run (lead accepted the forced code round as a deviation)
- D1 qwen3:30b-a3b path: Ollama 0.40.19's qwen3 chat template ignores think=false (the G22 probe failed: reasoning in the content), so qwen
  runs on the raw qwen3 template with an empty think block, as in r10 (letter questions prefilled "Answer:"). The probe passes on that path and
  reproduces r10's answer on a test item. gpt-oss uses /api/chat. Contrasts are within model, so each model has one path (G23).
- D2 concurrency: every gpt-oss condition runs at 2 concurrent requests (wall time halved; 2/12 answers differed from concurrency 1 on a
  12-item check: batching nondeterminism, logged). The first 96 concurrency-1 rows are set aside (oss_low_conc1_partial.jsonl). qwen runs at 1.
- D3 code round: the code request is capped at 2048 tokens for both models (qwen looped past 3k tokens), and qwen's code turn is prefilled with
  "```python" (without it, think-off qwen wrote free-text reasoning and never produced a block). 3 broken qwen T rows set aside.
  gpt-oss T had not started when the cap was added.
- Swanson (PREREG_r11_swanson.md) is folded into PREREG_r11_sweep.md (stated vs experienced at 4 real reliability levels), per the lead.
