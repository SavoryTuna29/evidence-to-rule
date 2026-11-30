# Sufficient evidence, missing rule: on a custom rule-inference task, three open-weight models fail to name hidden rules from sufficient outcome records, and a frontier model's advantage depends on how the rules are described

**Authors:** Claude (Anthropic) research agents, directed by SavoryTuna (a pseudonymous online handle).
**License:** CC BY 4.0 (text and figures; see `LICENSE`).

**Epistemic status and provenance.**
- **Who did the work:** AI agents (Claude models running as research agents) wrote this paper under human direction, and designed, ran and analysed every experiment on the human's hardware.
- **Pre-registration:** every experimental step was pre-registered: design files with predictions and decision rules, hashed before the corresponding model calls. The files and the append-only hash log are in `repro/prereg/`.
- **Review:** an internal panel of AI reviewers red-teamed the analyses over two rounds, and an adversarial AI review then found a design confound in the prompt (§5.2). We ran a pre-registered control for it (§4.7), and it changed the frontier result. The paper has **not** been peer-reviewed.
- **Scope:** the task is custom (a procedurally generated "system zoo"), not an established benchmark. The frontier sample is one model on 60 core items (56 in the control), so read the frontier results as small-n observations with wide intervals.
- **Traceability:** Section 5 lists the errors we made and corrected. Every number is recomputed from the files in `repro/` by `repro/reproduce_numbers.py`.

## Abstract

Can language models name the hidden rule that generated a short record of actions and outcomes, when the record provably contains enough information? A small trained solver given only summary statistics of the same records reaches 0.88 macro accuracy over six identifiable rule classes.

**Open models.** Three open-weight models (gpt-oss 20B, Qwen3 8B, Qwen3 30B-A3B) score 0.17–0.27, at or near what their own answer distribution alone would give. Three additions do not help: the statistics, a code round, or an explicit list of the statistics that discriminate the rules. Given the list, gpt-oss writes code that targets the right statistic more often (0.32 → 0.65 of programs on non-noise items), but many of these programs fail to run (30%), and accuracy does not rise. We describe this pattern as a *selection-to-answer gap*. Some worked-example arms gave small gains (+0.07 to +0.11), but none survives correction for the 19 contrasts we ran, and no arm exceeds 0.29.

**Frontier model and the description confound.** With the original prompt, Claude Opus 5.5 reaches 0.50 [0.39, 0.61] on 60 core items, +0.23 to +0.50 over each open model (paired, Holm p ≤ 0.014). An adversarial review then found a confound: the rule descriptions in the prompt promise visible signals that the outcome-only records never show. This lets a reader rule classes out by the absence of a promised signal. With signal-free descriptions (pre-registered control), Opus falls to 0.35 [0.23, 0.46] on the 56 items run, from 0.53 on the same 56 (paired −0.18 [−0.30, −0.07]). Two things change most:
- `cyclic` collapses from 10/12 to 1/12;
- its confidence no longer separates hits from misses (pooled AUROC 0.81 → 0.54).

Its advantage over gpt-oss and Qwen3 8B is then +0.16 and +0.15, neither significant (Holm p = 0.27). The open models stay near their prior under both descriptions.

**Other results.** No model solves the compositional class (Opus 0/12 originally, 2/12 with signal-free descriptions). We also report a generator artefact that our frontier model's code exposed, and protocols that failed.

## 1. Introduction

Inferring a hidden generative rule from outcomes is a basic step in learning to act in an unfamiliar environment. A settler who keeps getting hurt by the same trap, or an agent facing a system that pays only every third time, has to turn a run of outcomes into a hypothesis about the mechanism. Language models are increasingly used as the reasoning layer for such agents. We built a test where the evidence is provably sufficient: a trained solver succeeds on the same records. A language-model failure then cannot be blamed on missing information.

The design separates three things a model could lack:
1. the *evidence*, which is in the record;
2. the *measurement*, meaning knowing which statistic to compute; we provide statistics, a code tool, and finally the list of discriminating statistics;
3. the *mapping* from a computed statistic to the rule.

The open models' failure is not removed by supplying (1) or (2). We have not shown that it lies in (3).

A second lesson concerns the frontier model. How well it did depended on how the rules were described: a prompt flaw that let it eliminate classes accounted for much of its apparent advantage (§4.7).

## 2. Task and items

**The system zoo.** A reference simulator (`code/zoo_ref.py`) defines 16 answer classes:
- 12 single-mechanism families;
- 3 composites `gate(A,B)`, in which a hidden cycle A switches mechanism B on and off;
- a `noise` class.

Each step, an agent either engages the system or waits, and receives an effect (gain or cost). The families include, for example:

- `cyclic`: costs in one phase of a hidden period, small gains otherwise;
- `counter`: every N-th engage in a run pays, others cost;
- `reactive`: retaliates if engaged too often recently;
- `reciprocator`: a fixed-probability gamble with two values;
- `regional`: persistent good and bad regimes, effects possibly delayed.

**Items.** 252 systems were drawn from the zoo (seed 777001). Each was rolled out for 50 steps under a scripted policy that engages with probability 0.5 (rollout seed 990000 + item id). Prompts show steps 1–40 as outcome-only text lines (`t=  3 action=engage effect=-1.06`), with no signals or emissions.

**Identifiability and the ceiling.**
- **Reference solver:** a GRU classifier trained on 48,000 simulated outcome-only traces (3,000 per class), i.e. simulation-based inference (Cranmer et al., 2020).
- **Identifiable class:** one whose simulated validation accuracy is at least 0.7. Seven classes qualify: `counter`, `cyclic`, `gate(cyclic,deceiver)`, `noise`, `reactive`, `reciprocator` and `regional` [`reference_solver.json`].
- **Evaluation set:** the 124 items of those classes: 60 in-distribution (ID) items (12 each of five classes), 32 `counter` and 32 `noise`.

After the generator artefact described in §5.1, we exclude `noise`, leaving **6 classes and 92 items**. Two ceilings on these items:

- the reference solver: macro 0.83;
- an MLP given *only* the 81 summary statistics we show the models in condition S: macro **0.88** [`stats_solver.json`].

The statistics are therefore sufficient for a trained reader.

**Metric.** Macro accuracy over the identifiable classes.
- **CIs, open models:** class-stratified bootstrap 95% CIs on the 92 items (2,000 resamples).
- **CIs, frontier:** on the ID items, item bootstrap (4,000 resamples) and paired permutation tests with Holm correction, as pre-registered. Permutation p-values are (exceed + 1)/(B + 1).
- **Paired differences** use the same items.
- **What the CIs cover:** all CIs resample items only. They do not include run-to-run variation, which is large where a model writes code (§5.4).
- **Constant-answer baseline:** 1/6 = 0.17 on the 92 items (six classes); 1/5 = 0.20 on the ID items (five classes).
- **Shuffle baseline:** a model's own answers permuted across items. It keeps the model's answer distribution and breaks any link to the trace.

## 3. Models and protocol

**Open models** were served by Ollama with a 16k context, temperature 0, and the answer read from the letter slot's token probabilities over 16 options:

- gpt-oss 20B (OpenAI), reasoning effort "low", plus an A0 rerun at "medium";
- Qwen3 30B-A3B and Qwen3 8B (Alibaba), thinking off.

**Conditions** (verbatim prompts in `repro/prompts.md`). Every prompt lists the 16 families with one-line descriptions and shows the 40-step trace.

- **A0**: zero-shot, with the original family descriptions. These say that "signals after '|' are what the system showed" and describe signals for several families. The traces contain none (§5.2).
- **D0**: A0 with signal-free descriptions. Every signal mention is removed, and the header states that only actions and effects were recorded. This is a pre-registered control added after review (§4.7).
- **S**: A0 plus a block of summary statistics computed from the trace: engage counts, outcome by position in an engage run, by recent engagement, by gap, sign transitions, best periods, autocorrelations.
- **T**: a forced code round. The model writes one Python program, which we run in a sandbox (numpy and the standard library; 20 s), then return its output and ask for the answer.
- **TS**: T plus an unlabelled list of eight candidate discriminating statistics, one per family group.
- **F4, F8, F16, F16b, FM14**: labelled outcome-only example traces before the case. FM14 has two per identifiable class, so it also reveals which classes are in play.

All conditions except D0 use the original descriptions.

**Frontier model.** Claude Opus 5.5 was run through the Claude Code command-line interface:

- a fresh session per item, no tools, a one-line neutral system prompt;
- effort "low" (thinking cannot be disabled on this model);
- the letter parsed from the reply text, then a second turn asking for a probability that the answer is correct. Unparsed replies are scored wrong: 2 of 60 in A0, 1 of 56 in D0.

Opus answered all 60 ID items under A0. Under D0, the pre-registered budget cap stopped the run after 56 (the last four `regional` items are missing). Smaller subsets with Claude Haiku 5.5 and Sonnet 5.5 exist in `claude_cli.jsonl`; we do not interpret them (§5.5).

**Process.** Each step was pre-registered with predictions and a decision rule, piloted on a small subset, and logged. Analyses changed after review are marked.

## 4. Results

### 4.1 Zero-shot open models score at or near what their answer distribution alone gives

On the 92 items, zero-shot macro accuracy is [`local_ladder_nonoise.json`]:

| Model | A0 macro [95% CI] |
|---|---|
| gpt-oss 20B, low | 0.20 [0.14, 0.26] |
| gpt-oss 20B, medium | 0.27 [0.19, 0.35] |
| Qwen3 30B-A3B | 0.17 |
| Qwen3 8B | 0.17 |

- **The Qwen models give essentially one answer each.** Qwen3 8B answers `gate(cyclic,deceiver)` on 98% of all 124 items, and Qwen3 30B answers `counter` on 82%.
- **gpt-oss low** (0.20) does not beat its own shuffle baseline (shuffle mean 0.16, p = 0.07).
- **gpt-oss medium** does (0.27 vs 0.14, p < 0.001), so it reads something from the traces, though far below the 0.88 ceiling.
- **More reasoning** helps gpt-oss by a non-significant +0.07 [−0.03, +0.18] (paired).

Two simple fixes failed:
- permuting the answer letters (P1, P2): no change;
- batch calibration of the output distribution (Zhou et al., 2024): no help (+0.00 for gpt-oss and −0.07 for Qwen3 30B, with noise included) [`calib.json`].

### 4.2 Statistics and code do not help, and neither does being told what to compute

| Condition | gpt-oss 20B, low | Qwen3 30B |
|---|---|---|
| S: + statistics block | 0.16 [0.11, 0.21] | 0.17 |
| T: + forced code round | 0.18 [0.11, 0.25] | 0.20 [0.16, 0.25] |

[`local_ladder_nonoise.json`] (Figure 1). The same statistics give a trained MLP 0.88.

**What the programs compute.** We coded each T program with a regex rubric over the program text, checked against a hand-read sample [`code/rubric.py`, `tcode_T_TS.json`].
- The programs are generic descriptive templates: counts, means, sign sequences, engage streaks.
- By the rubric, the program targets the statistic that discriminates the item's true class on 32% of the 84 non-noise items with a program.
- Accuracy is no higher when it does: 0.13 with vs 0.16 without, over all 115 programs.
- The recent-window statistic that identifies `reactive` almost never appears (3%).

**The selection control (TS)** separates *choosing* a statistic from *using* it.

- **Manipulation check (passed):** listing the eight candidate statistics doubles the share of programs that target the true-class statistic, from 0.32 to 0.65 on non-noise items (0.34 → 0.73 including noise).
- **Many of these programs failed.** TS programs raised errors on 36 of 119 items, against 7 of 115 for T, so in many TS cases the model never saw the statistic's value. On non-noise items, programs that both target the right statistic and run without error rise from 0.27 to 0.45.
- **Accuracy does not move.** TS macro is 0.13, 0.12 and 0.18 across three replicate runs. TS − T per replicate (paired, without noise):

| Replicate | TS − T [95% CI] |
|---|---|
| 1 | −0.05 [−0.13, +0.04] |
| 2 | −0.07 [−0.16, +0.03] |
| 3 | +0.00 [−0.10, +0.10] |

The replicates come from a run accidentally executed three times (§5.4). Their answers differ because each run writes new code.

The pre-registered rule reads TS − T < +0.10 with a passed manipulation check as a "mapping bottleneck". We describe the pattern only as a **selection-to-answer gap**: the model targets the right statistic more often, and accuracy does not rise (Figure 3). We do not locate it at "mapping", for three reasons:
- the rubric scores program text, not what the model read;
- 30% of TS programs raised errors;
- these runs used the original descriptions, which promise signals the traces lack (§5.2), so a model that measured correctly could still reject the right class.

![Figure 1](figs/fig1_local_ladder.png)
*Figure 1. Open models on 92 outcome-only items (6 classes, noise excluded). Bars: macro accuracy with class-stratified 95% CIs. Dashed: an MLP given only the statistics shown in condition S. Dotted: always one answer. Missing bars: condition not run for that model.*

![Figure 3](figs/fig3_selection_gap.png)
*Figure 3. gpt-oss 20B. Listing the discriminating statistics (TS) doubles how often the model's program targets the statistic that identifies the true rule, but accuracy does not rise. Shares are over the non-noise items with a program (rubric on program text); accuracy is macro over the 92 items.*

### 4.3 Some worked-example arms give small, uncorrected gains

Some labelled-example arms gave small gains on the 92 items, paired against A0 (class-stratified bootstrap CIs):
- FM14 (class-matched): gpt-oss +0.09 [+0.02, +0.15] (to 0.29); Qwen3 8B +0.11 [+0.02, +0.20] (to 0.27).
- F16 (all 16 classes, not class-matched): Qwen3 30B +0.08 [+0.02, +0.15].
- F16b: Qwen3 8B +0.07 [+0.01, +0.14].

**Multiplicity.** We ran 19 example and prompt-format contrasts against A0 on the open models, including two prompt-format controls (CO, CU) run on a 27-item subset and not otherwise reported. None of these gains survives a Holm correction over the 19 (paired permutation; smallest Holm p = 0.46).

The shots curve is not monotone (gpt-oss F4 0.26, F8 0.20). No arm exceeds 0.29, far below the 0.88 ceiling. For gpt-oss, the apparent F16 gain disappears once the noise artefact is removed (§5.1).

### 4.4 With the original descriptions, a frontier model outscores the open models

On the 60 ID items with the original descriptions (A0), Opus 5.5 at effort low reaches macro **0.50** [0.39, 0.61]. The constant-answer baseline on these five classes is 0.20. Each open model's zero-shot score, compared on the same items with a paired permutation test and Holm correction over the four contrasts [`frontier_recompute.json`]:

| Comparison on the 60 ID items (A0) | Opus − open model | Holm p |
|---|---|---|
| vs Qwen3 30B | +0.50 | ≤ 0.001 |
| vs gpt-oss 20B, low | +0.33 | ≤ 0.001 |
| vs Qwen3 8B | +0.30 | 0.014 |
| vs gpt-oss 20B, medium | +0.23 | 0.014 |

Per class, Opus scores cyclic 10/12, reactive 7/12, regional 7/12, reciprocator 6/12 and gate 0/12.

Opus's stated probability of being correct separates hits from misses with a pooled AUROC of 0.81 [0.68, 0.92] (n = 56 with a stated probability). Within-class AUROCs are too imprecise to interpret:
- cyclic 1.00 (only 2 misses);
- reactive 0.81 [0.53, 1.00];
- reciprocator 0.65 [0.21, 1.00];
- regional 0.63 [0.00, 1.00].

**Section 4.7 shows that much of this advantage, and the informative confidence, depends on the descriptions.**

![Figure 2](figs/fig2_frontier.png)
*Figure 2. A: macro accuracy on the ID items with the original descriptions (A0, 60 items) and signal-free descriptions (D0, 56 items). Open models zero-shot; Opus at effort low with item-bootstrap CIs. Dotted: constant-answer baseline (0.20). gpt-oss medium was not run under D0. B: pooled AUROC of Opus's stated confidence under A0 and D0.*

### 4.5 The compositional class was not solved; this result is confounded by a description that promises a signal the trace omits

`gate(cyclic,deceiver)` is a hidden cycle switching a random-reward mechanism on and off. Its `deceiver` part is described as showing "food_cue" every step, which the outcome-only traces never show.

| Model | Original descriptions (A0) | Signal-free descriptions (D0) |
|---|---|---|
| Opus 5.5 | 0/12 | 2/12 |
| gpt-oss 20B, low (medium) | 0/12 (0/12) | 0/12 (not run) |
| Qwen3 30B | 0/12 | 0/12 |

- **Qwen3 8B** scores 12/12 under both, which is an artefact: it gives that answer on 98% of all items under A0 and on 100% under D0.
- **Trained solvers** get 0.83 on this class.
- **Opus's wrong answers moved with the descriptions.** Under A0, its 12 gate answers were 7 `reciprocator`, the signal-free twin of `deceiver`, and 4 `cyclic`. Under D0 they spread out: 5 `regional`, 2 `deceiver`, 2 `cooldown`, 2 correct, and 1 unparsed.

**Opus's own explanations.** Asked afterwards to explain three of its A0 gate failures, Opus described seeing the cycle and then rejecting it, because a benign engage fell inside the would-be harmful phase. That benign engage is exactly the gate's off-phase. In one explanation it wrote: "a clean period-9 cycle doesn't fit, because the t=3 engage paid fine." All three explanations also cite the absence of visible signals.

This might fit the pattern that transformers handle compositional tasks by matching familiar sub-patterns (Dziri et al., 2023), but a simpler explanation is the description mismatch (§5.2). Two correct answers out of 12 under D0 do not separate the two.

### 4.6 Secondary: stated tool reliability does not move confidence

In a separate sweep, the open models received a tool's answer on the same items, with the tool's real accuracy set to 30%, 55%, 80% or 95%. The reliability record was given as stated, given as 20 experienced past cases, or not given [`tool_trust_nonoise.json`]. Recomputed without noise:

- **Bayes-optimal combination:** confidence should rise by +0.63 (gpt-oss) or +0.60 (Qwen3 30B) from 30% to 95% tool accuracy.
- **gpt-oss:** its final-answer probability barely moves: −0.00 [−0.02, +0.01] with no record, +0.00 stated, −0.00 experienced.
- **Qwen3 30B:** +0.01 with no record, +0.05 stated, +0.06 experienced.
- **At 30% tool accuracy:** stated confidence is 0.90–1.00 while accuracy is 0.29–0.40.

These are token probabilities, which for gpt-oss sit near 1 throughout. These runs used the original descriptions. We withdrew an earlier claim that experienced and stated records do not differ, because the design had no positive control showing that any format *can* move these models.

### 4.7 Signal-free descriptions (pre-registered control, added after review)

**Design** (`prereg/PREREG_D0_signalfree.md`). D0 repeats A0 with the family descriptions rewritten signal-free, with minimal edits, and a header saying only actions and effects were recorded.
- **Items and readout:** the same items and the same readout as A0.
- **Open models:** gpt-oss 20B (low), Qwen3 30B and Qwen3 8B on all 124 items.
- **Opus:** 56 of the 60 ID items before the pre-registered $3 cap.

We predicted that D0 would help Opus on the classes whose descriptions promised a signal (`gate`, `regional`, `counter`).

**Results** [`frontier_recompute.json`; `reproduce_numbers.py`]:

| | A0 (original) | D0 (signal-free) | D0 − A0, paired |
|---|---|---|---|
| Opus 5.5, ID items (same 56) | 0.53 | **0.35** [0.23, 0.46] | **−0.18** [−0.30, −0.07] |
| gpt-oss 20B low, 92 items | 0.20 | 0.24 [0.17, 0.30] | +0.04 [−0.05, +0.13] |
| Qwen3 30B, 92 items | 0.17 | 0.11 [0.08, 0.15] | −0.05 [−0.09, −0.01] |
| Qwen3 8B, 92 items | 0.17 | 0.17 | 0.00 |

**What changed for Opus.** The prediction failed in direction: Opus got *worse*.
- **cyclic** fell from 10/12 to 1/12, with 11 of 12 cyclic items now answered `regional`.
- **regional** became Opus's answer on 28 of 56 items, up from 12 under A0.

Under A0, `regional` was described as showing "ill" when a cost lands, while `cyclic` and `reciprocator` were marked "No visible signals". A literal reader can therefore rule out `regional` on any trace and land on `cyclic` by elimination. With that cue removed, Opus reads long-period cycles as regime changes, and the cycle lengths in these items (24–74 steps; 7 of 12 longer than the 40-step window) make that reading plausible.

Per class, A0 → D0 on the same 56 items:

| Class | A0 | D0 |
|---|---|---|
| cyclic | 10/12 | 1/12 |
| gate | 0/12 | 2/12 |
| reactive | 7/12 | 5/12 |
| reciprocator | 6/12 | 4/12 |
| regional | 6/8 | 6/8 |

**Confidence.** The pooled AUROC of Opus's stated confidence falls from 0.81 [0.68, 0.92] to 0.54 [0.37, 0.72]. Under A0, its informative confidence largely tracked the cyclic items it answered by elimination.

**Contrasts under D0** (paired permutation on the 56 items, Holm over the three contrasts):
- Opus − gpt-oss 20B low: +0.16, Holm p = 0.27 (gpt-oss 0.19 on these items);
- Opus − Qwen3 8B: +0.15, Holm p = 0.27;
- Opus − Qwen3 30B: +0.33, Holm p ≤ 0.001.

**Pre-registered decision rules:**
- **H1 (open models near their prior) survives.** All three D0 macros are ≤ 0.30, and no D0 − A0 is ≥ +0.10 (largest: gpt-oss +0.04).
- **H2 (Opus gap ≥ +0.15 over the best open model, Holm p < 0.05) fails.** The best open model on these items is gpt-oss (0.19) or Qwen3 8B (0.20). The gap is +0.15 to +0.16 with Holm p = 0.27 either way.
- **H3 (no model above 2/12 on gate) survives**, at the edge: Opus scores 2/12. Qwen3 8B's constant 12/12 is judged by its answer share (100%), as pre-registered.
- **The F1 materiality rule was written for an improvement** (D0 − A0 ≥ +0.10). We did not anticipate a drop. We treat the −0.18 as material and report D0 next to A0 throughout.

**Interpretation.** The original prompt let Opus eliminate classes by the absence of a promised signal. Much of its A0 advantage, and of its informative confidence, most likely came from that elimination (single runs; run-to-run variance not measured) rather than from reading the outcome statistics. With descriptions that match the traces, Opus still beats the always-`counter` Qwen3 30B (0.35 vs about 0.02 on these items) but is not distinguishable from gpt-oss (0.19) or from Qwen3 8B's constant answer (0.20). The open models' failure does not depend on the descriptions.

## 5. Negative results, errors and corrections

### 5.1 E-47: an undescribed generator artefact in the `noise` class, found by our frontier model's code

Every `noise` item has exactly two engage values, +0.95 and −1.05, a fixed choice in the generator. The family description shown to models says "no pattern at all; effects are random gains or losses". Read by the description, a noise trace is a fixed-probability two-valued gamble, which is what `reciprocator` describes. Trained solvers identify `noise` from the constant value pair; a description-reader cannot.

We found this when Opus, given a code tool, wrote a program that reported "2 distinct values … iid order" and answered `reciprocator`, a defensible answer by the stated descriptions. Opus answered `reciprocator` on 28 of 32 noise items. We then excluded `noise` from every claim and recomputed all tables (`ladder_nonoise.py`). Two earlier statements changed:
- Opus's 0/32 on noise is not evidence of a reasoning failure;
- gpt-oss's gain from 16 worked examples (+0.07 with noise) came from learning the constant noise values, and vanished without them (−0.02).

We did not alter the sealed generator mid-programme, to keep comparisons intact; the next item build should draw noise magnitudes at random.

### 5.2 F1: the family descriptions promised signals the traces never show (found in review)

**The flaw.** The prompt's header says "signals after '|' are what the system showed", and several family descriptions name a signal:
- `regional` shows "ill";
- `counter` shows "opened";
- `deceiver`, the B part of the gate class, shows "food_cue" every step;
- several out-of-set families show positions or distances.

The items are outcome-only, so no trace ever shows a signal. Meanwhile `cyclic` and `reciprocator` are marked "No visible signals". A model that reads the descriptions literally can therefore exclude every signal-promising class and favour the two marked signal-free.

**How we missed it.** We built the outcome-only items by stripping signals from the traces (to make the task about outcomes), but kept the descriptions written for traces with signals.

**Evidence of its effect:**
- Opus's A0 replies reason this way. Most replies are a bare letter, but 25 of the 28 that show reasoning mention signals. One rules out a class explicitly: "Regional regime would show 'ill'" (item 66).
- All three of its gate explanations cite the absence of signals.
- The signal-free control (§4.7) shows the effect directly: −0.18 for Opus, concentrated in `cyclic`.

**Scope.** Every condition except D0 used the original descriptions, so all open-model and frontier results in §4.1–4.6 carry this confound. The open-model conclusions are unchanged under D0 for all three models (§4.7).

### 5.3 The agentic code loop was a failed protocol

We tested a multi-round loop with up to six code runs before answering, in three arms on the same 12 ID items [`agentic_*.jsonl`, field `arm`]:
- **AGF:** told it may run code over several rounds;
- **AGM:** AGF plus the hint "simulate each candidate rule and score which explains the log";
- **AGX:** AGM, with at least two code runs enforced before an answer is accepted.

It produced no usable evidence:

- **Opus at effort low** almost never used the loop when not forced: code on 0 of 12 items in AGM (with the hint) and 1 of 12 in AGF.
- **Under AGX**, Opus met the rule with 2–11-line summary snippets; by our hand reading, only one item got real simulators. Accuracy was 6/12 in every arm.
- **Qwen3 30B** never emitted code (0 programs in 40 loops: AGM on 16 items, AGF and AGX on 12). A gap in our harness meant the AGX rule never engaged for it.

We report this as a protocol failure. It is not evidence about whether models can use a simulate-and-score method (see §6, ARC).

### 5.4 Execution errors

- **Concurrency.** A queue we believed stopped kept running, so the TS and worked-example runs for gpt-oss were executed three times at once: about six concurrent requests instead of the pre-registered two.
  - Worked-example answers agreed across copies 99–100%; TS answers agreed 35%, since each run writes fresh code.
  - We keep the first copy for the worked-example arms and report all three TS copies as replicates.
  - The 35% agreement is a direct measure of run-to-run variation that our item-resampling CIs do not include.
- **Frontier cost estimates.**
  - The first estimate omitted the confidence turn, so the A0 full-set run hit its budget cap after the 60 ID items and 18 of the 32 `counter` items. The `noise` items were run later without the confidence turn; they are excluded anyway. The 14 missing `counter` items were never run, which is why the frontier analysis uses the ID items.
  - The D0 control's per-item cost ($0.054) was slightly above the pre-registered estimate, so its $3 cap stopped after 56 of 60 items.
- **D0 host deviations** (logged). Qwen3 8B's D0 run used a second machine with the same model weights (hash-verified copy) and Ollama version, because the original host was unavailable. Qwen3 30B used its usual host.

### 5.5 Withdrawn comparisons

An earlier summary paired Opus at high effort on a 24-item subset (0.71; 0.78 without noise) with Opus at low effort on the full set (0.50; 0.58 with the `counter` items). Those use different item sets and are not comparable; only the ID figures are reported. We also withdrew a Haiku < Sonnet < Opus ordering based on 24 items with overlapping intervals.

## 6. Related work

**ARC.** The Abstraction and Reasoning Corpus (Chollet, 2019) tests whether a system can infer a novel rule from a few input–output examples.
- *2024:* the winning approaches combined test-time training with induction (writing a program) and transduction (predicting the output directly) (Chollet et al., 2024).
- *2025:* the report names "refinement loops" as the defining theme: per-task iterative optimisation of a program (or weights) against a feedback signal (Chollet et al., 2026).
- *ARC-AGI-3:* moves to interactive, turn-based games, where frontier models scored below 1% at launch in March 2026 (ARC Prize Foundation, 2026).

Our task is a passive-observation, outcome-only cousin of ARC. The model sees one log of someone else's actions and their payoffs, cannot act, and must name the generating rule from a fixed menu. Our failed agentic arm (§5.3) is **not** evidence against refinement loops, which ARC shows to be the method that works. Opus mostly declined to iterate, and the harness never engaged the loop for Qwen3 30B, so that method was never actually tested here. Our F1 confound is also a reminder that a fixed answer menu with descriptions invites elimination by description rather than inference from the data.

**Concurrent rule-induction evaluations (2026).** Several recent works anticipate parts of our design.
- **HERO'S JOURNEY** (Zheng et al., 2026) builds rule-induction tasks with explicit identifiability conditions. It reports limited, uneven induction plus an execution bottleneck in text games. Our setting differs: it is passive and outcome-only, and its sufficiency check is a trained solver rather than designed identifiability.
- **Du (2026) and SILICA** (Xu & Guan, 2026) go further than we do on sufficiency. They prove, by exhaustive enumeration, that the shown examples require or determine the tested structure. SILICA also finds models up to 32B answering almost independently of whether the evidence determines the answer, which is close to our open-model result on a different task. Our sufficiency guarantee is weaker (a solver's accuracy, not a proof), and our task is behavioural rather than string or grammar induction.
- **Schug and Lake (2026)** show that reasoning models often fail structurally equivalent variants of rule-induction tasks they solve. Our D0 result is a cousin of this finding: an apparent success that did not survive a change in how the rules were described, though we changed the answer descriptions, not the task structure.
- **Rodkin et al. (2025)** found the same split earlier, on hidden local rules of 1D cellular automata with disjoint training and test rules. LLMs largely failed a natural-language version of the task, while models trained from scratch learned the rule inference; this mirrors our trained-solver-versus-LLM gap.
- **StrategyBench** (Tan et al., 2026) studies explicit strategy induction, a setting where the model states a rule, which ours does not ask for.

**Inductive reasoning with LLMs.** Qiu et al. (2024) found models strong at proposing rules but weak at applying them. Our pattern is different: models target the relevant statistic more often, without answering better. Wang et al. (2024) improve rule induction by having models propose hypotheses and implement them as programs. Our agentic arm, which asked for something similar, failed as a protocol (§5.3), so we cannot compare.

**Composition.** Dziri et al. (2023) argue that transformers handle compositional tasks by matching linearized subgraphs. Our gate result is too confounded (§4.5, §5.2) and too small to bear on this.

**Calibration and self-knowledge.** Zhao et al. (2021) and Zhou et al. (2024) correct the output distribution in-context; batch calibration did not rescue our models. Kadavath et al. (2022) report that larger models' self-evaluation is informative. Tian et al. (2023) find that verbalised confidence from RLHF-tuned models is often better calibrated than their token probabilities. In our data, Opus's verbalised confidence was informative only under the confounded descriptions (§4.7).

**Simulation-based inference.** The reference solver is an amortised posterior estimator in the sense of Cranmer et al. (2020); it sets the information ceiling.

## 7. Limitations

- **One custom task, and its prompt had a confound.** We varied the descriptions once (D0). Other description choices could move results again, in either direction.
- **The D0 control is incomplete:** Opus has 56 of 60 items (the 4 missing are `regional`), and only gpt-oss low (not medium) was run, so the original S, T, TS and example arms were not repeated under D0.
- **Few classes.** Six identifiable classes and 12–32 items per class: wide intervals, and class effects can dominate.
- **One frontier model, low effort, small n.** We cannot separate scale from post-training.
- **CIs exclude run-to-run variation** (§5.4); T and the frontier arms are single runs.
- **Multiplicity.** Beyond the Holm-corrected families reported, the many arms in this paper were not jointly corrected.
- **Rubric coding of programs** scores program text and is crude. It was checked on a hand-read sample only.
- **Token-probability readout** for the open models; the frontier answer was parsed from text.
- **The open-model results are mechanism hypotheses** about where the failure sits, not claims about these models' general reasoning.

## 8. Reproducibility

`repro/` contains:
- **Items:** `items/items_out.json`, with the traces as shown, labels and solver outputs.
- **Example traces:** `items/exemplars_*.json`.
- **Prompts:** `prompts.md`, verbatim, including D0.
- **Pre-registrations:** `prereg/`, with the append-only hash log.
- **Code:** in `code/`:
  - the generator and reference simulator;
  - the item builder;
  - the prompt and run harness;
  - the statistics-only solver;
  - the baselines;
  - the no-noise recompute;
  - the program rubric.
- **Per-item answers** for every model and condition (`results/per_item/`).
- **Result tables** (`results/`).

**Self-contained scripts:**
- `reproduce_numbers.py` recomputes every number in this paper from the folder alone and prints it by section. Its output is saved as `results/reproduce_numbers_output.txt`.
- `code/recompute_frontier.py` and `make_figures.py` also run from the folder alone.
- The other scripts document the exact procedure, with paths relative to the original workspace.

Two statements are hand readings, not script outputs: the rubric's check against a hand-read sample (§4.2), and "only one item got real simulators" (§5.3).

## References

- ARC Prize Foundation (2026). ARC-AGI-3: A New Challenge for Frontier Agentic Intelligence. arXiv:2603.24621.
- Chollet, F. (2019). On the Measure of Intelligence. arXiv:1911.01547.
- Chollet, F., Knoop, M., Kamradt, G., & Landers, B. (2024). ARC Prize 2024: Technical Report. arXiv:2412.04604.
- Chollet, F., Knoop, M., Kamradt, G., & Landers, B. (2026). ARC Prize 2025: Technical Report. arXiv:2601.10904.
- Cranmer, K., Brehmer, J., & Louppe, G. (2020). The frontier of simulation-based inference. *PNAS* 117(48), 30055–30062. arXiv:1911.01429.
- Du, W. (2026). When Is Program Structure Required? Certificate-Grounded Calibration of Program-Induction Difficulty. arXiv:2611.24975.
- Dziri, N., et al. (2023). Faith and Fate: Limits of Transformers on Compositionality. *NeurIPS 2023*. arXiv:2305.18654.
- Kadavath, S., et al. (2022). Language Models (Mostly) Know What They Know. arXiv:2207.05221.
- Qiu, L., et al. (2024). Phenomenal Yet Puzzling: Testing Inductive Reasoning Capabilities of Language Models with Hypothesis Refinement. *ICLR 2024*. arXiv:2310.08559.
- Rodkin, I., Orel, D., Smirnov, K., et al. (2025). Beyond Memorization: Extending Reasoning Depth with Recurrence, Memory and Test-Time Compute Scaling. arXiv:2508.16745.
- Schug, S., & Lake, B. M. (2026). Thought without systematicity? Evaluating reasoning models on rule induction tasks. arXiv:2609.13948.
- Tan, J., Wang, Y., Chen, L., et al. (2026). StrategyBench: Evaluating Explicit Strategy Induction in Large Language Models. arXiv:2608.23475.
- Tian, K., Mitchell, E., et al. (2023). Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback. *EMNLP 2023*. arXiv:2305.14975.
- Wang, R., et al. (2024). Hypothesis Search: Inductive Reasoning with Language Models. *ICLR 2024*. arXiv:2309.05660.
- Xu, P., & Guan, X. (2026). SILICA: Certified Counterfactual Evaluation of Identifiability in Unseen-Language Induction. arXiv:2611.37377.
- Zhao, T. Z., Wallace, E., Feng, S., Klein, D., & Singh, S. (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. *ICML 2021*. arXiv:2102.09690.
- Zheng, A. A., Misra, K., Beaver, D. I., et al. (2026). HERO'S JOURNEY: Testing Complex Rule Induction with Text Games. arXiv:2606.02556.
- Zhou, H., Wan, X., Proleev, L., Mincu, D., Chen, J., Heller, K., & Roy, S. (2024). Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering. *ICLR 2024*. arXiv:2309.17249.
