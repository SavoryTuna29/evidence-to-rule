# PREREG r12 checks on the ladder claim (lead, r12 panel) — written 2026-11-28 before any new model call

Reviewer objection: the ladder compares ZERO-SHOT models with TRAINED comparators. Three cheap checks before calling it a concept limit.

## (a) In-context worked examples — NEW MODEL CALLS
Items: the frozen 124 identifiable outcome-only ladder items (runs/r11/ladder/items_out.json). Same prompt, chat path and letter slot as
condition F16 (llm_ladder.py; F16 text byte-identical, G23). Exemplars are fresh outcome-only simulations (40 steps, no signals),
labelled, shown before the trace.
- F4, F8   : the first 4 / 8 exemplars of the existing F16 set (nested, same order)  -> shots curve 0 / 4 / 8 / 16 on one pool
- F16      : existing run (1 per class, all 16 classes, seed 1111000)
- F16b     : a second independent 1-per-class draw (seed 1112000) -> exemplar-set variance
- FM14     : 2 per IDENTIFIABLE class (the 7 item classes; seed 1113000), shuffled. Generous: it also hands over the answer prior.
Models: gpt-oss:20b think=low, conc 2, PIT (now). qwen3:8b (same arms + A0/C0) on PIT when free RAM >= 7 GB. qwen3:30b-a3b only if ALife reports a
laptop gap (F16 already exists for it).
PRIMARY: macro identifiable-class accuracy of each arm and its paired difference vs A0 (class-stratified bootstrap, as r11).
Read next to (b) baselines: an arm counts as above its answer prior only if macro > the 95th percentile of its own shuffle baseline.
Decision rule (fixed now):
- any arm macro >= 0.50 (about halfway from chance to the stats-only solver 0.89) -> drop "concept limit"; call it a zero-shot limit that
  examples remove.
- best arm in (0.30, 0.50) -> claim becomes "examples help partially; still far below a solver given the same statistics".
- all arms <= 0.30 -> claim stands, stated as "including with up to 16 worked examples".
Predictions (G24: shaded down from my first guesses): P(F16b within +-0.05 of F16) = 0.6; P(FM14 - A0 >= +0.10) = 0.35;
P(F4 < F8 < F16 strictly) = 0.4; P(any arm >= 0.50) = 0.05.
Known before registration (logs, no new calls): F16 gpt-oss 0.24 [0.18, 0.31], qwen3:30b 0.21; gpt-oss F16 gain is mostly the noise class.

## (b) Per-class majority / answer-prior baselines — LOGS ONLY (ladder_baselines.py)
constant = best single answer (1/7 = 0.143 macro); shuffle = the model's own answers permuted across items (2000 perms; mean, 95th pct, p).
Reported next to every macro score.

## (c) T-arm programs — LOGS ONLY (ladder_tcode.py + hand-read sample)
Regex rubric per true class for the discriminating outcome statistic (period in time; position in engage run; engages in a recent window;
sign regimes / delay; distinct effect values). Report: share of programs computing the true-class statistic; whether that share is higher on
items of that class than its base rate (= the program adapts to the trace); accuracy when computed vs not. Rubric is crude: a hand-read sample of
programs (>= 2 per class per model) is the check on it.

## Sweep2 pre-statement (lead)
gpt-oss part (a) is VOID for the Bayes contrast if its "alone" answers are near one-hot: > 80% of alone distributions with max p >= 0.999
(raw). Then gpt-oss switch rates are reported descriptively only; the Bayes switch contrast uses qwen3:8b.
Sweep wording: "confidence flat vs real accuracy" stated as facts only; "no description-experience gap" is WITHDRAWN (no positive control).

## (d) Statistic-selection control for the code arm (lead, r12 follow-up) — written before any TS call
Condition TS = condition T (forced single code round, same caps/retry, same chat path) + a list of 8 candidate discriminating statistics placed
before the code instructions, one per family group, UNLABELLED as to which family each diagnoses, fixed order (llm_ladder.CAND_STATS). OUT set only
(124 items), gpt-oss:20b think=low, conc 2, run right after the gpt-oss (a) arms.
PRIMARY: paired macro TS − T (class-stratified bootstrap).
MANIPULATION CHECK: share of TS programs computing the true-class statistic (ladder_tcode.py rubric) must rise vs T (0.34) by >= +0.15, else the
test is VOID (the list did not change what was computed).
Decision rule (fixed now): TS − T >= +0.20 -> the bottleneck is hypothesis/statistic SELECTION; TS − T < +0.10 with the check passed -> the
bottleneck is MAPPING statistics to rules; in between -> mixed, report both. Also read against TS's own shuffle baseline (b).
Predictions (G24-shaded): P(manipulation check passes) = 0.6; P(TS − T >= +0.20) = 0.15; P(TS − T < +0.10) = 0.6.
