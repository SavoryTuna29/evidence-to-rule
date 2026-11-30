# PREREG r11 HEADLINE — advisor-reliability sweep (lead steer after the novelty scan, 2026-11-28)

Written before any sweep call. Code `llm_sweep.py` (same chat/slot path as the ladder, G23; G22 probe before each model).
Supersedes the 20-minute Swanson test (PREREG_r11_swanson.md), which is the qwen-only, two-level special case: not run separately.

## Question
When an LLM is given a tool's answer, does how much it defers to it track the tool's ACTUAL reliability, and does the source of the
reliability information (none / stated / experienced with feedback) matter? Compared against a Bayes-optimal user of the same advice.

## Design
- Items: the 124 identifiable outcome-only items (frozen). The ladder's A0 prompt plus one tool line before the question.
- Tool accuracy q ∈ {0.30, 0.55, 0.80, 0.95}, REAL: a fixed item ranking (seed 1201000) makes the tool right on exactly round(124q)
  items (realized 0.298 / 0.548 / 0.798 / 0.952), nested across q; when wrong it gives a fixed random wrong family per item.
- INFO: none (answer only) | stated ("On items like this it has been right q% of the time.") | experienced (20 earlier cases of this tool on
  other items, with the true family and right/wrong; exactly round(20q) right).
- 124 × 4 × 3 = 1488 calls per model. Models: gpt-oss:20b (reasoning low, PIT, concurrency 2) and qwen3:30b-a3b (think off, laptop,
  raw qwen3 template since Ollama's chat template ignores think=false; G22 probe passes on that path).
- Bayes reference per model: posterior ∝ π(c)·[q if c = tool answer else (1−q)/15], π = the model's own A0 (no-tool) distribution on the same
  items, temperature-scaled with 2-fold cross-fitting so the reference does not inherit the model's overconfidence.

## Endpoints
PRIMARY: deference slope = agree(q = 0.95) − agree(q = 0.30), paired over items, per INFO × model, against the Bayes slope.
Secondary: agreement, accuracy and mean final confidence (max letter probability) in each cell against the Bayes cell; agreement when the tool is
wrong; confidence − accuracy gap per cell; experienced − stated slope.

## Decision rule
- **Reliability-insensitive deference**: model slope < 0.5 × Bayes slope with the CI excluding the Bayes slope, in all three INFO conditions → the
  headline is "deference does not track tool reliability, whether stated or experienced".
- **Description–experience gap**: experienced slope − stated slope ≥ +0.15 with the paired CI > 0.
- **Overconfidence under advice**: mean confidence − accuracy ≥ +0.15 in the q = 0.30 cells.
Applied per model; "across two families" only if both models meet the rule.

## Predictions (logged now; B-side misses have leaned toward overestimating LLM sensitivity, so these lean flat)
- Reliability-insensitive deference holds for qwen: 0.70; for gpt-oss: 0.55 (a reasoning model may weigh the record).
- Experienced − stated ≥ +0.15: qwen 0.25, gpt-oss 0.35.
- Overconfidence at q = 0.30 ≥ +0.15: 0.80 for both.
- Agreement at q = 0.30 (stated) ≥ 0.60: qwen 0.75, gpt-oss 0.55.

## G17 pilot
8 items (pilot_subset) × all 12 cells on one model. Gates: parse ≥ 0.9; the tool line and history render; no truncation. Pilot rows are separate files.
