# PREREG r10 (e4): ADVICE-CALIBRATION test (lead; EXPLORATORY; registered before any call)
Swanson: judge-advisor literature (Yaniv 2004, egocentric discounting: humans under-weight advice; citation to verify).
Our hybrid LLM over-weights it. Script llm_advice.py; qwen3:30b-a3b; letter slot; think off.

- Items: 48 from the e3 hybrid sets (seed 777040): 24 where the tool is CORRECT, 24 where it is WRONG (sources: full 12,
  outcome 8, conflict 14, conflict_otool 14). Same tool readout (solver top-5) as e3.
- Manipulation (within item): "On items like this, this model has been right R% of the time.", R ∈ {92, 55, 30}.
  CONTROL framing: "... a different, unrelated model has been right R% ..." (the number carries no information about
  this tool). 48 × 3 × 2 = 288 calls. Stated R is independent of actual tool correctness by design.
- Baseline: the same items in the e3 hybrid run, with no track record.
- Endpoints (real framing):
  - deference slope = agree-rate(R 92) − agree-rate(R 30), paired by item (bootstrap CI);
  - confidence slope = mean token confidence(92) − (30);
  - per R: accuracy, ECE, and agree-rate split by tool right / wrong.
  - Control: the same slopes should be ≈ 0.
- Normative reading: a calibrated advisee defers more at 92% than at 30% and lowers its confidence at 30%. With the
  number uninformative (control), neither should move.
- G17: the first 48 calls (R 92, real) are the pilot. Parse ≥ 95%, else stop.
- Predictions:
  - deference slope ≥ 0.20 (real): 0.35;
  - confidence slope ≥ 0.15 (real): 0.4;
  - control slopes within ±0.05: 0.6;
  - agree-rate ≥ 0.7 even at R 30 (over-weighting persists): 0.55.
- Laptop only; coherence sanity check; window coordinated with ALife (about 20 min).
