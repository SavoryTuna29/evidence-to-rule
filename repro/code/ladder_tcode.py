"""r12 (c): what do the forced-code-round (T) programs compute? Regex rubric on the code (crude; read with the hand-checked sample).
For each item's TRUE class, the discriminating outcome statistic (from the family descriptions) and a pattern that detects code computing it:
  cyclic, gate(cyclic,deceiver) -> periodicity in time (modulo / period / autocorrelation / FFT)
  counter     -> effect by position within an engage run (streak / consecutive count / run index)
  reactive    -> effect by number of engages in a recent window (window / rolling / slice of the previous k steps / convolve)
  regional    -> persistent sign regimes over time (runs of sign) or a delay between engage and effect (lag / shift)
  reciprocator, noise -> distinct effect values (two fixed values vs random magnitudes: unique / set / round + counts)
Outputs: per model, share of programs that compute the true class's statistic; accuracy when they did vs did not; whether the printed output
also showed it (statistic present in code_out text).  python ladder_tcode.py -> runs/r11/ladder/tcode.json"""
import json, re, sys
import numpy as np
sys.dont_write_bytecode = True
D = "runs/r11/ladder"; I = {it["id"]: it["label"] for it in json.load(open(f"{D}/items_out.json"))}
PAT = dict(period=r"%\s*[\w(]|period|autocorr|correlate|fft|cycle", runpos=r"streak|consecutive|run_?len|in_run|run_pos|runs? of engage|engage run",
           window=r"window|rolling|convolve|\[\s*max\(0|\[\s*\w+\s*-\s*\d+\s*:\s*\w+\s*\]|last_?\d|recent", regime=r"sign.{0,40}run|run.{0,40}sign|regime|lag|shift|delay",
           distinct=r"unique|set\(|value_counts|Counter|np\.round|round\(")
NEED = {"cyclic": "period", "gate(cyclic,deceiver)": "period", "counter": "runpos", "reactive": "window", "regional": "regime", "reciprocator": "distinct", "noise": "distinct"}
res = {}; COND = sys.argv[1] if len(sys.argv) > 1 else "T"; OUT = "tcode.json" if COND == "T" else f"tcode_{COND}.json"
for tag in ("oss_low", "q30", "q8"):
    if not any(json.loads(l)["cond"] == COND for l in open(f"{D}/{tag}.jsonl")) if __import__("os").path.exists(f"{D}/{tag}.jsonl") else True:
        continue
    R = [r for r in map(json.loads, open(f"{D}/{tag}.jsonl")) if r["cond"] == COND and r.get("code")]
    hit = np.array([bool(re.search(PAT[NEED[I[r["item"]]]], r["code"], re.I)) for r in R]); ok = np.array([r["answer"] == I[r["item"]] for r in R])
    per = {}
    for c in NEED:
        m = np.array([I[r["item"]] == c for r in R]); per[c] = dict(n=int(m.sum()), computed=round(float(hit[m].mean()), 2), acc_if=round(float(ok[m & hit].mean()), 2) if (m & hit).any() else None,
                                                                    acc_ifnot=round(float(ok[m & ~hit].mean()), 2) if (m & ~hit).any() else None)
    any_stat = {k: round(float(np.mean([bool(re.search(p, r["code"], re.I)) for r in R])), 2) for k, p in PAT.items()}
    res[tag] = dict(n=len(R), computed_true_stat=float(hit.mean()), acc_if_computed=float(ok[hit].mean()), acc_if_not=float(ok[~hit].mean()), per_class=per, any_stat=any_stat,
                    errors=int(sum(bool(re.search("Error|Traceback", r.get("code_out") or "")) for r in R)), mean_lines=float(np.mean([r["code"].count("\n") for r in R])))
    print(tag, json.dumps(res[tag], indent=0))
json.dump(res, open(f"{D}/{OUT}", "w"), indent=1)
