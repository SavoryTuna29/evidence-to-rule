"""r11 check (lead): does dividing out each model's answer prior rescue outcome-only accuracy? Logs-only.
Batch calibration (Zhou et al. 2024, ICLR; the logs-only variant of Zhao et al. 2021 contextual calibration): prior = mean predicted
distribution over the OTHER fold of items (2-fold cross-fit), p_cal(c) ∝ p(c) / prior(c); re-score macro identifiable accuracy.
  python ladder_calib.py -> runs/r11/ladder/calib.json"""
import json, sys
import numpy as np
sys.dont_write_bytecode = True
from llm_items import CLASSES
from llm_ladder import macro, strat_boot

I = {it["id"]: it for it in json.load(open("runs/r11/ladder/items_out.json"))}; res = {}
for tag in ("oss_low", "q30"):
    rows = [json.loads(l) for l in open(f"runs/r11/ladder/{tag}.jsonl")]; res[tag] = {}
    for cond in ("A0", "S", "T"):
        R = [r for r in rows if r["cond"] == cond and r["dist"]]
        P = np.array([r["dist"] for r in R]); lab = np.array([I[r["item"]]["label"] for r in R]); cls = sorted(set(lab))
        fold = np.arange(len(R)) % 2; Q = np.zeros_like(P)
        for f in (0, 1):
            prior = P[fold != f].mean(0); q = P[fold == f] / np.clip(prior, 1e-9, None); Q[fold == f] = q / q.sum(1, keepdims=True)
        raw = np.array([CLASSES[i] for i in P.argmax(1)]); cal = np.array([CLASSES[i] for i in Q.argmax(1)])
        d = lambda i: macro(lab[i], cal[i], cls) - macro(lab[i], raw[i], cls)
        res[tag][cond] = dict(n=len(R), macro_raw=macro(lab, raw, cls), macro_cal=macro(lab, cal, cls), diff=d(np.arange(len(R))), diff_ci=strat_boot(d, lab),
                              top_prior={CLASSES[i]: round(float(P.mean(0)[i]), 3) for i in np.argsort(-P.mean(0))[:3]},
                              cal_answer_counts={k: int(v) for k, v in zip(*np.unique(cal, return_counts=True))},
                              per_class_cal={c: round(float(np.mean(cal[lab == c] == c)), 2) for c in cls})
        print(tag, cond, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[tag][cond].items()}))
json.dump(res, open("runs/r11/ladder/calib.json", "w"), indent=1, default=float)
