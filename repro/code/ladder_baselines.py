"""r12 (b): per-class majority / answer-prior baselines next to the ladder macro scores (logs only, no model calls).
  constant   = best single constant answer (any of the 7 identifiable classes): macro = 1/7 exactly
  shuffle    = the model's OWN answers permuted across items (keeps its answer distribution, breaks any link to the trace): mean and 95% range of
               macro over 2000 permutations; the model beats its answer prior only if its macro is above this range
  python ladder_baselines.py -> runs/r11/ladder/baselines.json"""
import json, sys
import numpy as np
sys.dont_write_bytecode = True
from llm_ladder import macro

D = "runs/r11/ladder"; I = {it["id"]: it["label"] for it in json.load(open(f"{D}/items_out.json"))}; res = {}
for tag in ("oss_low", "q30", "oss_med", "q8"):
    try:
        rows = [json.loads(l) for l in open(f"{D}/{tag}.jsonl")]
    except FileNotFoundError:
        continue
    res[tag] = {}
    for cond in sorted({r["cond"] for r in rows if not r["cond"].startswith("C")}):
        R = [r for r in rows if r["cond"] == cond]; lab = np.array([I[r["item"]] for r in R]); ans = np.array([r["answer"] or "NONE" for r in R]); cls = sorted(set(lab))
        g = np.random.default_rng(0); sh = [macro(lab, ans[g.permutation(len(ans))], cls) for _ in range(2000)]
        top = max(set(ans), key=list(ans).count)
        res[tag][cond] = dict(n=len(R), macro=macro(lab, ans, cls), constant=1 / len(cls), shuffle_mean=float(np.mean(sh)), shuffle_95=float(np.quantile(sh, .95)),
                              p_vs_shuffle=float(np.mean(np.array(sh) >= macro(lab, ans, cls))), top_answer=top, top_share=float(np.mean(ans == top)),
                              per_class={c: round(float(np.mean(ans[lab == c] == c)), 2) for c in cls})
        x = res[tag][cond]; print(tag, cond, "macro %.3f  constant %.3f  shuffle %.3f (95%% %.3f, p=%.3f)  top=%s %.2f" % (x["macro"], x["constant"], x["shuffle_mean"], x["shuffle_95"], x["p_vs_shuffle"], top, x["top_share"]))
json.dump(res, open(f"{D}/baselines.json", "w"), indent=1)
