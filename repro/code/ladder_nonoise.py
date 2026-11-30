"""r12 E-47 (lead): every r11/r12 ladder macro with and without the noise class (noise items are invalid for reasoning claims: generator
artifact, BUGS.md). Logs only. -> runs/r11/ladder/nonoise.json and a markdown table on stdout."""
import json, sys
import numpy as np
sys.dont_write_bytecode = True
from llm_ladder import macro, strat_boot
I = {it["id"]: it["label"] for it in json.load(open("runs/r11/ladder/items_out.json"))}


def score(rows, drop):
    X = [r for r in rows if not (drop and I[r["item"]] == "noise")]
    lab = np.array([I[r["item"]] for r in X]); ans = np.array([r["answer"] or "NONE" for r in X]); cls = sorted(set(lab))
    return dict(n=len(X), macro=macro(lab, ans, cls), ci=strat_boot(lambda i: macro(lab[i], ans[i], cls), lab))


def paired(rows, base, drop):
    b = {r["item"]: r["answer"] == I[r["item"]] for r in base}; X = [r for r in rows if r["item"] in b and not (drop and I[r["item"]] == "noise")]
    lab = np.array([I[r["item"]] for r in X]); c1 = np.array([r["answer"] == I[r["item"]] for r in X]); c0 = np.array([b[r["item"]] for r in X]); cls = sorted(set(lab))
    f = lambda i: float(np.mean([c1[i][lab[i] == c].mean() - c0[i][lab[i] == c].mean() for c in cls]))
    return dict(diff=f(np.arange(len(X))), ci=strat_boot(f, lab))


res = {}; lines = ["| source | cond | n | macro (7 cls) [CI] | macro w/o noise (6 cls) [CI] | − A0 w/o noise [CI] |", "|---|---|---|---|---|---|"]
srcs = [(t, [json.loads(l) for l in open(f"runs/r11/ladder/{t}.jsonl")]) for t in ("oss_low", "oss_med", "q30", "q8")]
fr = [json.loads(l) for l in open("runs/r12/frontier/cli8.jsonl")]
for m in ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"):
    srcs.append((m, [r for r in fr if r["model"] == m]))
for tag, rows in srcs:
    conds = sorted({r["cond"] for r in rows if not r["cond"].startswith("C")})
    base = [r for r in rows if r["cond"] == "A0"]
    for c in conds:
        R = [r for r in rows if r["cond"] == c]; a, b = score(R, False), score(R, True)
        p = paired(R, base, True) if c != "A0" and base else None
        res[f"{tag}|{c}"] = dict(with_noise=a, without_noise=b, minus_A0_without_noise=p)
        f = lambda d: f"{d['macro']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"
        lines.append(f"| {tag} | {c} | {a['n']}/{b['n']} | {f(a)} | {f(b)} | " + (f"{p['diff']:+.2f} [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}]" if p else "—") + " |")
s = json.load(open("runs/r11/ladder/stats_solver.json"))["items_per_class"]
res["stats_solver"] = dict(with_noise=float(np.mean(list(s.values()))), without_noise=float(np.mean([v for k, v in s.items() if k != "noise"])))
lines.append(f"| stats-only solver | — | 124 | {res['stats_solver']['with_noise']:.2f} | {res['stats_solver']['without_noise']:.2f} | — |")
json.dump(res, open("runs/r11/ladder/nonoise.json", "w"), indent=1, default=float); print("\n".join(lines))
