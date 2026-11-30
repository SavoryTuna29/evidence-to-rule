"""Recompute the frontier contrast (paper §4.4) and the signal-free description control D0 (paper §4.7) from the per-item answers in
../results/per_item/. Opus 5.5 (effort low) vs each local zero-shot arm on the SAME 60 in-distribution (ID) items: macro accuracy, item-bootstrap
CI (4000), paired permutation test (answers swapped per item, 4000; p = (exceed + 1) / (4000 + 1)), Holm correction over the 4 contrasts;
pooled AUROC of stated confidence with an item-bootstrap CI, and class-conditional AUROC with bootstrap CIs (classes with >= 3 items and both hits
and misses). The A0 section's random stream is unchanged from the first version (so its numbers are identical); later sections use their own seeds.
Output: ../results/frontier_recompute.json
  python recompute_frontier.py"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from llm_ladder import macro
from llm_analyze import auroc
R = os.path.join(H, "..", "results"); PI = os.path.join(R, "per_item"); I = {it["id"]: it for it in json.load(open(os.path.join(H, "..", "items", "items_out.json")))}
rd = lambda f: [json.loads(l) for l in open(os.path.join(PI, f)) if l.strip()]
OPEN = ("oss_low", "oss_med", "q30", "q8")


def mac(ans, ids):
    lab = np.array([I[i]["label"] for i in ids]); return macro(lab, np.array([ans[i] or "NONE" for i in ids]), sorted(set(lab)))


def contrasts(oa, opens, ID, g, res, key):
    boots = [mac(oa, list(np.array(ID)[g.integers(0, len(ID), len(ID))])) for _ in range(4000)]
    res[f"opus_{key}"] = dict(n=len(ID), macro=mac(oa, ID), ci_item_boot=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))])
    ps = []
    for tag, L in opens.items():
        ids = [i for i in ID if i in L]; d = mac(oa, ids) - mac(L, ids); null = []
        for _ in range(4000):
            sw = g.random(len(ids)) < 0.5
            a = {i: (L[i] if s else oa[i]) for i, s in zip(ids, sw)}; b = {i: (oa[i] if s else L[i]) for i, s in zip(ids, sw)}; null.append(mac(a, ids) - mac(b, ids))
        ps.append((tag, d, (int(np.sum(np.abs(null) >= abs(d))) + 1) / (len(null) + 1), len(ids)))
    m = len(ps); order = sorted(range(m), key=lambda k: ps[k][2]); holm = [None] * m; run = 0
    for rank, k in enumerate(order):
        run = max(run, min(1, (m - rank) * ps[k][2])); holm[k] = run
    for k, (tag, d, p, n) in enumerate(ps):
        res[f"opus_minus_{tag}_{key}"] = dict(n=n, diff=float(d), p_perm=p, p_holm=float(holm[k]))


def conf(op, ids, res, key, seed):
    g = np.random.default_rng(seed); X = [op[i] for i in ids if op[i].get("verbal") is not None]
    v = np.array([x["verbal"] for x in X]); y = np.array([x["answer"] == I[x["item"]]["label"] for x in X])
    bs = [auroc(v[k], y[k]) for k in (g.integers(0, len(X), len(X)) for _ in range(4000)) if 0 < y[k].sum() < len(k)]
    res[f"auroc_pooled_{key}"] = dict(n=len(X), auroc=float(auroc(v, y)), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
    ng = np.array([I[x["item"]]["label"] != "gate(cyclic,deceiver)" for x in X])
    res[f"auroc_pooled_nogate_{key}"] = float(auroc(v[ng], y[ng]))
    for c in sorted({I[i]["label"] for i in ids}):
        Xc = [x for x in X if I[x["item"]]["label"] == c]; yc = np.array([x["answer"] == c for x in Xc]); vc = np.array([x["verbal"] for x in Xc])
        if len(Xc) >= 3 and 0 < yc.sum() < len(yc):
            bs = [auroc(vc[k], yc[k]) for k in (g.integers(0, len(Xc), len(Xc)) for _ in range(4000)) if 0 < yc[k].sum() < len(k)]
            res[f"auroc_{c}_{key}"] = dict(n=len(Xc), misses=int((~yc).sum()), auroc=float(auroc(vc, yc)), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])


res = {}
op = {r["item"]: r for r in rd("claude_cli.jsonl") if r["model"] == "claude-opus-5-5" and r["cond"] == "A0"}
ID = sorted(i for i in op if I[i]["category"] == "ID")
A0 = {t: {r["item"]: r["answer"] for r in rd(f"ladder_{t}.jsonl") if r["cond"] == "A0"} for t in OPEN}
contrasts({i: op[i]["answer"] for i in ID}, A0, ID, np.random.default_rng(0), res, "ID")       # first-version stream (seed 0)
conf(op, ID, res, "A0_ID", 1)
res["constant_answer_baseline_ID"] = 1 / len({I[i]["label"] for i in ID})

D0F = os.path.join(PI, "claude_cli_d0.jsonl")
if os.path.exists(D0F):                                 # signal-free description control (red-team F1; prereg/PREREG_D0_signalfree.md)
    od = {r["item"]: r for r in rd("claude_cli_d0.jsonl") if r["model"] == "claude-opus-5-5" and r["cond"] == "D0" and not (r["answer"] is None and r.get("error"))}  # unparsed = wrong, as in A0; cap-stopped rows excluded
    IDd = sorted(i for i in od if I[i]["category"] == "ID")
    D0 = {t: {r["item"]: r["answer"] for r in rd(f"ladder_{t}_d0.jsonl") if r["cond"] == "D0"} for t in ("oss_low", "q30", "q8") if os.path.exists(os.path.join(PI, f"ladder_{t}_d0.jsonl"))}
    contrasts({i: od[i]["answer"] for i in IDd}, D0, IDd, np.random.default_rng(2), res, "D0_ID")
    conf(od, IDd, res, "D0_ID", 3)
    both = [i for i in IDd if i in op]; g = np.random.default_rng(4)
    oa, ob = {i: op[i]["answer"] for i in both}, {i: od[i]["answer"] for i in both}
    bs = [mac(ob, s) - mac(oa, s) for s in (list(np.array(both)[g.integers(0, len(both), len(both))]) for _ in range(4000))]
    res["opus_D0_minus_A0_ID"] = dict(n=len(both), A0=mac(oa, both), D0=mac(ob, both), diff=mac(ob, both) - mac(oa, both), ci_item_boot=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
    res["opus_per_class_A0_vs_D0"] = {c: dict(n=len(k), A0=sum(oa[i] == c for i in k), D0=sum(ob[i] == c for i in k))
                                      for c in sorted({I[i]["label"] for i in both}) for k in [[i for i in both if I[i]["label"] == c]]}
    gate = [i for i in both if I[i]["label"] == "gate(cyclic,deceiver)"]
    res["opus_gate_answers_A0"] = {a: sum(str(oa[i]) == a for i in gate) for a in sorted({str(oa[i]) for i in gate})}
    res["opus_gate_answers_D0"] = {a: sum(str(ob[i]) == a for i in gate) for a in sorted({str(ob[i]) for i in gate})}
json.dump(res, open(os.path.join(R, "frontier_recompute.json"), "w"), indent=1); print(json.dumps(res, indent=1))
