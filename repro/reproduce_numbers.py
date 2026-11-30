"""Re-derive every number reported in paper.md from this folder alone (items/, results/per_item/, code/). Prints them section by section.
  python reproduce_numbers.py            (numpy only; deterministic: every resampling step is seeded)
Conventions (as in the paper):
- macro accuracy over identifiable classes; the noise class is excluded unless a line says "with noise" (E-47, §5.1);
- open models on 92 items: class-stratified bootstrap CIs (2000, seed 0);
- frontier on the 60 ID items: item bootstrap and paired permutation with Holm, computed by code/recompute_frontier.py (run here);
- permutation p-values are (exceed + 1) / (B + 1)."""
import collections, contextlib, io, json, os, runpy, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "code"))
from llm_ladder import macro, strat_boot
from llm_analyze import boot
from llm_items import CLASSES
from rubric import targets, uses, errored

R = os.path.join(H, "results"); PI = os.path.join(R, "per_item")
I = {it["id"]: it for it in json.load(open(os.path.join(H, "items", "items_out.json")))}
ALL = sorted(I); NN = [i for i in ALL if I[i]["label"] != "noise"]
load = lambda f: [json.loads(l) for l in open(os.path.join(PI, f)) if l.strip()]
LAD = {t: load(f"ladder_{t}.jsonl") for t in ("oss_low", "oss_med", "q30", "q8")}
D0 = {t: load(f"ladder_{t}_d0.jsonl") for t in ("oss_low", "q30", "q8") if os.path.exists(os.path.join(PI, f"ladder_{t}_d0.jsonl"))}
ans = lambda tag, cond: {r["item"]: r["answer"] for r in (D0[tag] if cond == "D0" else LAD[tag]) if r["cond"] == cond}
lab = lambda ids: np.array([I[i]["label"] for i in ids])
GATE = "gate(cyclic,deceiver)"


def mac(A, ids):
    L = lab(ids); return macro(L, np.array([A.get(i) or "NONE" for i in ids]), sorted(set(L)))


def mac_ci(A, ids):
    ids = [i for i in ids if i in A]; L = lab(ids); a = np.array([A[i] or "NONE" for i in ids]); cls = sorted(set(L))
    return macro(L, a, cls), strat_boot(lambda k: macro(L[k], a[k], cls), L), len(ids)


def paired(A, B, ids):
    ids = [i for i in ids if i in A and i in B]; L = lab(ids); cls = sorted(set(L))
    c1 = np.array([A[i] == I[i]["label"] for i in ids]); c0 = np.array([B[i] == I[i]["label"] for i in ids])
    f = lambda k: float(np.mean([c1[k][L[k] == c].mean() - c0[k][L[k] == c].mean() for c in cls]))
    return f(np.arange(len(ids))), strat_boot(f, L), len(ids)


def perm_p(A, B, ids, g, B_=4000):
    ids = [i for i in ids if i in A and i in B]; d = mac(A, ids) - mac(B, ids); null = []
    for _ in range(B_):
        sw = g.random(len(ids)) < 0.5; a = {i: (B[i] if s else A[i]) for i, s in zip(ids, sw)}; b = {i: (A[i] if s else B[i]) for i, s in zip(ids, sw)}; null.append(mac(a, ids) - mac(b, ids))
    return d, (int(np.sum(np.abs(null) >= abs(d))) + 1) / (B_ + 1), len(ids)


def holm(ps):
    o = sorted(range(len(ps)), key=lambda k: ps[k]); out = [0.0] * len(ps); run = 0
    for r, k in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[k])); out[k] = run
    return out


def show(name, v, ci=None, extra=""):
    print(f"  {name:<66} {v:.3f}" + (f"  [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "") + (f"  {extra}" if extra else ""))


print("== §2 Items, ceilings, baselines")
c = collections.Counter(I[i]["category"] for i in ALL); print(f"  items: {len(ALL)} ({dict(c)}); non-noise items: {len(NN)}, classes: {len(set(lab(NN)))}")
ref = json.load(open(os.path.join(R, "reference_solver.json"))); print("  identifiable classes (val acc >= 0.7):", ref["identifiable_40"])
show("GRU reference solver macro, without noise", mac({i: I[i]["solver_map"] for i in ALL}, NN))
SP = {int(k): v for k, v in json.load(open(os.path.join(PI, "stats_solver_predictions.json"))).items()}
show("statistics-only MLP macro, without noise", mac(SP, NN)); show("statistics-only MLP macro, with noise", mac(SP, ALL))
g_ = [i for i in ALL if I[i]["label"] == GATE]; show("statistics-only MLP accuracy on gate(cyclic,deceiver)", float(np.mean([SP[i] == I[i]["label"] for i in g_])))
show("constant-answer baseline, 92 items (1/6)", 1 / 6); show("constant-answer baseline, 60 ID items (1/5)", 1 / 5)

print("== §4.1 Zero-shot open models (A0), 92 items")
for tag, name in (("oss_low", "gpt-oss 20B low"), ("oss_med", "gpt-oss 20B medium"), ("q30", "Qwen3 30B-A3B"), ("q8", "Qwen3 8B")):
    m, ci, n = mac_ci(ans(tag, "A0"), NN); A = ans(tag, "A0"); a = np.array([A[i] or "NONE" for i in NN]); L = lab(NN); cls = sorted(set(L))
    g = np.random.default_rng(0); sh = np.array([macro(L, a[g.permutation(len(a))], cls) for _ in range(2000)])
    show(f"A0 macro {name} (n={n})", m, ci, extra=f"shuffle mean {sh.mean():.3f}, p = {(np.sum(sh >= m) + 1) / 2001:.4f}")
for tag, cls in (("q8", GATE), ("q30", "counter")):
    A = ans(tag, "A0"); show(f"{tag} share of all 124 A0 answers = {cls}", float(np.mean([A[i] == cls for i in ALL])))
d, ci, _ = paired(ans("oss_med", "A0"), ans("oss_low", "A0"), NN); show("gpt-oss medium - low (A0), paired", d, ci)
for cond in ("P1", "P2"):
    d, ci, _ = paired(ans("oss_low", cond), ans("oss_low", "A0"), NN); show(f"gpt-oss {cond} (permuted letters) - A0", d, ci)
CAL = json.load(open(os.path.join(R, "calib.json")))
for tag in ("oss_low", "q30"):                                   # batch calibration, A0, with noise (as originally run)
    Rw = [r for r in LAD[tag] if r["cond"] == "A0" and r["dist"]]; P = np.array([r["dist"] for r in Rw]); L = lab([r["item"] for r in Rw]); cls = sorted(set(L))
    fold = np.arange(len(Rw)) % 2; Q = np.zeros_like(P)
    for f in (0, 1):
        prior = P[fold != f].mean(0); q = P[fold == f] / np.clip(prior, 1e-9, None); Q[fold == f] = q / q.sum(1, keepdims=True)
    raw = np.array([CLASSES[i] for i in P.argmax(1)]); cal = np.array([CLASSES[i] for i in Q.argmax(1)])
    show(f"batch calibration gain {tag} (A0, with noise)", macro(L, cal, cls) - macro(L, raw, cls), extra=f"calib.json: {CAL[tag]['A0']['diff']:+.3f}")

print("== §4.2 Statistics, code, and the selection control (gpt-oss low unless named)")
for tag, cond in (("oss_low", "S"), ("q30", "S"), ("oss_low", "T"), ("q30", "T"), ("oss_low", "TS")):
    m, ci, n = mac_ci(ans(tag, cond), NN); show(f"{cond} macro {tag}", m, ci)
for cond in ("T", "TS"):
    P = [r for r in LAD["oss_low"] if r["cond"] == cond and r.get("code")]; Pn = [r for r in P if I[r["item"]]["label"] != "noise"]
    t = lambda r: targets(r["code"], I[r["item"]]["label"]); ok = lambda r: r["answer"] == I[r["item"]]["label"]
    show(f"{cond}: programs targeting the true-class statistic, non-noise (n={len(Pn)})", float(np.mean([t(r) for r in Pn])))
    show(f"{cond}: same, all items incl. noise (n={len(P)})", float(np.mean([t(r) for r in P])))
    show(f"{cond}: target AND ran without error, non-noise", float(np.mean([t(r) and not errored(r.get("code_out")) for r in Pn])))
    print(f"  {cond}: programs with a Python error: {sum(errored(r.get('code_out')) for r in P)}/{len(P)} ({np.mean([errored(r.get('code_out')) for r in P]):.2f})")
    show(f"{cond}: accuracy if targeted / if not (all programs)", float(np.mean([ok(r) for r in P if t(r)])), extra=f"/ {np.mean([ok(r) for r in P if not t(r)]):.3f}")
    if cond == "T":
        show("T: programs computing a recent-window statistic (any item)", float(np.mean([uses(r["code"], "window") for r in P])))
rep = load("ladder_oss_low_with_TS_replicates.jsonl"); occ = collections.Counter(); cp = collections.defaultdict(dict)
for r in rep:
    if r["cond"] == "TS":
        k = occ[r["item"]]; occ[r["item"]] += 1; cp[k][r["item"]] = r["answer"]
for k in sorted(cp):
    d, ci, _ = paired(cp[k], ans("oss_low", "T"), NN); show(f"TS replicate {k + 1}: macro {mac(cp[k], [i for i in NN if i in cp[k]]):.3f}; TS - T, paired", d, ci)

print("== §4.3 Worked examples (paired vs A0) and multiplicity")
for tag, cond in (("oss_low", "FM14"), ("q8", "FM14"), ("q30", "F16"), ("q8", "F16b"), ("oss_low", "F16"), ("oss_low", "F16b")):
    m = mac_ci(ans(tag, cond), NN)[0]; d, ci, _ = paired(ans(tag, cond), ans(tag, "A0"), NN); show(f"{tag} {cond}: macro {m:.3f}; minus A0", d, ci)
for cond in ("F4", "F8"):
    show(f"oss_low {cond} macro", mac_ci(ans("oss_low", cond), NN)[0])
fam = [(t, c) for t in ("oss_low", "q30", "q8") for c in sorted({r["cond"] for r in LAD[t]}) if c not in ("A0", "C0", "S", "T", "TS")]
g = np.random.default_rng(5); res = [(t, c) + perm_p(ans(t, c), ans(t, "A0"), NN, g) for t, c in fam]; hp = holm([x[3] for x in res])
print(f"  family of example / prompt-format contrasts vs A0: {len(res)}; smallest Holm p = {min(hp):.2f}")
for (t, c, d, p, n), h in zip(res, hp):
    print(f"    {t:<8} {c:<5} n={n:<3} {d:+.3f}  perm p = {p:.4f}  Holm p = {h:.3f}")
L = [i for i in ALL if i in ans("oss_low", "F16")]; A, B = ans("oss_low", "F16"), ans("oss_low", "A0")
show("oss_low F16 minus A0 WITH noise (artefact, §5.1)", float(np.mean([np.mean([A[i] == c for i in L if I[i]["label"] == c]) - np.mean([B[i] == c for i in L if I[i]["label"] == c]) for c in sorted(set(lab(L)))])))

print("== §4.4 Frontier contrast and §4.7 D0 for Opus (code/recompute_frontier.py; also writes results/frontier_recompute.json)")
with contextlib.redirect_stdout(io.StringIO()):
    runpy.run_path(os.path.join(H, "code", "recompute_frontier.py"), run_name="__main__")
FR = json.load(open(os.path.join(R, "frontier_recompute.json")))
for k, v in FR.items():
    if isinstance(v, dict) and "macro" in v:
        show(f"{k} (n={v['n']}), item bootstrap", v["macro"], v["ci_item_boot"])
    elif isinstance(v, dict) and "p_holm" in v:
        show(f"{k} (n={v['n']})", v["diff"], extra=f"perm p = {v['p_perm']:.4f}, Holm p = {v['p_holm']:.4f}")
    elif isinstance(v, dict) and "auroc" in v:
        show(f"{k} (n={v['n']}{', misses=' + str(v['misses']) if 'misses' in v else ''})", v["auroc"], v["ci"])
    elif isinstance(v, dict) and "ci_item_boot" in v:
        show(f"{k} (n={v['n']})", v["diff"], v["ci_item_boot"], extra=(f"A0 {v['A0']:.3f} -> D0 {v['D0']:.3f}" if "A0" in v else ""))
    elif isinstance(v, float):
        show(k, v)
    else:
        print(f"  {k}: {v}")
CL = load("claude_cli.jsonl"); op = {r["item"]: r for r in CL if r["model"] == "claude-opus-5-5" and r["cond"] == "A0"}
ID = sorted(i for i in op if I[i]["category"] == "ID")
for c in sorted(set(lab(ID))):
    k = [i for i in ID if I[i]["label"] == c]; print(f"  Opus A0 {c:<24} {sum(op[i]['answer'] == c for i in k)}/{len(k)}")
print(f"  Opus A0 unparsed answers (scored wrong): {sum(op[i]['answer'] is None for i in ID)}/{len(ID)} ID items")
if os.path.exists(os.path.join(PI, "claude_cli_d0.jsonl")):
    od = [r for r in load("claude_cli_d0.jsonl") if r["cond"] == "D0"]
    print(f"  Opus D0 rows {len(od)}; unparsed (scored wrong, as in A0): {sum(r['answer'] is None for r in od)}")

import re
rs = [r for r in op.values() if len((r["raw"] or "").strip()) > 5]
print(f"  Opus A0 replies with visible reasoning: {len(rs)}/{len(op)}; of these mentioning 'signal': {sum(bool(re.search('signal', r['raw'], re.I)) for r in rs)}")
print(f"  Opus A0 gate explanations citing signals: {sum(bool(re.search('signal', json.dumps(e), re.I)) for e in load('opus_gate_explanations.jsonl'))}/3")
print(f"  cyclic periods on ID items: {min(I[i]['theta']['P'] for i in ID if I[i]['label'] == 'cyclic')}-{max(I[i]['theta']['P'] for i in ID if I[i]['label'] == 'cyclic')}; "
      f"longer than 40: {sum(I[i]['theta']['P'] > 40 for i in ID if I[i]['label'] == 'cyclic')}/12")
if os.path.exists(os.path.join(PI, "claude_cli_d0.jsonl")):
    od = {r["item"]: r["answer"] for r in load("claude_cli_d0.jsonl")}
    print(f"  Opus 'regional' answers on the 56 D0 items: D0 {sum(a == 'regional' for a in od.values())}, A0 {sum(op[i]['answer'] == 'regional' for i in od)}; "
          f"cyclic items answered regional under D0: {sum(od[i] == 'regional' for i in od if I[i]['label'] == 'cyclic')}/12; q8 D0 gate share: {np.mean([ans('q8', 'D0')[i] == GATE for i in ALL]):.2f}")

print("== §4.5 Compositional gate(cyclic,deceiver)")
for tag in ("oss_low", "oss_med", "q30", "q8"):
    A = ans(tag, "A0"); print(f"  A0 {tag:<8} {sum(A[i] == I[i]['label'] for i in g_)}/{len(g_)}" + (f"   D0 {sum(ans(tag, 'D0').get(i) == I[i]['label'] for i in g_)}/{len(g_)}" if tag in D0 else ""))
print(f"  A0 Opus     {sum(op[i]['answer'] == I[i]['label'] for i in g_ if i in op)}/{len([i for i in g_ if i in op])}")

print("== §4.6 Tool trust (without noise; Bayes = temperature-scaled own A0 distribution x tool likelihood)")
import llm_sweep as SW
ci_ = {c: i for i, c in enumerate(CLASSES)}
for tag in ("oss_low", "q30"):
    A0r = {r["item"]: r for r in LAD[tag] if r["cond"] == "A0" and r["dist"]}; ids = sorted(i for i in A0r if I[i]["label"] != "noise")
    y = np.array([ci_[I[i]["label"]] for i in ids]); pi = dict(zip(ids, SW.temp_scale(np.array([A0r[i]["dist"] for i in ids]), y)))
    rows = [r for r in load(f"sweep_{tag}.jsonl") if r["item"] in pi]; tool = {(r["item"], r["q"]): r["tool"] for r in rows}; bc = {}
    for q in SW.QS:
        v = []
        for i in ids:
            lik = np.full(16, (1 - q) / 15); lik[ci_[tool[(i, q)]]] = q; post = pi[i] * lik; v.append(float((post / post.sum()).max()))
        bc[q] = float(np.mean(v))
    show(f"{tag}: Bayes confidence slope (q 0.95 - 0.30)", bc[0.95] - bc[0.3])
    for info in SW.INFOS:
        gq = lambda q: {r["item"]: r["p"] for r in rows if r["q"] == q and r["info"] == info and r["p"] is not None}; h, l = gq(0.95), gq(0.3); k = sorted(set(h) & set(l)); dd = np.array([h[i] - l[i] for i in k])
        R3 = [r for r in rows if r["q"] == 0.3 and r["info"] == info]
        show(f"{tag} {info}: model confidence slope, paired", float(dd.mean()), boot(lambda j: dd[j].mean(), len(k)),
             extra=f"at q=0.3: conf {np.nanmean([r['p'] if r['p'] is not None else np.nan for r in R3]):.3f}, acc {np.mean([r['answer'] == I[r['item']]['label'] for r in R3]):.3f}")

if D0:
    print("== §4.7 Signal-free descriptions (D0) for the open models, 92 items")
    for tag in D0:
        m, ci, n = mac_ci(ans(tag, "D0"), NN); d, dci, _ = paired(ans(tag, "D0"), ans(tag, "A0"), NN)
        show(f"D0 macro {tag} (n={n})", m, ci, extra=f"D0 - A0 {d:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]")
        A, B = ans(tag, "A0"), ans(tag, "D0")
        print("    per class A0 -> D0: " + ", ".join(f"{c} {np.mean([A[i] == c for i in NN if I[i]['label'] == c]):.2f}->{np.mean([B.get(i) == c for i in NN if I[i]['label'] == c]):.2f}" for c in sorted(set(lab(NN)))))
        print(f"    D0 top answers (all 124): {collections.Counter(B.get(i) for i in ALL).most_common(2)}")

print("== §5 Negatives")
nz = [op[i]["answer"] for i in op if I[i]["label"] == "noise"]; print(f"  Opus noise items answered reciprocator: {sum(a == 'reciprocator' for a in nz)}/{len(nz)}")
print(f"  Opus A0 items answered by category: {dict(collections.Counter(I[i]['category'] for i in op))}")
AG = load("agentic_opus.jsonl")
for arm in ("AGF", "AGM", "AGX"):
    X = [r for r in AG if r["arm"] == arm]; print(f"  Opus agentic {arm}: correct {sum(r['answer'] == I[r['item']]['label'] for r in X)}/{len(X)}; items with any code round {sum(r['n_code_rounds'] > 0 for r in X)}/{len(X)}")
AQ = load("agentic_q30.jsonl"); print(f"  Qwen3 30B agentic: programs written {sum(r['n_code_rounds'] for r in AQ)} over {len(AQ)} loops; items per arm {dict(collections.Counter(r['arm'] for r in AQ))}")
cps = collections.defaultdict(list)
for r in rep:
    if r["cond"] in ("F4", "F8", "F16b", "FM14", "TS"):
        cps[(r["cond"], r["item"])].append(r["answer"])
for cond in ("F4", "F8", "F16b", "FM14", "TS"):
    v = [a for (c, _), a in cps.items() if c == cond]; print(f"  concurrency replicates {cond}: all copies agree on {np.mean([len(set(a)) == 1 for a in v]):.2f} of items")
TH = {r["item"]: r["answer"] for r in CL if r["model"] == "claude-opus-5-5" and r["cond"] == "THINK"}
show(f"withdrawn: Opus THINK subset macro WITH noise (n={len(TH)})", mac(TH, sorted(TH))); show("withdrawn: Opus THINK subset macro without noise", mac(TH, [i for i in sorted(TH) if I[i]["label"] != "noise"]))
show("withdrawn: Opus A0 all non-noise items answered (ID + counter)", mac({i: op[i]["answer"] for i in op}, [i for i in sorted(op) if I[i]["label"] != "noise"]))
