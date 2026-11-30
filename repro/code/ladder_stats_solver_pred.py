"""r11 check (lead): STATS SUFFICIENCY. Can a solver given ONLY the statistics block of condition S (not the trace) identify the family?
Features = the numbers printed by llm_ladder.stats_text, as a vector (same quantities, same binning: engage/wait counts, the top-3 engage
effect values with counts, nonzero-wait count, the 3x3 sign-transition table, outcome by run position 1..6+, by engages in the previous 5
steps, by gap since the previous engage, the best-3 (variance share, period) pairs, lag-1..3 autocorrelation). Trained on fresh outcome-only
simulations (as llm_items_e2.train: seed 880101, 2000 per class, 40 steps), MLP, CPU. Scored on the 124 OUT items: macro identifiable accuracy.
  python ladder_stats_solver.py -> runs/r11/ladder/stats_solver.json"""
import json, sys
import numpy as np
import torch
sys.dont_write_bytecode = True
torch.set_num_threads(2)
from llm_items import CLASSES, sim_instance
import llm_items_e2 as L2
from llm_ladder import macro, strat_boot

SG = "+-0"


def feats(trace):
    rows = [(int("action=engage" in l), float(l.split("effect=")[1].split()[0])) for l in trace.splitlines()]
    a = np.array([x[0] for x in rows]); e = np.array([x[1] for x in rows]); T = len(rows); eng = np.where(a == 1)[0]
    sg = lambda v: "+" if v > 0.05 else "-" if v < -0.05 else "0"; f = [len(eng) / T, (T - len(eng)) / T]
    vals = {}
    for i in eng:
        vals[round(e[i], 2)] = vals.get(round(e[i], 2), 0) + 1
    top = sorted(vals.items(), key=lambda kv: -kv[1])[:3] + [(0.0, 0)] * 3
    for v, c in top[:3]:
        f += [v / 4, c / T]
    f.append(float(((a == 0) & (np.abs(e) > 0.05)).sum()) / T)
    s = [sg(e[i]) for i in eng]; tr = np.zeros((3, 3))
    for x, y in zip(s[:-1], s[1:]):
        tr[SG.index(x), SG.index(y)] += 1
    f += list(tr.ravel() / T)
    run = np.zeros((6, 3)); k = 0
    for t in range(T):
        k = k + 1 if a[t] else 0
        if a[t]:
            run[min(k, 6) - 1, SG.index(sg(e[t]))] += 1
    rec = np.zeros((6, 3))
    for t in eng:
        rec[int(a[max(0, t - 5):t].sum()), SG.index(sg(e[t]))] += 1
    gap = np.zeros((6, 3)); last = -99
    for t in range(T):
        if a[t]:
            gap[(min(t - last, 6) if last >= 0 else 6) - 1, SG.index(sg(e[t]))] += 1; last = t
    f += list(run.ravel() / T) + list(rec.ravel() / T) + list(gap.ravel() / T)
    neg = np.array([1.0 if e[i] < -0.05 else 0.0 for i in eng]); per = [0.0] * 6; ac = [0.0] * 3
    if len(eng) >= 6 and neg.std() > 0:
        sc = []
        for p in range(2, 13):
            ph = eng % p; m = np.array([neg[ph == j].mean() if (ph == j).any() else 0 for j in range(p)])
            sc.append((float(((m[ph] - neg.mean()) ** 2).mean() / neg.var()), p))
        sc.sort(reverse=True); per = [x for v, p in sc[:3] for x in (v, p / 12)]
        ac = [float(np.corrcoef(neg[:-k], neg[k:])[0, 1]) if len(neg) > k + 2 and neg[:-k].std() > 0 and neg[k:].std() > 0 else 0.0 for k in range(1, 4)]
    return np.array(f + per + ac, np.float32)


def main():
    r = np.random.default_rng(880101); X, Y = [], []
    for c, cls in enumerate(CLASSES):
        for _ in range(2000):
            st = L2.rollout(sim_instance(r, cls), int(r.integers(1 << 30)), 50); tr, _, _ = L2.text(st, 40, signals=False); X.append(feats(tr)); Y.append(c)
    X = torch.tensor(np.stack(X)); Y = torch.tensor(Y); mu, sd = X.mean(0), X.std(0) + 1e-6; X = (X - mu) / sd
    perm = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0)); X, Y = X[perm], Y[perm]; nv = len(Y) // 10
    torch.manual_seed(0); m = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 16))
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(40):
        p = torch.randperm(len(Y) - nv) + nv
        for i in range(0, len(p), 512):
            b = p[i:i + 512]; l = torch.nn.functional.cross_entropy(m(X[b]), Y[b]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        pv = m(X[:nv]).argmax(1)
    per = {c: float((pv[Y[:nv] == i] == i).float().mean()) for i, c in enumerate(CLASSES)}
    items = json.load(open("runs/r11/ladder/items_out.json"))
    with torch.no_grad():
        pi = m((torch.tensor(np.stack([feats(it["trace"]) for it in items])) - mu) / sd).argmax(1).numpy()
    lab = np.array([it["label"] for it in items]); ans = np.array([CLASSES[i] for i in pi]); cls = sorted(set(lab))
    res = dict(val_acc=float((pv == Y[:nv]).float().mean()), val_per_class=per, items_macro=macro(lab, ans, cls),
               items_macro_ci=strat_boot(lambda i: macro(lab[i], ans[i], cls), lab), items_per_class={c: round(float(np.mean(ans[lab == c] == c)), 2) for c in cls},
               full_outcome_solver_items_macro=float(np.mean([np.mean([it["solver_correct"] for it in items if it["label"] == c]) for c in cls])))
    print(json.dumps({k: res[k] for k in ("items_macro",)})); json.dump({str(it["id"]): a for it, a in zip(items, ans)}, open("runs/r11/ladder/stats_solver_predictions.json", "w"), indent=0)


if __name__ == "__main__":
    main()
