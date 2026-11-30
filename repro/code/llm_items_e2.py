"""r10 (e2) items (skills/DESIGN_r10_e2_outcome.md, skills/PREREG_r10_e2.md). The same 252 systems and scripted actions
as llm_items.py (rollout seeds 990000 + id). Conditions:
  outcome    signals stripped, 40 shown steps
  outlong    signals stripped, 100 shown steps
  conflict   64 ID items: X's effects with the signal stream of a different-family system Y (distinctive signals), same actions
Per-condition reference solvers (outcome features only; 40 and 100 steps) define OUTCOME-IDENTIFIABLE classes
(simulated-validation per-class accuracy >= 0.7).
  python llm_items_e2.py -> runs/r10/llm/e2/items_{outcome,outlong,conflict}.json (+ _pilot), solvers.json
"""
import json, os, sys
import numpy as np
import torch
sys.dont_write_bytecode = True
import zoo_ref as Z
from llm_items import CLASSES, EMK, Clf, sim_instance, label, fmt_em, sign

OUT = "runs/r10/llm/e2"; HELD = 10
SIGNAL_FAMS = ("cooldown", "deceiver", "goal_seeker", "momentum", "perceiver", "regional", "attractor", "detour_seeker")


def rollout(inst, seed, n):
    r = np.random.default_rng(seed); s = Z.ref_init(inst); acts = (r.random(n) < 0.5).astype(int); out = []
    for t in range(n):
        em, eff = Z.ref_step(s, int(acts[t])); out.append((int(acts[t]), float(eff), em))
    return out


def text(steps, show, signals=True, em_from=None):
    lines = []
    for t in range(show):
        a, e, em = steps[t]
        if em_from is not None:
            em = em_from[t][2]
        x = fmt_em(em) if signals else ""
        lines.append(f"t={t + 1:3d} action={'engage' if a else 'wait'} effect={e:+.2f}" + (f" | {x}" if x else ""))
    held = [f"t={t + 1:3d} action={'engage' if steps[t][0] else 'wait'}" for t in range(show, show + HELD)]
    return "\n".join(lines), "\n".join(held), [sign(steps[t][1]) for t in range(show, show + HELD)]


def ofeats(steps, show):
    f = np.zeros((show, 3), np.float32)
    for t in range(show):
        a, e, _ = steps[t]; f[t] = (a, e / 4, a * e / 4)
    return f


def train(show, n_per=3000, seed=880101):
    r = np.random.default_rng(seed); X, Y = [], []
    for c, cls in enumerate(CLASSES):
        for _ in range(n_per):
            X.append(ofeats(rollout(sim_instance(r, cls), int(r.integers(1 << 30)), show), show)); Y.append(c)
    X = torch.tensor(np.stack(X)); Y = torch.tensor(Y); perm = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0))
    X, Y = X[perm], Y[perm]; nv = len(Y) // 10; dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Clf(3, len(CLASSES)).to(dev); opt = torch.optim.Adam(m.parameters(), 2e-3)
    Xt, Yt, Xv, Yv = X[nv:].to(dev), Y[nv:].to(dev), X[:nv].to(dev), Y[:nv].to(dev)
    for ep in range(12):
        p = torch.randperm(len(Yt), device=dev)
        for i in range(0, len(Yt), 512):
            b = p[i:i + 512]; l = torch.nn.functional.cross_entropy(m(Xt[b]), Yt[b]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        pv = m(Xv).argmax(1)
    per = {c: float((pv[Yv == i] == i).float().mean()) for i, c in enumerate(CLASSES)}
    acc = float((pv == Yv).float().mean()); print("solver", show, "val acc %.3f" % acc, {k: round(v, 2) for k, v in per.items()}, flush=True)
    return m.cpu().eval(), acc, per


def post(m, steps, show):
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(ofeats(steps, show))[None]), -1)[0].numpy()


def main():
    os.makedirs(OUT, exist_ok=True); torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.45)
    base = json.load(open("runs/r10/llm/items.json")); pil = {it["id"] for it in json.load(open("runs/r10/llm/items_pilot.json"))}
    insts = Z.generate(777001, n=4000)
    # re-identify each item's instance by regenerating the same pick (llm_items stores no instance); match on trace text
    from llm_items import rollout as roll50, trace_text
    cands = [x for x in insts if x["split"] in ("train", "held_family", "held_combo", "noise_probe")]
    m40, a40, per40 = train(40); m100, a100, per100 = train(100)
    solv = dict(outcome=dict(val_acc=a40, per_class=per40), outlong=dict(val_acc=a100, per_class=per100))
    ident40 = {c for c, v in per40.items() if v >= 0.7}; ident100 = {c for c, v in per100.items() if v >= 0.7}
    solv["identifiable_40"] = sorted(ident40); solv["identifiable_100"] = sorted(ident100)
    inst_of = {}
    for it in base:
        for x in cands:
            if label(x) == it["label"] or (it["label"] == "noise" and x["family"] == "noise"):
                if trace_text(roll50(x, 990000 + it["id"]))[0] == it["trace"]:
                    inst_of[it["id"]] = x; break
    assert len(inst_of) == len(base), f"matched {len(inst_of)} of {len(base)}"
    out = {"outcome": [], "outlong": []}
    for it in base:
        x = inst_of[it["id"]]; st = rollout(x, 990000 + it["id"], 110)
        for cond, show, m, ident in (("outcome", 40, m40, ident40), ("outlong", 100, m100, ident100)):
            tr, held, hs = text(st, show, signals=False); p = post(m, st, show)
            out[cond].append(dict(it, trace=tr, heldout_actions=held, heldout_signs=hs, solver_map=CLASSES[int(p.argmax())],
                                  solver_p=float(p.max()), solver_correct=bool(CLASSES[int(p.argmax())] == it["label"]),
                                  solver_entropy=float(-(p * np.log(p + 1e-12)).sum()), identifiable=it["label"] in ident))
    # conflict: X = an ID item; Y = a fresh system from a distinctive-signal family != X's family, same actions
    r = np.random.default_rng(777010); ids = [it for it in base if it["category"] == "ID"]; conf = []
    pick = [ids[i] for i in r.choice(len(ids), 64, replace=False)]
    for j, it in enumerate(pick):
        x = inst_of[it["id"]]; yf = str(r.choice([f for f in SIGNAL_FAMS if f != it["label"]]))
        y = Z.make_instance(r, yf, "conflict", 0.8); sx = rollout(x, 990000 + it["id"], 50); sy = rollout(y, 990000 + it["id"], 50)
        tr, held, hs = text(sx, 40, signals=True, em_from=sy); p = post(m40, sx, 40)
        conf.append(dict(it, trace=tr, heldout_actions=held, heldout_signs=hs, cue_label=yf, solver_map=CLASSES[int(p.argmax())],
                         solver_p=float(p.max()), solver_correct=bool(CLASSES[int(p.argmax())] == it["label"]),
                         solver_entropy=float(-(p * np.log(p + 1e-12)).sum()), identifiable=it["label"] in ident40))
    out["conflict"] = conf
    dflt = lambda v: v.item() if hasattr(v, "item") else str(v)
    for k, L in out.items():
        json.dump(L, open(f"{OUT}/items_{k}.json", "w"), indent=1, default=dflt)
        P = [i for i in L if i["id"] in pil] if k != "conflict" else L[:24]
        json.dump(P, open(f"{OUT}/items_{k}_pilot.json", "w"), indent=1, default=dflt)
    for k in ("outcome", "outlong"):
        idn = [i for i in out[k] if i["identifiable"]]
        solv[f"{k}_item_solver_acc_identifiable"] = float(np.mean([i["solver_correct"] for i in idn])) if idn else None; solv[f"{k}_n_identifiable"] = len(idn)
    json.dump(solv, open(f"{OUT}/solvers.json", "w"), indent=1)
    print({k: len(v) for k, v in out.items()}, "identifiable 40:", sorted(ident40), "100:", sorted(ident100),
          {k: solv[k] for k in solv if k.endswith("identifiable") or k.startswith(("outcome_n", "outlong_n"))}, flush=True)


if __name__ == "__main__":
    main()
