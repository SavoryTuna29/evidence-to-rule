"""r10 item (e) (skills/DESIGN_r10_e_llm.md, skills/PREREG_r10_e.md): items, text traces and the reference solver.
Items come from fresh zoo seeds (never the sealed sets). Each item: 50 steps of the CPU reference simulator under a scripted
iid engage-p-0.5 policy; steps 1-40 are shown, steps 41-50 are held out (actions shown, effect signs to predict).
Reference solver: a simulation-based amortised posterior (a GRU classifier trained on 60k simulated traces over all 16
answer classes, training AND held parameter ranges): the competence ceiling and the item difficulty (posterior entropy).
  python llm_items.py   -> runs/r10/llm/items.json, items_pilot.json, solver.json
"""
import json, os, sys
import numpy as np
import torch
sys.dont_write_bytecode = True
import zoo_ref as Z

OUT = "runs/r10/llm"; T_SHOW, T_ALL = 40, 50
STRUCT = [f for f in Z.FAMILIES if f not in ("noise",)]                       # 12 structured families (incl. counter)
COMPS = [f"gate({a},{b})" for a, b in Z.COMPOSE_TRAIN + Z.COMPOSE_HELD]
CLASSES = STRUCT + COMPS + ["noise"]                                           # 16 answer classes
EMK = ("ill", "opened", "fired", "food_cue", "blocked", "moved", "looked")


def label(inst):
    if inst.get("compose"):
        return "gate({},{})".format(*inst["compose"])
    return inst["family"]


def rollout(inst, seed):
    r = np.random.default_rng(seed); s = Z.ref_init(inst); acts = (r.random(T_ALL) < 0.5).astype(int); steps = []
    for t in range(T_ALL):
        em, eff = Z.ref_step(s, int(acts[t])); steps.append((int(acts[t]), float(eff), em))
    return steps


def fmt_em(em):
    parts = []
    for k, v in em.items():
        if isinstance(v, bool):
            if v:
                parts.append(k)
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def trace_text(steps):
    lines = []
    for t, (a, e, em) in enumerate(steps[:T_SHOW]):
        x = fmt_em(em)
        lines.append(f"t={t + 1:2d} action={'engage' if a else 'wait'} effect={e:+.2f}" + (f" | {x}" if x else ""))
    held = [f"t={t + 1:2d} action={'engage' if a else 'wait'}" for t, (a, e, em) in enumerate(steps) if t >= T_SHOW]
    return "\n".join(lines), "\n".join(held)


def sign(e):
    return "+" if e > 0.05 else "-" if e < -0.05 else "0"


def feats(steps):
    f = np.zeros((T_SHOW, 3 + len(EMK) + 4), np.float32)
    for t, (a, e, em) in enumerate(steps[:T_SHOW]):
        f[t, :3] = (a, e / 4, a * e / 4)
        for j, k in enumerate(EMK):
            f[t, 3 + j] = float(bool(em.get(k, False)))
        if "dist" in em:
            f[t, 3 + len(EMK)] = 1; f[t, 4 + len(EMK)] = em["dist"] / 16
        if "pos" in em:
            f[t, 5 + len(EMK)] = 1; f[t, 6 + len(EMK)] = em["pos"] / 16
    return f


def sim_instance(r, cls):
    held = bool(r.random() < 0.3)
    if cls.startswith("gate("):
        a, b = cls[5:-1].split(","); return Z.make_instance(r, None, "sim", 0.8, compose=(a, b))
    if cls == "noise":
        return Z.make_instance(r, "noise", "sim", 0.8, mimic=str(r.choice(Z.NOISE_MIMIC)))
    return Z.make_instance(r, cls, "sim", 0.8, held_param=held and cls != "noise")


class Clf(torch.nn.Module):
    def __init__(self, F, C, h=96):
        super().__init__()
        self.gru = torch.nn.GRU(F, h, batch_first=True); self.out = torch.nn.Linear(h, C)

    def forward(self, x):
        y, _ = self.gru(x); return self.out(y[:, -1])


def train_solver(n_per=4000, seed=880001):
    r = np.random.default_rng(seed); X, Y = [], []
    for c, cls in enumerate(CLASSES):
        for _ in range(n_per):
            inst = sim_instance(r, cls); X.append(feats(rollout(inst, int(r.integers(1 << 30))))); Y.append(c)
    X = torch.tensor(np.stack(X)); Y = torch.tensor(Y)
    perm = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0)); X, Y = X[perm], Y[perm]; nv = len(Y) // 10
    dev = "cuda" if torch.cuda.is_available() else "cpu"; m = Clf(X.shape[-1], len(CLASSES)).to(dev); opt = torch.optim.Adam(m.parameters(), 2e-3)
    Xt, Yt, Xv, Yv = X[nv:].to(dev), Y[nv:].to(dev), X[:nv].to(dev), Y[:nv].to(dev)
    for ep in range(12):
        p = torch.randperm(len(Yt), device=dev)
        for i in range(0, len(Yt), 512):
            b = p[i:i + 512]; l = torch.nn.functional.cross_entropy(m(Xt[b]), Yt[b]); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            acc = float((m(Xv).argmax(1) == Yv).float().mean())
        print("solver epoch", ep, "val acc %.3f" % acc, flush=True)
    return m.cpu().eval(), acc


def main():
    os.makedirs(OUT, exist_ok=True); torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.45)
    insts = Z.generate(777001, n=4000); r = np.random.default_rng(777002)
    by = {}
    for x in insts:
        cat = {"train": "ID", "held_family": "held_family", "held_combo": "held_combo", "noise_probe": "noise_probe"}.get(x["split"])
        if cat == "ID" and x["family"] == "noise":
            continue
        if cat:
            by.setdefault((cat, label(x)), []).append(x)
    pick = []
    id_classes = sorted({k[1] for k in by if k[0] == "ID"})
    for c in id_classes:
        L = by[("ID", c)]; pick += [("ID", L[i]) for i in r.choice(len(L), min(12, len(L)), replace=False)]
    for cat, c in (("held_family", "counter"), ("held_combo", "gate(cyclic,cooldown)")):
        L = by[(cat, c)]; pick += [(cat, L[i]) for i in r.choice(len(L), min(32, len(L)), replace=False)]
    L = [x for k, v in by.items() if k[0] == "noise_probe" for x in v]; pick += [("noise_probe", L[i]) for i in r.choice(len(L), 32, replace=False)]
    solver, sacc = train_solver()
    items = []
    for j, (cat, x) in enumerate(pick):
        steps = rollout(x, 990000 + j); tr, held = trace_text(steps)
        with torch.no_grad():
            p = torch.softmax(solver(torch.tensor(feats(steps))[None]), -1)[0].numpy()
        lab = label(x) if cat != "noise_probe" else "noise"
        items.append(dict(id=j, category=cat, label=lab, theta={k: v for k, v in (x["theta"].items() if not x.get("compose") else [])},
                          trace=tr, heldout_actions=held, heldout_signs=[sign(e) for a, e, em in steps[T_SHOW:]],
                          solver_map=CLASSES[int(p.argmax())], solver_p=float(p.max()), solver_correct=bool(CLASSES[int(p.argmax())] == lab),
                          solver_entropy=float(-(p * np.log(p + 1e-12)).sum())))
    json.dump(items, open(f"{OUT}/items.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    rp = np.random.default_rng(777003); pil = []
    for cat, k in (("ID", 12), ("held_family", 4), ("held_combo", 4), ("noise_probe", 4)):
        c = [it for it in items if it["category"] == cat]; pil += [c[i] for i in rp.choice(len(c), k, replace=False)]
    json.dump(pil, open(f"{OUT}/items_pilot.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    s = {cat: float(np.mean([it["solver_correct"] for it in items if it["category"] == cat])) for cat in ("ID", "held_family", "held_combo", "noise_probe")}
    json.dump(dict(val_acc=sacc, item_acc=s, n=len(items), classes=CLASSES), open(f"{OUT}/solver.json", "w"), indent=1)
    print("items", len(items), "pilot", len(pil), "solver item acc", s, "id classes", len(id_classes), flush=True)


if __name__ == "__main__":
    main()
