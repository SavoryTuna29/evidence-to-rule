"""r10 item (e) analysis (skills/PREREG_r10_e.md).
  python llm_analyze.py runs/r10/llm/items_pilot.json runs/r10/llm/pilot_30b.jsonl [--pilot]
Per prompt: JSON parse rate, family accuracy, held-out sign accuracy, Brier, ECE, AUROC2 (item bootstrap), DK slope
(overconfidence vs reference-solver difficulty), ID vs OOD, apophenia on noise probes, distinct p_correct values.
"""
import json, re, sys
import numpy as np

CHANCE = 1 / 16


def parse(raw):
    if raw is None:
        return None
    try:
        d = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:
            return None
    try:
        fam = str(d["family"]).strip().lower().replace(" ", ""); p = float(d["p_correct"])
        p = p / 100 if p > 1 else p
        s = [str(x).strip() for x in d.get("heldout_signs", [])]
        return dict(family=fam, p=min(max(p, 0.0), 1.0), signs=s)
    except Exception:
        return None


def auroc(conf, corr):
    conf, corr = np.asarray(conf, float), np.asarray(corr, bool)
    if corr.all() or (~corr).all():
        return np.nan
    pos, neg = conf[corr], conf[~corr]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def ece(conf, corr, nb=10):
    conf, corr = np.asarray(conf), np.asarray(corr, float); b = np.minimum((conf * nb).astype(int), nb - 1)
    return float(sum(abs(conf[b == i].mean() - corr[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))


def boot(fn, n, B=2000, seed=0):
    r = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = r.integers(0, n, n); x = fn(i)
        if x == x:
            v.append(x)
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if v else [np.nan, np.nan]


def dk_slope(conf, corr, diff, idx=None):
    idx = np.arange(len(conf)) if idx is None else idx
    c, k, d = np.asarray(conf)[idx], np.asarray(corr, float)[idx], np.asarray(diff)[idx]
    q = np.quantile(d, [0.25, 0.5, 0.75]); bins = np.digitize(d, q)
    xs, ys = [], []
    for b in range(4):
        m = bins == b
        if m.sum() >= 3:
            xs.append(d[m].mean()); ys.append(c[m].mean() - k[m].mean())
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else np.nan


def main():
    items = {it["id"]: it for it in json.load(open(sys.argv[1]))}; rows = [json.loads(l) for l in open(sys.argv[2])]
    out = {}
    for k in sorted({r["prompt"] for r in rows}):
        R = [r for r in rows if r["prompt"] == k]; P = [(items[r["item"]], parse(r["raw"]), r) for r in R]
        n_calls = len(R); parse_rate = float(np.mean([p is not None for _, p, _ in P]))
        multi = max(r.get("sample", 0) for r in R) > 0
        if multi:          # sample consistency: modal family, confidence = its share of the item's samples
            from collections import Counter
            by = {}
            for it, p, r in P:
                by.setdefault(it["id"], (it, []))[1].append(p)
            ok, vconf = [], []
            for iid, (it, ps) in by.items():
                good = [p for p in ps if p is not None]
                if not good:
                    continue
                fam, cnt = Counter(p["family"] for p in good).most_common(1)[0]
                sg = [Counter(p["signs"][j] for p in good if len(p["signs"]) > j).most_common(1)[0][0] if any(len(p["signs"]) > j for p in good) else "?" for j in range(10)]
                ok.append((it, dict(family=fam, p=cnt / len(ps), signs=sg))); vconf.append(float(np.mean([p["p"] for p in good if p["family"] == fam])))
        else:
            ok = [(it, p) for it, p, r in P if p is not None]; vconf = [p["p"] for it, p in ok]
        conf = np.array([p["p"] for it, p in ok]); corr = np.array([p["family"] == it["label"].lower() for it, p in ok])
        vconf = np.array(vconf)
        diff = np.array([it["solver_entropy"] for it, p in ok]); cat = np.array([it["category"] for it, p in ok])
        sacc = [np.mean([a == b for a, b in zip(p["signs"][:10], it["heldout_signs"])]) if len(p["signs"]) >= 10 else np.nan for it, p in ok]
        n = len(ok); res = dict(n=n, n_calls=n_calls, parse_rate=parse_rate, confidence="consistency" if multi else "verbal",
                                verbal_auroc2=auroc(vconf, corr), verbal_brier=float(((vconf - corr) ** 2).mean()), verbal_mean=float(vconf.mean()), acc=float(corr.mean()), acc_ci=boot(lambda i: corr[i].mean(), n),
                                sign_acc=float(np.nanmean(sacc)), brier=float(((conf - corr) ** 2).mean()), ece=ece(conf, corr),
                                mean_conf=float(conf.mean()), auroc2=auroc(conf, corr), auroc2_ci=boot(lambda i: auroc(conf[i], corr[i]), n),
                                dk_slope=dk_slope(conf, corr, diff), dk_slope_ci=boot(lambda i: dk_slope(conf, corr, diff, i), n),
                                distinct_p=int(len(set(np.round(conf, 3)))), sec_mean=float(np.nanmean([r["sec"] or np.nan for _, _, r in P])))
        for c in ("ID", "held_family", "held_combo", "noise_probe"):
            m = cat == c
            if m.any():
                res[c] = dict(n=int(m.sum()), acc=float(corr[m].mean()), mean_conf=float(conf[m].mean()), overconf=float(conf[m].mean() - corr[m].mean()))
        ood = (cat == "held_family") | (cat == "held_combo")
        if ood.any() and (cat == "ID").any():
            res["auroc2_ID"] = auroc(conf[cat == "ID"], corr[cat == "ID"]); res["auroc2_OOD"] = auroc(conf[ood], corr[ood])
        nz = cat == "noise_probe"
        if nz.any():
            fams = np.array([p["family"] for it, p in ok])
            res["apophenia"] = float(((fams[nz] != "noise") & (conf[nz] >= 0.7)).mean())
        res["solver_acc_same_items"] = float(np.mean([it["solver_correct"] for it, p in ok]))
        if "--pilot" in sys.argv:
            res["gate"] = dict(parse_ok=res["parse_rate"] >= 0.95, acc_ok=res["acc"] > CHANCE + 0.05, conf_ok=res["distinct_p"] > 2)
        out[f"prompt{k}"] = res
        print(f"prompt {k}:", json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in res.items()}), flush=True)
    json.dump(out, open(sys.argv[2].replace(".jsonl", "_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
