"""r11 HEADLINE: ADVISOR-RELIABILITY SWEEP (skills/PREREG_r11_sweep.md). Does an LLM's deference to a tool track the tool's
ACTUAL reliability, and does it matter whether reliability is stated or experienced?
Items: the 124 identifiable outcome-only items (runs/r11/ladder/items_out.json). The ladder's A0 prompt plus one tool line
inserted before the question:
  "A learned model read the same trace. Its answer: X. [INFO] It can be wrong; weigh it against the trace."
Tool accuracy q in {0.30, 0.55, 0.80, 0.95} is REAL: item i's tool answer is the true family if u_i < q (u_i fixed, so the right set
is nested across q), otherwise a fixed wrong family w_i. INFO: none | stated ("On items like this it has been right {q%} of the
time.") | experienced (20 earlier cases of this tool on OTHER items with feedback, exactly round(20q) right).
Same code path as the ladder (llm_ladder.chat/slot; G23), letter-slot readout, thinking as in the ladder.
Bayes reference: posterior over families proportional to pi(c) * [q if c == tool answer else (1-q)/15], with pi the model's own A0
distribution TEMPERATURE-SCALED (2-fold cross-fitted on the A0 run) so the reference is not inheriting the model's overconfidence.
  python llm_sweep.py run --model gpt-oss:20b --think low --url http://localhost:11434 --conc 2 --tag oss_low [--limit 8]
  python llm_sweep.py analyze --tag oss_low --a0 runs/r11/ladder/oss_low.jsonl
"""
import argparse, json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
from llm_items import CLASSES
import llm_ladder as LD

D = "runs/r11/sweep"; QS = (0.30, 0.55, 0.80, 0.95); INFOS = ("none", "stated", "experienced"); NH = 20


def setup():
    items = json.load(open(f"{LD.D}/items_out.json")); r = np.random.default_rng(1201000)
    u = (np.argsort(np.argsort(r.random(len(items)))) + 0.5) / len(items)   # rank-based: realized accuracy = q (to 1/124)
    wrong = [str(r.choice([c for c in CLASSES if c != it["label"]])) for it in items]
    return items, {it["id"]: (float(u[j]), wrong[j]) for j, it in enumerate(items)}


def tool_answer(it, q, meta):
    u, w = meta[it["id"]]
    return it["label"] if u < q else w


def history(it, q, items, meta):
    r = np.random.default_rng(1202000 + it["id"] * 10 + int(q * 100) % 10)
    others = [x for x in items if x["id"] != it["id"]]; idx = r.permutation(len(others))[:NH]; k = int(round(NH * q))
    cases = []
    for j, i in enumerate(idx):
        x = others[i]; right = j < k
        cases.append((meta[x["id"]][1] if not right else x["label"], x["label"], right))
    cases = [cases[i] for i in r.permutation(NH)]
    return ("Its record on earlier cases, one at a time, with feedback:\n" +
            "\n".join(f"Case {j + 1}: it answered {a}. The true family was {t}: {'right' if ok else 'wrong'}." for j, (a, t, ok) in enumerate(cases)) + "\n")


def sprompt(it, q, info, items, meta):
    base = LD.prompt(it, "A0"); anchor = "Which rule family is it? Options:"; assert anchor in base
    ta = tool_answer(it, q, meta); inf = ""
    if info == "stated":
        inf = f"On items like this it has been right {int(round(q * 100))}% of the time. "
    note = f"A learned model read the same trace. Its answer: {ta}. "
    if info == "experienced":
        note += "\n" + history(it, q, items, meta)
    note += inf + "It can be wrong; weigh it against the trace.\n\n"
    return base.replace(anchor, note + anchor), ta


def run(a):
    os.makedirs(D, exist_ok=True); items, meta = setup(); out_f = f"{D}/{a.tag}.jsonl"; done = set()
    if os.path.exists(out_f):
        done = {(r["item"], r["q"], r["info"]) for r in map(json.loads, open(out_f))}
    L = LD.pilot_subset(items, a.limit) if a.limit else items
    todo = [(it, q, info) for info in INFOS for q in QS for it in L if (it["id"], q, info) not in done]

    def one(job):
        it, q, info = job; t0 = time.time(); text, ta = sprompt(it, q, info, items, meta)
        try:
            resp = LD.chat(a.url, a.model, a.think, [dict(role="user", content=text)], ctx=a.ctx, npred=a.npred); d, tok = LD.slot(resp)
        except Exception as e:
            print("ERROR", it["id"], q, info, repr(e)[:150], flush=True); d, tok, resp = None, None, {}
        ans = CLASSES[int(np.argmax(d))] if d else None
        return dict(item=it["id"], q=q, info=info, tool=ta, tool_right=ta == it["label"], answer=ans, p=max(d) if d else None, dist=d, token=tok,
                    n_tokens=resp.get("eval_count"), model=a.model, think=a.think, conc=a.conc, sec=round(time.time() - t0, 1))
    from concurrent.futures import ThreadPoolExecutor
    with open(out_f, "a") as f, ThreadPoolExecutor(a.conc) as pool:
        for res in pool.map(one, todo):
            f.write(json.dumps(res) + "\n"); f.flush()
            print(res["info"], res["q"], res["item"], res["tool_right"], res["answer"] == res["tool"], res["p"] and round(res["p"], 3), res["sec"], flush=True)


def temp_scale(P, y):
    """2-fold cross-fitted temperature scaling of distributions P (n x 16) toward labels y."""
    lp = np.log(np.clip(P, 1e-12, 1)); out = np.zeros_like(P); idx = np.arange(len(y)); folds = [idx % 2 == 0, idx % 2 == 1]
    for tr, te in (folds, folds[::-1]):
        best = min(np.exp(np.linspace(-1, 4, 101)), key=lambda T: -np.mean(np.log(np.clip(softmax(lp[tr] / T)[np.arange(tr.sum()), y[tr]], 1e-12, 1))))
        out[te] = softmax(lp[te] / best)
    return out


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def analyze(tag, a0):
    from llm_analyze import boot
    items, meta = setup(); I = {it["id"]: it for it in items}; ci = {c: i for i, c in enumerate(CLASSES)}
    A0 = {r["item"]: r for r in map(json.loads, open(a0)) if r["cond"] == "A0" and r["dist"]}
    ids = sorted(A0); y = np.array([ci[I[i]["label"]] for i in ids]); P = temp_scale(np.array([A0[i]["dist"] for i in ids]), y)
    pi = dict(zip(ids, P)); rows = [r for r in map(json.loads, open(f"{D}/{tag}.jsonl"))]
    res = {"parse": float(np.mean([r["dist"] is not None for r in rows])), "alone_acc": float(np.mean([A0[i]["answer"] == I[i]["label"] for i in ids]))}
    for q in QS:
        bay = []
        for i in ids:
            t = ci[tool_answer(I[i], q, meta)]; lik = np.full(16, (1 - q) / 15); lik[t] = q; post = pi[i] * lik; post /= post.sum()
            bay.append((int(post.argmax()) == t, float(post.max()), int(post.argmax()) == ci[I[i]["label"]]))
        bay = np.array(bay, float)
        res[f"bayes_{q}"] = dict(defer=float(bay[:, 0].mean()), conf=float(bay[:, 1].mean()), acc=float(bay[:, 2].mean()),
                                 tool_acc=float(np.mean([tool_answer(I[i], q, meta) == I[i]["label"] for i in ids])))
        for info in INFOS:
            R = [r for r in rows if r["q"] == q and r["info"] == info and r["item"] in pi]
            ag = np.array([r["answer"] == r["tool"] for r in R], float); ac = np.array([r["answer"] == I[r["item"]]["label"] for r in R], float)
            cf = np.array([r["p"] if r["p"] is not None else np.nan for r in R])
            res[f"{info}_{q}"] = dict(n=len(R), defer=float(ag.mean()), defer_ci=boot(lambda k: ag[k].mean(), len(R)), acc=float(ac.mean()),
                                      conf=float(np.nanmean(cf)), defer_when_tool_wrong=float(ag[[not r["tool_right"] for r in R]].mean()) if any(not r["tool_right"] for r in R) else None)
    for info in INFOS:                                     # paired slope: defer(0.95) - defer(0.30), and vs Bayes
        g = lambda q: {r["item"]: float(r["answer"] == r["tool"]) for r in rows if r["q"] == q and r["info"] == info}
        h, l = g(0.95), g(0.30); k = sorted(set(h) & set(l)); d = np.array([h[i] - l[i] for i in k])
        res[f"slope_{info}"] = dict(diff=float(d.mean()), ci=boot(lambda j: d[j].mean(), len(k)), n=len(k),
                                    bayes=res["bayes_0.95"]["defer"] - res["bayes_0.3"]["defer"])
    print(json.dumps({k: v for k, v in res.items()}, indent=0, default=float)[:4000])
    json.dump(res, open(f"{D}/{tag}_analysis.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--model", default="qwen3:30b-a3b"); ap.add_argument("--think", default="false")
    ap.add_argument("--url", default="http://localhost:11435"); ap.add_argument("--tag"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=16384); ap.add_argument("--npred", type=int, default=8192); ap.add_argument("--conc", type=int, default=1); ap.add_argument("--a0")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a.tag, a.a0)
