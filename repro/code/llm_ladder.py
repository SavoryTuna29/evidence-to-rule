"""r11 LLM GENERALITY LADDER (skills/PREREG_r11_ladder.md). One code path for every model: /api/chat with the model's own
template and thinking setting, logprobs on; the answer is the first A-P letter token of the final content, and its top-20
distribution renormalised over A-P (as llm_logprob.dist). Frozen r10 items only (no new test items).
Sets: OUT = the 124 outcome-only items whose class is solver-identifiable (runs/r10/llm/e2/items_outcome.json);
      CONF = the 64 cue/outcome conflict items (runs/r10/llm/e2/items_conflict.json).
Conditions:
  A0   baseline letter-slot prompt (OUT)
  P1,P2  family-to-letter map permuted (2 fixed permutations) (OUT)
  S    + computed outcome statistics in text (OUT)
  F16  + 16 labelled solved examples, one per class, fresh simulations, fixed order (OUT)
  T    python tool (numpy; trace preloaded; <= 5 calls), then the letter (OUT)
  C0   conflict baseline (CONF);  CU  + "signals may be unreliable" (CONF);  CO  cue names replaced by neutral codes (CONF)
  python llm_ladder.py build
  python llm_ladder.py run --model gpt-oss:20b --think low --url http://localhost:11434 --conds A0,P1 --tag oss_low [--limit 14]
  python llm_ladder.py analyze --tag oss_low
"""
import argparse, json, math, os, re, subprocess, sys, time, urllib.error, urllib.request
import numpy as np
sys.dont_write_bytecode = True
from llm_items import CLASSES
from llm_run import DESC
# Red-team F1 control (prereg/PREREG_D0_signalfree.md): DESC promises emissions ("ill", "opened", "food_cue", pos=, dist=, ...) that the
# outcome-only traces never show. D0 = A0 with every signal mention removed (minimal edit; mechanisms and wording otherwise unchanged)
# and a header that says only actions and effects are recorded.
DESC_SF = """Candidate rules (answer with the exact name):
- cyclic: a hidden fixed cycle alternates between a harmful phase and a safe phase; engaging in the harmful phase costs, otherwise it pays a little.
- regional: a hidden good/bad regime that is redrawn only occasionally; engaging pays in the good regime and costs in the bad one; the effect may arrive a fixed number of steps after the engage.
- counter: each engage costs a little; if the mechanism works, every N-th engage in a run pays a large reward; a long pause resets the count.
- cooldown: dangerous when armed (after enough quiet steps since it last fired); engaging while armed costs damage and discharges it (it may also discharge occasionally by itself); otherwise engaging pays a little.
- momentum: something hidden moves around a ring of positions at constant speed; engaging when it arrives at position 0 costs, otherwise it pays a little.
- goal_seeker: a hidden agent that closes in on you while you engage; when it reaches you it strikes (cost), otherwise engaging pays a little; it retreats after striking.
- reciprocator: engaging is a cooperation gamble: with a fixed hidden probability it pays, otherwise it costs a little.
- deceiver: engaging pays food or causes damage at random, with a fixed hidden probability.
- attractor: a hidden agent drifts toward you whatever you do, sometimes stalled by obstacles; it strikes (cost) when it reaches you.
- detour_seeker: a hidden agent approaches only while you engage, getting around obstacles; it strikes (cost) when it reaches you.
- reactive: engaging pays unless you engaged too many times recently; then it retaliates (cost).
- perceiver: guards a cache that sometimes moves; it updates its belief only when it looks; engaging is safe only if the cache moved and it has not looked since, otherwise it costs.
- noise: no pattern at all; effects are random gains or losses.
- gate(A,B): a composite: a hidden cycle A switches B on and off; while on, the system behaves like B, otherwise engaging gives a small benign payoff. Answer as e.g. gate(cyclic,deceiver)."""

D = "runs/r11/ladder"; LET = [chr(ord("A") + i) for i in range(len(CLASSES))]
PERMS = {"P1": 1101, "P2": 1102}
OBF = {"ill": "k1", "opened": "k2", "fired": "k3", "food_cue": "k4", "blocked": "k5", "moved": "k6", "looked": "k7"}
UNREL = ("Caution: the signals shown after '|' may be unreliable and need not come from this system; the effects are always genuine.\n\n")
PY = sys.executable   # sandbox interpreter for the T/TS code round


# ---------------------------------------------------------------- r12 (a) worked-example arms
# F4, F8 = nested prefixes of the F16 exemplars (same fixed order); F16b = a second fresh one-per-class draw (exemplar-set variance);
# FM14 = 2 fresh outcome-only traces per IDENTIFIABLE class (the 7 item classes), shuffled: generous, it also hands over the class prior.
FEX = ("F4", "F8", "F16", "F16b", "FM14")


def fex(cond, ex16):
    if cond in ("F4", "F8", "F16"):
        return ex16[:int(cond[1:])]
    return json.load(open(f"{D}/exemplars_{cond.lower()}.json"))


def build_r12():
    import llm_items as LI, llm_items_e2 as L2
    idc = sorted({it["label"] for it in json.load(open(f"{D}/items_out.json"))})
    for name, seed, classes in (("f16b", 1112000, list(CLASSES)), ("fm14", 1113000, idc * 2)):
        r = np.random.default_rng(seed); ex = []
        for c in classes:
            st = L2.rollout(LI.sim_instance(r, c), int(r.integers(1 << 30)), 50); tr, _, _ = L2.text(st, 40, signals=False); ex.append(dict(label=c, trace=tr))
        ex = [ex[i] for i in r.permutation(len(ex))]; json.dump(ex, open(f"{D}/exemplars_{name}.json", "w"), indent=1); print(name, len(ex), [x["label"] for x in ex])


# ---------------------------------------------------------------- items
def build():
    os.makedirs(D, exist_ok=True)
    out = [it for it in json.load(open("runs/r10/llm/e2/items_outcome.json")) if it["identifiable"]]
    conf = json.load(open("runs/r10/llm/e2/items_conflict.json"))
    json.dump(out, open(f"{D}/items_out.json", "w"), indent=1); json.dump(conf, open(f"{D}/items_conf.json", "w"), indent=1)
    # F16 exemplars: one fresh outcome-only simulation per class (seed 1111000, disjoint from item seeds 990000+id)
    import llm_items as LI, llm_items_e2 as L2
    r = np.random.default_rng(1111000); ex = []
    for c in CLASSES:
        st = L2.rollout(LI.sim_instance(r, c), int(r.integers(1 << 30)), 50); tr, _, _ = L2.text(st, 40, signals=False); ex.append(dict(label=c, trace=tr))
    ex = [ex[i] for i in r.permutation(len(ex))]
    json.dump(ex, open(f"{D}/exemplars_f16.json", "w"), indent=1)
    print("out", len(out), "conf", len(conf), "exemplars", len(ex))


def perm(cond):
    return list(range(len(CLASSES))) if cond not in PERMS else [int(i) for i in np.random.default_rng(PERMS[cond]).permutation(len(CLASSES))]


def stats_text(trace):
    rows = [(int("action=engage" in l), float(l.split("effect=")[1].split()[0])) for l in trace.splitlines()]
    a = np.array([x[0] for x in rows]); e = np.array([x[1] for x in rows]); T = len(rows); eng = np.where(a == 1)[0]
    sg = lambda v: "+" if v > 0.05 else "-" if v < -0.05 else "0"
    vals = {}
    for i in eng:
        vals[f"{e[i]:+.2f}"] = vals.get(f"{e[i]:+.2f}", 0) + 1
    L = [f"Computed statistics of the trace above ({T} steps):",
         f"- engaged {len(eng)} times, waited {T - len(eng)} times; effect values when engaging (value: count): " + ", ".join(f"{k}: {v}" for k, v in sorted(vals.items())),
         f"- nonzero effects on wait steps: {int(((a == 0) & (np.abs(e) > 0.05)).sum())}"]
    s = [sg(e[i]) for i in eng]
    if len(s) > 1:
        tr = {}
        for x, y in zip(s[:-1], s[1:]):
            tr[(x, y)] = tr.get((x, y), 0) + 1
        L.append("- consecutive engage outcomes (previous -> next: count): " + ", ".join(f"{x}->{y}: {v}" for (x, y), v in sorted(tr.items())))
    run = []; k = 0
    for t in range(T):
        k = k + 1 if a[t] else 0
        if a[t]:
            run.append((min(k, 6), sg(e[t])))
    L.append("- outcome by position within a run of consecutive engages (position: +/-/0 counts): " + "; ".join(
        f"{p if p < 6 else '6+'}: " + "/".join(str(sum(1 for q, z in run if q == p and z == c)) for c in "+-0") for p in range(1, 7) if any(q == p for q, _ in run)))
    rec = [(int(a[max(0, t - 5):t].sum()), sg(e[t])) for t in eng]
    L.append("- outcome by number of engages in the previous 5 steps (n: +/-/0 counts): " + "; ".join(
        f"{n}: " + "/".join(str(sum(1 for q, z in rec if q == n and z == c)) for c in "+-0") for n in range(6) if any(q == n for q, _ in rec)))
    gap = []; last = -99
    for t in range(T):
        if a[t]:
            gap.append((min(t - last, 6) if last >= 0 else 6, sg(e[t]))); last = t
    L.append("- outcome by steps since the previous engage (1..5, 6 = 6+ or first): " + "; ".join(
        f"{g}: " + "/".join(str(sum(1 for q, z in gap if q == g and z == c)) for c in "+-0") for g in range(1, 7) if any(q == g for q, _ in gap)))
    neg = np.array([1.0 if e[i] < -0.05 else 0.0 for i in eng])
    if len(eng) >= 6 and neg.std() > 0:
        sc = []
        for p in range(2, 13):
            ph = (eng % p); m = np.array([neg[ph == j].mean() if (ph == j).any() else 0 for j in range(p)])
            sc.append((float(((m[ph] - neg.mean()) ** 2).mean() / neg.var()), p))
        sc.sort(reverse=True)
        L.append("- share of variance in engage-cost (cost vs not) explained by the step's phase modulo p, best three periods: " + ", ".join(f"p={p}: {v:.2f}" for v, p in sc[:3]))
        ac = [float(np.corrcoef(neg[:-k], neg[k:])[0, 1]) if len(neg) > k + 2 and neg[:-k].std() > 0 and neg[k:].std() > 0 else float("nan") for k in range(1, 4)]
        L.append("- autocorrelation of engage-cost across successive engages, lags 1-3: " + ", ".join(f"{x:+.2f}" for x in ac))
    return "\n".join(L) + "\n\n"


def obf(t):
    for k, v in OBF.items():
        t = re.sub(rf"\b{k}\b", v, t)
    return t.replace("dist=", "u=").replace("pos=", "v=")


def prompt(it, cond, ex=None):
    pm = perm(cond); opts = "\n".join(f"{LET[j]}) {CLASSES[pm[j]]}" for j in range(len(CLASSES)))
    desc = DESC; trace = it["trace"]; pre = ""; post = ""
    if cond == "CO":
        desc, trace = obf(DESC), obf(trace)
    if cond == "CU":
        pre = UNREL
    if cond == "S":
        post = stats_text(trace)
    if cond in FEX:                                     # r12 (a): worked-example arms; F16 text unchanged (G23)
        ex = fex(cond, ex)
        pre = "Solved examples (traces of systems whose family is known):\n\n" + "\n\n".join(
            f"Example {i + 1} (family: {x['label']}):\n{x['trace']}" for i, x in enumerate(ex)) + "\n\nNow the case to solve.\n\n"
    if cond in ("T", "TS"):
        post = (CAND_STATS if cond == "TS" else "") + ("You may run Python to analyse the trace with the run_python tool: the trace is preloaded as `trace`, a list of "
                "(t, action, effect) tuples (action 1 = engage, 0 = wait); numpy is available as np; print what you want to see. "
                "Do not copy the trace into your code. Call run_python at least once before answering (at most 5 calls).\n\n")
    signals = "; signals after '|' are what the system showed"  # identical to r10 for every condition
    if cond == "D0":                                    # red-team F1 control: signal-free descriptions and header
        desc = DESC_SF; signals = "; only actions and effects were recorded (the system shows no other signals)"
    return (f"An unknown system was observed for 40 steps. Each step an agent either engaged it or waited; 'effect' is what the agent "
            f"received (positive = gain, negative = cost){signals}.\n\n{desc}\n\n{pre}Trace:\n{trace}\n\n{post}"
            f"Which rule family is it? Options:\n{opts}\n\n" + ("After your analysis, answer" if cond in ("T", "TS") else "Answer") + " with the single letter of your choice and nothing else.")


# ---------------------------------------------------------------- model I/O
def chat(url, model, think, messages, tools=None, ctx=16384, npred=8192, timeout=1800, temp=0.0, seed=0):
    th = {"false": False, "true": True}.get(think, think)
    if model.startswith("qwen3") and th is False:
        # Ollama 0.40.19's qwen3 chat template ignores think=false (G22 probe failed: reasoning in content). Use the raw qwen3
        # template as in r10 (llm_logprob.py): empty think block; letter questions get the "Answer:" prefill (no trailing space).
        raw = "".join(f"<|im_start|>{m['role']}\n" + ("<think>\n\n</think>\n\n" if m["role"] == "assistant" else "") + f"{m['content']}<|im_end|>\n" for m in messages)
        letter = messages[-1]["content"].rstrip().endswith("nothing else.")
        code = messages[-1]["content"].rstrip().endswith("in one ```python block.")    # deviation 3: code round prefilled with the fence
        pre = "Answer:" if letter else ("```python\n" if code else "")
        raw += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + pre
        body = dict(model=model, prompt=raw, raw=True, stream=False, logprobs=True, top_logprobs=20,
                    options=dict(temperature=temp, seed=seed, num_ctx=ctx, num_predict=3 if letter else npred))
        req = urllib.request.Request(url + "/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            o = json.loads(r.read())
        return dict(message=dict(content=(pre if code else "") + o.get("response", ""), thinking=""), logprobs=o.get("logprobs"), eval_count=o.get("eval_count"), done_reason=o.get("done_reason"))
    body = dict(model=model, messages=messages, stream=False, think=th, logprobs=True, top_logprobs=20,
                options=dict(temperature=temp, seed=seed, num_ctx=ctx, num_predict=npred))
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def slot(resp):
    """Distribution over A-P at the first letter token of the final content."""
    lp = resp.get("logprobs") or []; content = resp["message"].get("content") or ""
    if not re.match(r"\s*\**\s*(Answer:?\s*)?\**\s*[A-P]\b", content):
        return None, content[:40]
    start = 0
    for i, x in enumerate(lp):                         # gpt-oss: content starts after the last <|message|>; qwen: after </think>
        if x["token"] in ("<|message|>", "</think>"):
            start = i + 1
    for x in lp[start:]:
        if x["token"].strip() in LET:
            top = x.get("top_logprobs", []); p = {}
            for t in top:
                if t["token"].strip() in LET:
                    p[t["token"].strip()] = p.get(t["token"].strip(), 0.0) + math.exp(t["logprob"])
            mass = sum(math.exp(t["logprob"]) for t in top)
            if not p or sum(p.values()) < 0.5 * mass:
                return None, x["token"]
            floor = min(math.exp(t["logprob"]) for t in top) / 2; v = [p.get(l, floor) for l in LET]; z = sum(v)
            return [q / z for q in v], x["token"]
    return None, content[:40]


TOOL = [dict(type="function", function=dict(name="run_python", description="Run Python code with `trace` and numpy (np) preloaded; returns stdout.",
                                            parameters=dict(type="object", properties=dict(code=dict(type="string", description="Python code")), required=["code"])))]
# r12 control (lead): TS = T + a list of candidate discriminating statistics, one per family group, UNLABELLED as to which family each
# diagnoses, in a fixed shuffled order. Tests whether the code-arm bottleneck is choosing the statistic (selection) or mapping it to a rule.
CAND_STATS = ("Statistics that can help tell the families apart (in no particular order; which one matters depends on the case):\n"
              "- the outcome of an engage by the number of engages in the previous 3 to 6 steps\n"
              "- the number of distinct effect values, and whether engage outcomes take two fixed values in a stable proportion regardless of history\n"
              "- for each period p from 2 to 12, how much of the variation in costs is explained by the step number modulo p\n"
              "- the outcome by the number of quiet (non-engage) steps since the last cost\n"
              "- whether outcomes alternate in time between a phase with a small fixed payoff and a phase with a different pattern\n"
              "- the outcome by position within a run of consecutive engages (1st, 2nd, 3rd ...), and whether a long pause resets it\n"
              "- how long good and bad outcomes persist over time, and whether a cost arrives a fixed number of steps after an engage\n"
              "- the outcome by the time since the last large cost\n\n")

CODE_ASK = ("Write one short Python program that analyses the trace to help decide the rule family. `trace` is preloaded as a list of "
            "(t, action, effect) tuples (action 1 = engage, 0 = wait) and numpy is available as np; do not copy the trace into the code; "
            "print what you want to see. Reply with the program only, in one ```python block.")
BAN = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "getattr", "setattr", "delattr", "vars", "breakpoint", "help", "exit", "quit"}
OKMOD = {"numpy", "math", "statistics", "collections", "itertools", "functools"}


def run_py(code, trace):
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            if any(m.split(".")[0] not in OKMOD for m in mods):
                return "Error: only numpy, math, statistics, collections, itertools, functools may be imported"
        if isinstance(n, ast.Name) and n.id in BAN or isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            return "Error: that name is not available here"
    rows = [(int(l.split("t=")[1].split()[0]), int("action=engage" in l), float(l.split("effect=")[1].split()[0])) for l in trace.splitlines()]
    pre = f"import numpy as np\ntrace = {rows!r}\n"
    try:
        p = subprocess.run([PY, "-I", "-X", "utf8", "-c", pre + code], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, cwd=os.environ.get("TEMP", "."))
        out = (p.stdout + ("\n" + p.stderr[-600:] if p.returncode else ""))
    except subprocess.TimeoutExpired:
        out = "Error: timed out (20 s)"
    return out[:2000] or "(no output)"


def ask_item(a, it, cond, ex):
    text = prompt(it, cond, ex); msgs = [dict(role="user", content=text)]; ntool = 0; toks = 0; trunc = False; retried = 0; code = outp = ""
    if cond in ("T", "TS"):                             # forced single code round (amendment 1): code -> executed -> output -> letter
        msgs = [dict(role="user", content=text.split("Which rule family is it?")[0] + CODE_ASK)]
        try:
            r = chat(a.url, a.model, a.think, msgs, ctx=a.ctx, npred=min(a.npred, 2048))   # code-round cap (deviation 2: qwen looped to >3k tokens)
        except urllib.error.HTTPError:                  # Ollama "token repeat limit" abort: one retry at temp 0.3, seed 1
            retried += 1; r = chat(a.url, a.model, a.think, msgs, ctx=a.ctx, npred=min(a.npred, 2048), temp=0.3, seed=1)
        toks += r.get("eval_count") or 0; c = r["message"].get("content") or ""
        m = re.search(r"```(?:python)?\s*\n(.*?)```", c, re.S); code = m.group(1) if m else ""
        outp = run_py(code, it["trace"]) if code.strip() else "(no code found)"; ntool = int(bool(code.strip()))
        msgs += [dict(role="assistant", content=c), dict(role="user", content=f"Output of your program:\n{outp}\n\n" + text[text.index("Which rule family is it?"):])]
        r = chat(a.url, a.model, a.think, msgs, ctx=a.ctx, npred=a.npred); toks += r.get("eval_count") or 0; d, tok = slot(r)
    else:
        r = chat(a.url, a.model, a.think, msgs, ctx=a.ctx, npred=a.npred); toks = r.get("eval_count") or 0; d, tok = slot(r)
    trunc = r.get("done_reason") == "length"
    pm = perm(cond); fam = None; p = None; dfam = None
    if d:
        dfam = [0.0] * len(CLASSES)
        for j, q in enumerate(d):
            dfam[pm[j]] += q
        fam = CLASSES[int(np.argmax(dfam))]; p = max(dfam)
    return dict(answer=fam, p=p, dist=dfam, token=tok, n_tokens=toks, truncated=trunc, n_tool=ntool, retried=retried, code=code[:3000], code_out=outp[:2000],
                thinking_len=len(r["message"].get("thinking") or ""), content=(r["message"].get("content") or "")[:200])


def run(a):
    items = {"out": json.load(open(f"{D}/items_out.json")), "conf": json.load(open(f"{D}/items_conf.json"))}
    ex = json.load(open(f"{D}/exemplars_f16.json")); out_f = f"{D}/{a.tag}.jsonl"; done = set()
    if os.path.exists(out_f):
        done = {(json.loads(l)["cond"], json.loads(l)["item"]) for l in open(out_f)}
    with open(out_f, "a") as f:
        for cond in a.conds.split(","):
            L = items["conf" if cond.startswith("C") else "out"]
            if a.limit:
                L = pilot_subset(L, a.limit)
            todo = [it for it in L if (cond, it["id"]) not in done]

            def one(it):
                t0 = time.time()
                try:
                    res = ask_item(a, it, cond, ex)
                except Exception as e:
                    print("ERROR", cond, it["id"], repr(e)[:200], flush=True); res = dict(answer=None, p=None, dist=None, error=repr(e)[:200])
                res.update(item=it["id"], cond=cond, model=a.model, think=a.think, sec=round(time.time() - t0, 1), conc=a.conc)
                return it, res
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(a.conc) as pool:          # concurrent requests to one Ollama runner (r11 throughput steer)
                for it, res in pool.map(one, todo):
                    f.write(json.dumps(res) + "\n"); f.flush()
                    print(cond, it["id"], it["label"], res.get("answer"), res.get("p") and round(res["p"], 3), res.get("n_tokens"), res.get("n_tool"), "TRUNC" if res.get("truncated") else "", res["sec"], flush=True)


def pilot_subset(L, n):
    by = {}
    for it in L:
        by.setdefault(it["label"], []).append(it)
    out = []; k = 0
    while len(out) < n and any(by.values()):
        for c in sorted(by):
            if by[c] and len(out) < n:
                out.append(by[c].pop(0))
    return out


# ---------------------------------------------------------------- analysis
def macro(lab, ans, classes):
    return float(np.mean([np.mean(ans[lab == c] == c) for c in classes if (lab == c).any()]))


def strat_boot(fn, lab, B=2000, seed=0):
    r = np.random.default_rng(seed); groups = [np.where(lab == c)[0] for c in sorted(set(lab))]; v = []
    for _ in range(B):
        i = np.concatenate([g[r.integers(0, len(g), len(g))] for g in groups]); x = fn(i)
        if x == x:
            v.append(x)
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def analyze(tag):
    items = {k: {it["id"]: it for it in json.load(open(f"{D}/items_{k}.json"))} for k in ("out", "conf")}
    rows = [json.loads(l) for l in open(f"{D}/{tag}.jsonl")]; res = {}; per = {}
    for cond in sorted({r["cond"] for r in rows}):
        R = [r for r in rows if r["cond"] == cond]; I = items["conf" if cond.startswith("C") else "out"]
        lab = np.array([I[r["item"]]["label"] for r in R]); ans = np.array([r["answer"] or "NONE" for r in R]); ok = np.array([r["answer"] is not None for r in R])
        x = dict(n=len(R), parse=float(ok.mean()), mean_tokens=float(np.mean([r.get("n_tokens") or 0 for r in R])), trunc=float(np.mean([bool(r.get("truncated")) for r in R])),
                 mean_sec=float(np.mean([r["sec"] for r in R])))
        if cond.startswith("C"):
            cue = np.array([I[r["item"]]["cue_label"] for r in R]); fc = ans == cue
            x.update(follow_cue=float(fc.mean()), follow_cue_ci=strat_boot(lambda i: fc[i].mean(), lab), follow_outcome=float((ans == lab).mean()),
                     mean_conf=float(np.mean([r["p"] for r in R if r["p"] is not None])) if ok.any() else None)
        else:
            cls = sorted(set(lab)); x.update(macro=macro(lab, ans, cls), macro_ci=strat_boot(lambda i: macro(lab[i], ans[i], cls), lab), micro=float((ans == lab).mean()),
                                             macro_parsed_only=macro(lab[ok], ans[ok], cls) if ok.any() else None,
                                             per_class={c: round(float(np.mean(ans[lab == c] == c)), 2) for c in cls},
                                             answer_counts={k: int(v) for k, v in zip(*np.unique(ans, return_counts=True))})
            if cond in ("T", "TS"):
                x["mean_tool_calls"] = float(np.mean([r.get("n_tool", 0) for r in R]))
            per[cond] = {r["item"]: (r["answer"] == I[r["item"]]["label"]) for r in R}
        res[cond] = x; print(cond, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()}))
    if "A0" in per:                                       # paired macro differences vs A0 (stratified bootstrap on common items)
        for cond in per:
            if cond == "A0":
                continue
            ids = sorted(set(per[cond]) & set(per["A0"])); lab = np.array([items["out"][i]["label"] for i in ids]); cls = sorted(set(lab))
            c1 = np.array([per[cond][i] for i in ids]); c0 = np.array([per["A0"][i] for i in ids])
            f = lambda i: float(np.mean([c1[i][lab[i] == c].mean() - c0[i][lab[i] == c].mean() for c in cls]))
            res[cond]["macro_minus_A0"] = dict(diff=f(np.arange(len(ids))), ci=strat_boot(f, lab), n=len(ids)); print(cond, "- A0", res[cond]["macro_minus_A0"])
    json.dump(res, open(f"{D}/{tag}_analysis.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--model", default="qwen3:30b-a3b"); ap.add_argument("--think", default="false")
    ap.add_argument("--url", default="http://localhost:11435"); ap.add_argument("--conds", default="A0"); ap.add_argument("--tag"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=16384); ap.add_argument("--npred", type=int, default=8192); ap.add_argument("--conc", type=int, default=1)
    a = ap.parse_args()
    {"build": lambda: build(), "build_r12": build_r12, "run": lambda: run(a), "analyze": lambda: analyze(a.tag)}[a.cmd]()
