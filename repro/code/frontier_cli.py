"""r12 FRONTIER test via the signed-in Claude Code CLI (user: use the CLI, not an API key). skills/PREREG_r12_frontier.md + amendment 1.
Each item is a FRESH `claude -p` session run from an EMPTY temp directory, prompt on stdin, JSON output:
  --tools ""  (no built-in tools at all)  --strict-mcp-config --setting-sources ""  (no MCP, no settings/hooks/CLAUDE.md)
  --system-prompt NEUTRAL  (replaces the Claude Code coding-agent prompt; local models had no system prompt)
  --effort low (A0, T, C0) | high (THINK); thinking tokens are read from usage.output_tokens_details.thinking_tokens.
T: the ladder's forced single code round with OUR sandbox (llm_ladder.run_py): turn 1 asks for the program (no tools), we run it locally,
   turn 2 (--resume <session>) returns the output and asks for the letter. The model never gets a shell.
Stated confidence (A0, THINK): extra --resume turn, as llm_sweep2. SEQUENTIAL, early stopping (user). Cost per call from total_cost_usd.
  python frontier_cli.py run --n 8 --conds THINK,A0,T --models haiku,sonnet,opus --tag cli8
  python frontier_cli.py analyze --tag cli8"""
import argparse, csv, json, os, subprocess, sys, time
import numpy as np
sys.dont_write_bytecode = True
import llm_ladder as LD
from llm_items import CLASSES
from frontier import letter, VERBAL, MODELS

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "runs/r12/frontier"); CSV = os.path.join(D, "cli_calls.csv")
EXE = os.environ.get("CLAUDE_EXE", "claude"); EMPTY = os.path.join(os.environ.get("TEMP", HERE), "claude", "frontier_empty")
NEUTRAL = "You are a careful analyst."; CAP = float(os.environ.get("FRONTIER_CAP_USD", "8.0"))   # cumulative spend cap (USD) checked before every call


def spent():
    return sum(float(r["cost"]) for r in csv.DictReader(open(CSV))) if os.path.exists(CSV) else 0.0


def cli(model, effort, text, tag, cond, item, turn, resume=None):
    os.makedirs(EMPTY, exist_ok=True)
    if os.listdir(EMPTY):
        sys.exit(f"temp dir not empty: {EMPTY}")
    if spent() >= CAP:
        raise RuntimeError("cost cap reached")
    cmd = [EXE, "-p", "--model", model, "--output-format", "json", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--effort", effort, "--system-prompt", NEUTRAL] + (["--resume", resume] if resume else [])
    t0 = time.time(); p = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", cwd=EMPTY, timeout=1800)
    try:
        j = json.loads(p.stdout)
    except json.JSONDecodeError:
        j = dict(is_error=True, result=(p.stdout + p.stderr)[:300], total_cost_usd=0, usage={})
    u = j.get("usage") or {}; th = (u.get("output_tokens_details") or {}).get("thinking_tokens")
    denials = j.get("permission_denials") or []; tools_used = j.get("num_turns", 1) != 1
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "tag", "model", "cond", "item", "turn", "effort", "in_tok", "cache_read", "cache_write", "out_tok", "thinking_tok", "cost",
                        "num_turns", "denials", "is_error", "sec", "session"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), tag, model, cond, item, turn, effort, u.get("input_tokens"), u.get("cache_read_input_tokens"),
                    u.get("cache_creation_input_tokens"), u.get("output_tokens"), th, j.get("total_cost_usd", 0), j.get("num_turns"), len(denials),
                    j.get("is_error"), round(time.time() - t0, 1), j.get("session_id")])
    if tools_used or denials:
        print("WARNING tool use/denial", model, cond, item, j.get("num_turns"), denials, flush=True)
    return (j.get("result") or ""), j.get("session_id"), th, j.get("is_error")


def ask(model, cond, it, tag):
    eff = "high" if cond == "THINK" else "low"; base = "A0" if cond in ("THINK", "C0") else cond
    text = LD.prompt(it, base); pm = LD.perm(base); code = outp = ""; thk = 0
    if cond == "T":
        c, sid, th, _ = cli(model, eff, text.split("Which rule family is it?")[0] + LD.CODE_ASK, tag, cond, it["id"], "code"); thk += th or 0
        import re
        m = re.search(r"```(?:python)?\s*\n(.*?)```", c, re.S); code = m.group(1) if m else ""
        outp = LD.run_py(code, it["trace"]) if code.strip() else "(no code found)"
        txt, sid, th, err = cli(model, eff, f"Output of your program:\n{outp}\n\n" + text[text.index("Which rule family is it?"):], tag, cond, it["id"], "answer", resume=sid)
    else:
        txt, sid, th, err = cli(model, eff, text, tag, cond, it["id"], "answer")
    thk += th or 0; L = letter(txt); ans = CLASSES[pm[LD.LET.index(L)]] if L else None; v = None
    if L and cond in ("A0", "THINK", "D0") and not os.environ.get("FRONTIER_NOVERBAL"):
        vt, _, _, _ = cli(model, eff, VERBAL, tag, cond, it["id"], "verbal", resume=sid)
        import re
        m = re.search(r"(?<![\d.])(0(?:\.\d+)?|1(?:\.0+)?|\.\d+)(?![\d.])", vt); v = float(m.group(1)) if m else None
    return dict(item=it["id"], cond=cond, model=model, letter=L, answer=ans, raw=txt[:300], thinking_tokens=thk, verbal=v, error=err, code=code[:3000], code_out=outp[:2000])


def run(a):
    os.makedirs(D, exist_ok=True); out_f = os.path.join(D, f"{a.tag}.jsonl"); done = set()
    if os.path.exists(out_f):
        done = {(r["model"], r["cond"], r["item"]) for r in map(json.loads, open(out_f))}
    items = {"out": json.load(open(os.path.join(HERE, "runs/r11/ladder/items_out.json"))), "conf": json.load(open(os.path.join(HERE, "runs/r11/ladder/items_conf.json")))}
    for cond in a.conds.split(","):
        L = LD.pilot_subset(items["conf" if cond == "C0" else "out"], a.n) if a.n else items["conf" if cond == "C0" else "out"]
        if os.environ.get("FRONTIER_CAT"):
            L = [it for it in L if it.get("category") == os.environ["FRONTIER_CAT"]]
        for mk in a.models.split(","):
            m = MODELS[mk]
            for it in L:
                if (m, cond, it["id"]) in done:
                    continue
                r = ask(m, cond, it, a.tag)
                with open(out_f, "a") as f:
                    f.write(json.dumps(r) + "\n")
                lab = (items["conf"] if cond == "C0" else items["out"]); lab = next(x["label"] for x in lab if x["id"] == it["id"])
                print(cond, mk, it["id"], lab, "->", r["answer"], "OK" if r["answer"] == lab else "", "think", r["thinking_tokens"], "p", r["verbal"], "$%.2f" % spent(), flush=True)


def analyze(tag):
    from llm_ladder import macro
    I = {it["id"]: it for it in json.load(open(os.path.join(HERE, "runs/r11/ladder/items_out.json")))}
    rows = [json.loads(l) for l in open(os.path.join(D, f"{tag}.jsonl"))]; res = {}
    for m in MODELS.values():
        for cond in ("A0", "THINK", "T"):
            R = [r for r in rows if r["model"] == m and r["cond"] == cond]
            if not R:
                continue
            lab = np.array([I[r["item"]]["label"] for r in R]); ans = np.array([r["answer"] or "NONE" for r in R]); cls = sorted(set(lab)); ok = ans == lab
            v = [r["verbal"] for r in R if r["verbal"] is not None]
            res[f"{m}|{cond}"] = x = dict(n=len(R), correct=int(ok.sum()), micro=float(ok.mean()), macro=macro(lab, ans, cls), parse=float(np.mean([r["answer"] is not None for r in R])),
                                          answers=dict(zip(*np.unique(ans, return_counts=True))), mean_thinking=float(np.mean([r["thinking_tokens"] for r in R])),
                                          mean_verbal=float(np.mean(v)) if v else None,
                                          hits_by_class={c: f"{int(ok[lab == c].sum())}/{int((lab == c).sum())}" for c in cls})
            vv = [(r["verbal"], a == b) for r, a, b in zip(R, ans, lab) if r["verbal"] is not None]
            if vv and 0 < sum(o for _, o in vv) < len(vv):
                from llm_analyze import auroc
                x["auroc_stated_p"] = float(auroc(np.array([p for p, _ in vv]), np.array([o for _, o in vv])))
                x["p_hits"] = float(np.mean([p for p, o in vv if o])); x["p_misses"] = float(np.mean([p for p, o in vv if not o]))
            print(m, cond, json.dumps({k: (round(y, 3) if isinstance(y, float) else (int(y) if isinstance(y, np.integer) else y)) for k, y in x.items()}, default=int))
    cost = {}
    for r in csv.DictReader(open(CSV)):
        if r["tag"] == tag:
            cost[r["model"]] = cost.get(r["model"], 0) + float(r["cost"])
    print("cost", {k: round(c, 3) for k, c in cost.items()}, "total $%.2f" % sum(cost.values()))
    json.dump(dict(res=res, cost=cost), open(os.path.join(D, f"{tag}_analysis.json"), "w"), indent=1, default=int)


EXPLAIN = "In two or three sentences, what do you think this system is doing?"


def explain(tag, model="claude-opus-5-5", cond="A0", label="gate(cyclic,deceiver)", limit=3):
    """Amendment 4: for failed items of one class, resume the scored answer session and ask for a short explanation (after the answer)."""
    I = {it["id"]: it["label"] for it in json.load(open(os.path.join(HERE, "runs/r11/ladder/items_out.json")))}
    rows = [r for r in map(json.loads, open(os.path.join(D, f"{tag}.jsonl"))) if r["model"] == model and r["cond"] == cond and I[r["item"]] == label and r["answer"] != label]
    sess = {int(r["item"]): r["session"] for r in csv.DictReader(open(CSV)) if r["model"] == model and r["cond"] == cond and r["turn"] == "answer" and r["tag"] == tag}
    out_f = os.path.join(D, f"{tag}_explain.jsonl"); done = {json.loads(l)["item"] for l in open(out_f)} if os.path.exists(out_f) else set()
    for r in rows:
        if len(done) >= limit:
            break
        if r["item"] in done or r["item"] not in sess:
            continue
        txt, _, _, _ = cli(model, "low", EXPLAIN, tag, cond, r["item"], "explain", resume=sess[r["item"]])
        with open(out_f, "a") as f:
            f.write(json.dumps(dict(item=r["item"], label=label, answer=r["answer"], explanation=txt)) + "\n")
        done.add(r["item"]); print(r["item"], r["answer"], "|", txt[:300].replace("\n", " "), flush=True)


def by_category(tag, model="claude-opus-5-5", cond="A0"):
    from llm_ladder import macro, strat_boot
    from llm_analyze import auroc
    I = {it["id"]: it for it in json.load(open(os.path.join(HERE, "runs/r11/ladder/items_out.json")))}
    R = [r for r in map(json.loads, open(os.path.join(D, f"{tag}.jsonl"))) if r["model"] == model and r["cond"] == cond]; res = {}
    for cat in ("ALL", "ID", "held_family", "noise_probe"):
        X = [r for r in R if cat == "ALL" or I[r["item"]]["category"] == cat]
        lab = np.array([I[r["item"]]["label"] for r in X]); ans = np.array([r["answer"] or "NONE" for r in X]); cls = sorted(set(lab)); ok = ans == lab
        g = np.random.default_rng(0); sh = [macro(lab, ans[g.permutation(len(ans))], cls) for _ in range(2000)]
        v = [(r["verbal"], o) for r, o in zip(X, ok) if r.get("verbal") is not None]
        res[cat] = x = dict(n=len(X), macro=macro(lab, ans, cls), macro_ci=strat_boot(lambda i: macro(lab[i], ans[i], cls), lab), micro=float(ok.mean()),
                            shuffle_95=float(np.quantile(sh, .95)), per_class={c: f"{int(ok[lab == c].sum())}/{int((lab == c).sum())}" for c in cls},
                            auroc_stated_p=float(auroc(np.array([p for p, _ in v]), np.array([o for _, o in v]))) if v and 0 < sum(o for _, o in v) < len(v) else None,
                            p_hits=float(np.mean([p for p, o in v if o])) if any(o for _, o in v) else None, p_misses=float(np.mean([p for p, o in v if not o])) if any(not o for _, o in v) else None)
        print(cat, json.dumps({k: (round(y, 3) if isinstance(y, float) else ([round(z, 3) for z in y] if isinstance(y, list) else y)) for k, y in x.items()}))
    json.dump(res, open(os.path.join(D, f"{tag}_{model}_{cond}_bycat.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--conds", default="THINK,A0,T")
    ap.add_argument("--models", default="haiku,sonnet,opus"); ap.add_argument("--tag", default="cli8")
    a = ap.parse_args(); {"run": lambda: run(a), "analyze": lambda: analyze(a.tag), "explain": lambda: explain(a.tag), "bycat": lambda: by_category(a.tag)}[a.cmd]()
