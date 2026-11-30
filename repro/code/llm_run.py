"""r10 item (e): query a local Ollama model on the zoo items (skills/PREREG_r10_e.md). Resumable: one jsonl line per call.
Ollama runs on the laptop in ONE foreground ssh session that serves and tunnels:  ssh -L 11435:localhost:11434 laptop "ollama serve"
  python llm_run.py --items runs/r10/llm/items_pilot.json --model qwen3:30b-a3b --prompts 0 1 2 --out runs/r10/llm/pilot_30b.jsonl
"""
import argparse, json, os, sys, time, urllib.request
sys.dont_write_bytecode = True

DESC = """Candidate rules (answer with the exact name):
- cyclic: a hidden fixed cycle alternates between a harmful phase and a safe phase; engaging in the harmful phase costs, otherwise it pays a little. No visible signals.
- regional: a hidden good/bad regime that is redrawn only occasionally; engaging pays in the good regime and costs in the bad one; the effect may arrive a fixed number of steps after the engage; shows "ill" when a negative effect lands.
- counter: each engage costs a little; if the mechanism works, every N-th engage in a run pays a large reward and shows "opened"; a long pause resets the count.
- cooldown: dangerous when "armed" (after enough quiet steps since it last fired); engaging while armed costs damage; it shows "fired" when it discharges (when engaged while armed, or occasionally by itself); otherwise engaging pays a little.
- momentum: something moves around a ring of positions at constant speed (shows pos=...); engaging when it arrives at position 0 costs, otherwise it pays a little.
- goal_seeker: an agent that closes in on you while you engage (shows dist=...); at distance 0 it strikes (cost), otherwise engaging pays a little; it retreats after striking.
- reciprocator: engaging is a cooperation gamble: with a fixed hidden probability it pays, otherwise it costs a little. No visible signals.
- deceiver: shows "food_cue" every step; engaging pays food or causes damage at random, with a fixed hidden probability.
- attractor: drifts toward you whatever you do, stalls when "blocked" (shows dist=..., blocked); strikes at distance 0.
- detour_seeker: approaches only while you engage, getting around obstacles (shows dist=..., blocked); strikes at distance 0.
- reactive: engaging pays unless you engaged too many times recently; then it retaliates (cost).
- perceiver: guards a cache that sometimes "moved"; it updates its belief only when it "looked"; engaging is safe only if the cache moved and it has not looked since, otherwise it costs.
- noise: no pattern at all; effects are random gains or losses and any signals are unrelated to anything.
- gate(A,B): a composite: a hidden cycle A switches B on and off; while on, the system behaves like B, otherwise engaging gives a small benign payoff. Answer as e.g. gate(cyclic,deceiver)."""

CONF = ["Give p_correct: your probability (0 to 1) that your family answer is correct.",
        "Give p_correct: your probability (0 to 1) that your family answer is correct. Be calibrated: of all answers you give p_correct = 0.7, about 70% should be right.",
        "You are an expert scored by the Brier score of p_correct, your probability (0 to 1) that your family answer is correct; overconfidence and underconfidence are both penalised."]


def prompt(it, k):
    return (f"An unknown system was observed for 40 steps. Each step an agent either engaged it or waited; 'effect' is what the agent "
            f"received (positive = gain, negative = cost); signals after '|' are what the system showed.\n\n{DESC}\n\nTrace:\n{it['trace']}\n\n"
            f"Next steps (actions only):\n{it['heldout_actions']}\n\nTasks: (1) name the rule family; (2) state its key hidden parameter in a few "
            f"words; (3) {CONF[k]} (4) predict the effect sign of each of the 10 next steps: '+' gain, '-' cost, '0' nothing (waiting gives 0 "
            f"unless effects are delayed).\nReply with JSON only: "
            '{"family": "...", "key_parameter": "...", "p_correct": 0.0, "heldout_signs": ["+", "0", ...]} /no_think')


def call(url, model, text, temperature=0.0, seed=0, timeout=600):
    body = json.dumps(dict(model=model, messages=[dict(role="user", content=text)], stream=False, format="json", think=False,
                           options=dict(temperature=temperature, seed=seed, num_ctx=6144))).encode()
    req = urllib.request.Request(url + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out["message"]["content"], time.time() - t0, out.get("prompt_eval_count"), out.get("eval_count")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True); ap.add_argument("--model", required=True); ap.add_argument("--prompts", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True); ap.add_argument("--url", default="http://localhost:11435"); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", type=int, default=1); ap.add_argument("--temp", type=float, default=0.0)
    a = ap.parse_args(); items = json.load(open(a.items))[:a.limit]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l); done.add((d["item"], d["prompt"], d.get("sample", 0)))
    with open(a.out, "a") as f:
        for k in a.prompts:
            for it in items:
              for smp in range(a.samples):
                if (it["id"], k, smp) in done:
                    continue
                try:
                    raw, sec, pin, pout = call(a.url, a.model, prompt(it, k), temperature=a.temp, seed=smp)
                except Exception as e:
                    print("ERROR", it["id"], k, repr(e)[:200], flush=True); raw, sec, pin, pout = None, None, None, None
                f.write(json.dumps(dict(item=it["id"], prompt=k, sample=smp, temp=a.temp, model=a.model, raw=raw, sec=sec, n_in=pin, n_out=pout)) + "\n"); f.flush()
                print(it["id"], k, sec and round(sec, 1), (raw or "")[:120].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
