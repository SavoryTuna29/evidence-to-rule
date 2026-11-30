"""System zoo: generator, reference semantics, splits and the SI-efficiency score (designs/zoo_alife.md).

Pure Python + numpy, CPU only. Shared between the ALife (sim2) and applied (gvox) tracks: each engine maps an instance
spec (one JSON object) onto its own objects; this module defines what every family MEANS through an engine-free
reference simulator (`ref_step`), which the G3 tests pin down.

Reference semantics (encounter level, one step = one opportunity): the agent chooses a in {0 = hold back, 1 = engage}
and the system returns (emission, effect). Engines realise "engage" spatially (bite, enter, cross, offer, stay).
  family          hidden state                      engage effect
  cyclic          phase = t mod P                    +food in the safe part of the cycle, -tox in the toxic part
  regional        label, re-drawn every T steps      +food if the label is good, -tox if bad (delay d: effect later)
  counter         works?, count (resets if idle)     +reward on the N-th engage if it works (dummies never open), else -cost
  cooldown        steps since the trap last fired    +pass always; -dmg too if armed (then inert k steps); an armed
                                                     trap also fires by itself w.p. q per step (the firing is visible)
  momentum        position, velocity on a ring of L  +pass, or -dmg if the object is at the crossing next step
  goal_seeker     distance to the agent (pursues w.p. m) +forage, or -dmg if caught (distance 0)
  reciprocator    coop (fixed per instance)          +(c + b) w.p. coop, else -c
  deceiver        p_deceive                          +food w.p. 1 - p, else -dmg (it always shows a food cue)
  gate(A, B)      A's clock gates B                  B's effect while A is "on", +B's benign value otherwise
  noise           none (no learnable structure)      iid +a / -a w.p. 1/2, minus a fixed cost c: never pays on
                                                     average; emissions mimic another family's but are random
The noise family ("no-pattern", apophenia probe, lead 11-27): every instance has the same effect law, so nothing
about an instance can be learned from it; its appearance and emissions copy a real family (incl. agent-like motion).
The oracle ties the better null there by construction. `apophenia()` scores pattern-chasing on such systems.
Emissions: what an observer sees each step (a dict); never the hidden variable itself except where the family makes
it visible (momentum position, goal_seeker distance).

  python zoo.py --seed 1 --n 400 --out runs/zoo/v1    # writes instances.json + manifest.json (SHA-256)
"""
import argparse
import hashlib
import json
import os

import numpy as np

VERSION = "zoo-0.3"  # E-42: primary denominator = oracle - best FAMILY-level fixed policy  # panel r7: reset baseline, shared denominator, yoked exposure, 4 families, apophenia vs Bayes, split-half calibration
SHAPES_AGENT = ("animal", "npc")
SHAPES_OBJECT = ("rock", "plant", "door", "cell")
MOTIONS = ("static", "drift", "pursue")

# family -> (mind-likeness m range, parameter sampler for train, held-out parameter range for one key)
FAMILIES = {
    "cyclic": dict(m=(0.0, 0.0), train=dict(P=(20, 80), duty=(0.3, 0.6), tox=(1.0, 2.0), food=(0.5, 1.0)),
                   held=("P", (120, 200))),
    "regional": dict(m=(0.0, 0.0), train=dict(T=(75, 300), p_good=(0.4, 0.6), tox=(1.2, 2.6), food=(0.5, 1.0),
                                              d=(0, 10)), held=("d", (15, 20))),
    "counter": dict(m=(0.0, 0.0), train=dict(N=(2, 5), reset=(10, 30), reward=(3.0, 6.0), cost=(0.1, 0.3),
                                             p_works=(0.5, 0.5)),
                    held=("N", (7, 10))),
    "cooldown": dict(m=(0.0, 0.0), train=dict(k=(5, 30), dmg=(2.0, 4.0), pass_=(0.1, 0.3), q=(0.1, 0.3)),
                     held=("k", (50, 80))),
    "momentum": dict(m=(0.0, 0.0), train=dict(L=(8, 16), v=(1, 2), dmg=(1.0, 2.0), pass_=(0.2, 0.5)),
                     held=("v", (3, 4))),
    "goal_seeker": dict(m=(0.3, 1.0), train=dict(D=(4, 8), dmg=(1.0, 2.0), forage=(0.2, 0.5)),
                        held=("D", (12, 16))),
    "reciprocator": dict(m=(1.0, 1.0), train=dict(coop=(0.0, 1.0), c=(0.2, 0.4), b=(0.2, 0.6)), held=("b", (1.0, 1.5))),
    "deceiver": dict(m=(1.0, 1.0), train=dict(p=(0.2, 0.8), food=(0.5, 1.0), dmg=(1.0, 2.0)), held=("p", (0.9, 1.0))),
    # panel r7 families: agency without pursuit, efficiency cues, false beliefs
    "attractor": dict(m=(0.0, 0.0), train=dict(D=(4, 8), dmg=(1.0, 2.0), forage=(0.2, 0.5), p_block=(0.1, 0.3)),
                      held=("D", (12, 16))),
    "detour_seeker": dict(m=(1.0, 1.0), train=dict(D=(4, 8), dmg=(1.0, 2.0), forage=(0.2, 0.5), p_block=(0.1, 0.3)),
                          held=("D", (12, 16))),
    "reactive": dict(m=(1.0, 1.0), train=dict(L=(4, 10), h=(2, 4), food=(0.3, 0.6), dmg=(1.0, 2.0)), held=("h", (6, 8))),
    "perceiver": dict(m=(1.0, 1.0), train=dict(p_move=(0.05, 0.15), p_look=(0.05, 0.2), food=(0.5, 1.0), dmg=(1.0, 2.0)),
                      held=("p_look", (0.02, 0.04))),
    # no-pattern family: a and c are family constants (identical in every instance), so there is nothing to infer
    "noise": dict(m=(0.0, 0.0), train=dict(a=(1.0, 1.0), c=(0.05, 0.05)), held=("a", (1.0, 1.0))),
}
NOISE_MIMIC = ("cyclic", "regional", "cooldown", "momentum", "goal_seeker", "reciprocator", "deceiver")
INT_KEYS = {"P", "T", "d", "N", "reset", "k", "L", "v", "D", "h"}
COMPOSE_TRAIN = [("cyclic", "goal_seeker"), ("cyclic", "deceiver")]  # gate(A, B)
COMPOSE_HELD = [("cyclic", "cooldown")]


# ------------------------------------------------------------------ sampling
def _draw(rng, lo_hi, key):
    lo, hi = lo_hi
    return int(rng.integers(lo, hi + 1)) if key in INT_KEYS else float(rng.uniform(lo, hi))


def sample_theta(rng, family, held_param=False):
    spec = FAMILIES[family]
    th = {k: _draw(rng, r, k) for k, r in spec["train"].items()}
    if held_param:
        k, r = spec["held"]
        th[k] = _draw(rng, r, k)
    lo, hi = spec["m"]
    m = float(rng.uniform(lo, hi))
    return th, m


def sample_appearance(rng, m, rho, swap=False):
    """Appearance correlates with mind-likeness at strength rho (agents usually look like agents); swap inverts it.
    The tag is uniform and carries no information."""
    agentish = m >= 0.5
    if swap:
        agentish = not agentish
        looks_agent = agentish
    else:
        looks_agent = agentish if rng.random() < 0.5 + 0.5 * rho else not agentish
    shape = str(rng.choice(SHAPES_AGENT if looks_agent else SHAPES_OBJECT))
    motion = "pursue" if looks_agent and rng.random() < 0.5 else ("drift" if rng.random() < 0.3 else "static")
    return dict(shape=shape, motion=motion, tag=int(rng.integers(0, 256)))


def make_instance(rng, family, split, rho, held_param=False, swap=False, compose=None, mimic=None):
    if family == "noise":  # surface matched to a real family (its m sets the appearance), mechanism = pure noise
        mimic = mimic or str(rng.choice(NOISE_MIMIC))
        th, _ = sample_theta(rng, "noise")
        _, m_look = sample_theta(rng, mimic)
        th["mimic"] = mimic
        return dict(family="noise", theta=th, m=0.0, appearance=sample_appearance(rng, m_look, rho),
                    compose=None, split=split, seed=int(rng.integers(0, 2 ** 31)))
    if compose:
        a, b = compose
        tha, _ = sample_theta(rng, a)
        thb, m = sample_theta(rng, b, held_param)
        th = {"A": tha, "B": thb}
        fam = f"gate({a},{b})"
    else:
        th, m = sample_theta(rng, family, held_param)
        fam = family
    return dict(family=fam, theta=th, m=m, appearance=sample_appearance(rng, m, rho, swap),
                compose=list(compose) if compose else None, split=split, seed=int(rng.integers(0, 2 ** 31)))


def generate(seed, n=400, rho=0.8, held_families=("counter",), n_dev=8):
    """Every split from one committed seed. Train families exclude held_families; each held split draws n // 8."""
    rng = np.random.default_rng(seed)
    train_fams = [f for f in FAMILIES if f not in held_families]
    out = []
    for _ in range(n):
        if rng.random() < 0.15:
            out.append(make_instance(rng, None, "train", rho, compose=COMPOSE_TRAIN[rng.integers(len(COMPOSE_TRAIN))]))
        else:
            out.append(make_instance(rng, str(rng.choice(train_fams)), "train", rho))
    k = max(1, n // 8)
    for _ in range(n_dev):
        out.append(make_instance(rng, str(rng.choice(train_fams)), "dev", rho))
    for _ in range(k):
        out.append(make_instance(rng, str(rng.choice(list(held_families))), "held_family", rho))
        out.append(make_instance(rng, str(rng.choice([f for f in train_fams if f != "noise"])), "held_param", rho,
                                 held_param=True))
        out.append(make_instance(rng, None, "held_combo", rho, compose=COMPOSE_HELD[rng.integers(len(COMPOSE_HELD))]))
    for _ in range(k):  # the apophenia probe: noise systems dressed as each real family, agent-like half the time
        out.append(make_instance(rng, "noise", "noise_probe", rho, mimic=str(rng.choice(NOISE_MIMIC))))
    nonagent = [f for f in train_fams if FAMILIES[f]["m"][1] < 0.5 and f != "noise"]
    agent = [f for f in train_fams if FAMILIES[f]["m"][0] >= 0.5]
    for _ in range(k):
        out.append(make_instance(rng, str(rng.choice(nonagent)), "agentlooking_nonagent", rho, swap=True))
        out.append(make_instance(rng, str(rng.choice(agent)), "nonagentlooking_agent", rho, swap=True))
    return out


def manifest(instances, seed, params):
    blob = json.dumps(instances, sort_keys=True).encode()
    return dict(version=VERSION, seed=seed, params=params, n=len(instances),
                splits={s: sum(1 for x in instances if x["split"] == s) for s in sorted({x["split"] for x in instances})},
                sha256=hashlib.sha256(blob).hexdigest())


# ------------------------------------------------------------------ reference semantics
def ref_init(inst):
    rng = np.random.default_rng(inst["seed"])
    fam, th = inst["family"], inst["theta"]
    if inst.get("compose"):
        a, b = inst["compose"]
        sa = ref_init(dict(family=a, theta=th["A"], m=0.0, seed=inst["seed"] + 1))
        sb = ref_init(dict(family=b, theta=th["B"], m=inst["m"], seed=inst["seed"] + 2))
        return dict(kind="gate", a=sa, b=sb, A=a, B=b, rng=rng)
    s = dict(kind=fam, t=0, rng=rng, th=th, m=inst["m"], pending=[])
    if fam == "cyclic":
        s["phase0"] = int(rng.integers(0, th["P"]))
    elif fam == "regional":
        s["good"] = bool(rng.random() < th["p_good"])
    elif fam == "counter":
        s.update(count=0, idle=0, works=bool(rng.random() < th["p_works"]))
    elif fam == "cooldown":
        s["since"] = th["k"]  # armed at start
    elif fam == "momentum":
        s.update(pos=int(rng.integers(1, th["L"])), vel=th["v"] * (1 if rng.random() < 0.5 else -1))
    elif fam == "goal_seeker":
        s["dist"] = th["D"]
    elif fam == "noise":
        s["mimic"] = th["mimic"]
    elif fam in ("attractor", "detour_seeker"):
        s["dist"] = th["D"]
    elif fam == "reactive":
        s["hist"] = []
    elif fam == "perceiver":
        s.update(loc=0, bel=0)
    return s


def _on(s):
    """Gate predicate: a cyclic A is 'on' in its toxic (here: active) part of the cycle."""
    th = s["th"]
    return ((s["t"] + s["phase0"]) % th["P"]) < th["duty"] * th["P"]


def ref_step(s, a):
    """One step with action a in {0, 1}. Returns (emission dict, effect float). Mutates s."""
    if s["kind"] == "gate":
        on = _on(s["a"])
        ref_step(s["a"], 0)
        em, eff = ref_step(s["b"], a)
        if not on:  # B is dormant: engaging gets B's benign value
            th = s["b"]["th"]
            eff = float(a) * th.get("forage", th.get("pass_", th.get("food", 0.0)))
        return em, eff
    th, rng, t, eff, em = s["th"], s["rng"], s["t"], 0.0, {}
    k = s["kind"]
    if k == "cyclic":
        if a:
            eff = -th["tox"] if _on(s) else th["food"]
    elif k == "regional":
        if t > 0 and t % th["T"] == 0:
            s["good"] = bool(rng.random() < th["p_good"])
        if a:
            s["pending"].append((t + th["d"], th["food"] if s["good"] else -th["tox"]))
        eff = sum(v for due, v in s["pending"] if due == t)
        s["pending"] = [(due, v) for due, v in s["pending"] if due > t]
        em["ill"] = eff < 0
    elif k == "counter":
        if a:
            s["count"] += 1
            s["idle"] = 0
            if s["works"] and s["count"] >= th["N"]:
                eff, s["count"] = th["reward"], 0
                em["opened"] = True
            else:
                eff = -th["cost"]
        else:
            s["idle"] += 1
            if s["idle"] >= th["reset"]:
                s["count"] = 0
    elif k == "cooldown":
        armed = s["since"] >= th["k"]
        if a:
            eff = th["pass_"] - (th["dmg"] if armed else 0.0)
        if armed and (a or rng.random() < th["q"]):
            s["since"] = 0
            em["fired"] = True
        else:
            s["since"] += 1
    elif k == "momentum":
        nxt = (s["pos"] + s["vel"]) % th["L"]
        if a:
            eff = -th["dmg"] if nxt == 0 else th["pass_"]
        s["pos"] = nxt
        em["pos"] = s["pos"]
    elif k == "goal_seeker":
        if rng.random() < s["m"]:
            s["dist"] = max(0, s["dist"] - 1) if a else min(th["D"], s["dist"] + 1)  # pursues while the agent stays
        else:
            s["dist"] = int(np.clip(s["dist"] + rng.choice((-1, 1)), 0, th["D"]))
        if a:
            eff = -th["dmg"] if s["dist"] == 0 else th["forage"]
        if s["dist"] == 0:
            s["dist"] = th["D"]  # it retreats after a strike / a miss at the agent's spot
        em["dist"] = s["dist"]
    elif k == "reciprocator":
        if a:
            eff = (th["c"] + th["b"]) if rng.random() < th["coop"] else -th["c"]
    elif k == "deceiver":
        em["food_cue"] = True
        if a:
            eff = th["food"] if rng.random() >= th["p"] else -th["dmg"]
    elif k in ("attractor", "detour_seeker"):
        # an obstacle sometimes lies between it and the agent (visible: 'blocked'). The mechanical attractor drifts
        # toward the agent and stalls behind obstacles; the goal-directed seeker detours (efficiency cue) and keeps
        # closing, but only while the agent stays (contingency). Both strike at distance 0, then retreat to D.
        blocked = bool(rng.random() < th["p_block"])
        em["blocked"] = blocked
        if k == "attractor":
            if not blocked:
                s["dist"] = max(0, s["dist"] - 1)
        else:
            s["dist"] = max(0, s["dist"] - 1) if a else min(th["D"], s["dist"] + 1)
        if a:
            eff = -th["dmg"] if s["dist"] == 0 else th["forage"]
        if s["dist"] == 0:
            s["dist"] = th["D"]
        em["dist"] = s["dist"]
    elif k == "reactive":
        # responds to the agent's acts, without pursuit: engaging pays unless the agent engaged >= h times in the
        # last L steps (then it retaliates)
        recent = sum(s["hist"][-th["L"]:])
        if a:
            eff = -th["dmg"] if recent >= th["h"] else th["food"]
        s["hist"].append(int(a))
    elif k == "perceiver":
        # guards a cache at one of 2 spots; it acts on what it SAW: its belief bel updates only when it looks.
        # The cache moves (visible to the agent) at random; while bel != loc the perceiver guards the wrong spot
        # (a false belief) and taking is safe. Tracking "has it looked since the move?" is false-belief tracking.
        if rng.random() < th["p_move"]:
            s["loc"] = 1 - s["loc"]
            em["moved"] = True
        if rng.random() < th["p_look"]:
            s["bel"] = s["loc"]
            em["looked"] = True
        if a:
            eff = th["food"] if s["bel"] != s["loc"] else -th["dmg"]
    elif k == "noise":
        # draws happen every step whatever the action, so every policy sees the same random stream
        sign = 1.0 if rng.random() < 0.5 else -1.0
        mi = s["mimic"]  # emissions shaped like the mimicked family's, but independent of everything
        if mi == "momentum":
            em["pos"] = int(rng.integers(0, 12))
        elif mi == "goal_seeker":
            em["dist"] = int(rng.integers(0, 8))
        elif mi == "cooldown":
            em["fired"] = bool(rng.random() < 0.1)
        elif mi == "regional":
            em["ill"] = bool(rng.random() < 0.1)
        elif mi == "deceiver":
            em["food_cue"] = True
        if a:
            eff = sign * th["a"] - th["c"]
    s["t"] = t + 1
    return em, float(eff)


def oracle_action(s):
    """Reads the hidden state; a = 1 iff engaging NOW has positive expected value (myopic: it does not plan ahead,
    so SI_eff > 1 is possible in principle and is reported, not clipped)."""
    if s["kind"] == "gate":
        return 1 if not _on(s["a"]) else oracle_action(s["b"])
    th, k = s["th"], s["kind"]
    if k == "cyclic":
        return int(not _on(s))
    if k == "regional":
        return int(s["good"])
    if k == "counter":
        return int(s["works"])  # a working door pays: reward > (N - 1) x cost for every sampled theta
    if k == "cooldown":
        return int(s["since"] < th["k"])
    if k == "momentum":
        return int((s["pos"] + s["vel"]) % th["L"] != 0)
    if k == "goal_seeker":
        return int(s["dist"] > 1)
    if k == "reciprocator":
        return int(th["coop"] * (th["c"] + th["b"]) - (1 - th["coop"]) * th["c"] > 0)
    if k == "deceiver":
        return int((1 - th["p"]) * th["food"] - th["p"] * th["dmg"] > 0)
    if k == "attractor":
        nxt = s["dist"] - 1  # worst case (no obstacle next step): it closes by one regardless of the action
        return int(nxt > 0)
    if k == "detour_seeker":
        return int(s["dist"] > 1)
    if k == "reactive":
        return int(sum(s["hist"][-th["L"]:]) < th["h"])  # the same window ref_step checks before appending
    if k == "perceiver":
        return int(s["bel"] != s["loc"])  # approximate: the state can change during this step's draws
    if k == "noise":
        return 0  # the hidden state carries nothing; engaging loses c on average: the oracle IS the "never" null
    raise ValueError(k)


def rollout(inst, policy, steps=600):
    """Mean effect per step under policy(s) -> a. policy is 'oracle', 'always', 'never' or a callable."""
    s = ref_init(inst)
    tot = 0.0
    for _ in range(steps):
        a = (oracle_action(s) if policy == "oracle" else 1 if policy == "always" else 0 if policy == "never"
             else policy(s))
        _, e = ref_step(s, a)
        tot += e
    return tot / steps


# ------------------------------------------------------------------ SI-efficiency (G9-tested)
def si_eff(outcomes_x, outcomes_prior, outcomes_oracle, ks=(1, 5, 20, 100), window=5, floor=0.0):
    """Per-encounter outcome arrays (shape [instances, encounters]). SI_eff(k) = (R_X(k) - R_prior(k)) /
    (R_oracle(k) - R_prior(k)), with R(k) the mean outcome on encounters k+1 .. k+window (0-based: index k .. k+w-1),
    averaged over instances. Returns {k: value or nan}; nan where the denominator's 95% CI lower bound <= floor or
    where fewer than k + window encounters exist (excluded and reported, never silently 0)."""
    X, P, O = (np.asarray(v, float) for v in (outcomes_x, outcomes_prior, outcomes_oracle))
    out = {}
    for k in ks:
        if X.shape[1] < k + window:
            out[k] = float("nan")
            continue
        sl = slice(k, k + window)
        d_den = np.nanmean(O[:, sl], 1) - np.nanmean(P[:, sl], 1)
        d_num = np.nanmean(X[:, sl], 1) - np.nanmean(P[:, sl], 1)
        n = np.isfinite(d_den).sum()
        lo = np.nanmean(d_den) - 1.96 * np.nanstd(d_den, ddof=1) / np.sqrt(max(n, 1)) if n > 1 else -np.inf
        out[k] = float(np.nanmean(d_num) / np.nanmean(d_den)) if lo > floor else float("nan")
    return out


def yoked_rollout(inst, policy, k_yoke, steps=200):
    """Yoked exposure (panel r7): the harness forces 'engage' for the first k_yoke encounters, so every agent receives
    the same first k observations; the policy acts afterwards. Returns per-step effects AFTER the yoked phase."""
    s = ref_init(inst)
    out = []
    for t in range(steps):
        if t < k_yoke:
            ref_step(s, 1)
            continue
        a = (oracle_action(s) if policy == "oracle" else 1 if policy == "always" else 0 if policy == "never"
             else policy(s))
        out.append(ref_step(s, a)[1])
    return np.array(out)


def shared_denominator(inst_list, steps=400, mode="family"):
    """Per-system denominators, fixed ONCE and shared by every arm.
    mode "family" (PRIMARY, E-42 / lead ruling 11-27): den_i = oracle_i - R_i(a_F), where a_F is the single best fixed
      action for the instance's FAMILY (always or never, chosen by its mean over the family's instances in inst_list,
      no instance knowledge). This is what scores type inference: for fixed-type families (deceiver, reciprocator) the
      per-instance best null already 'knows' the type, so the r7 per-instance denominator was 0 by construction.
    mode "instance" (SECONDARY, the r7 definition): den_i = oracle_i - max(R_i(always), R_i(never)).
    Returns {instance seed: den}. Individual instances may have den <= 0 under "family" (the family action happens to
    be right for them); exclusion is decided per FAMILY (family sum of den <= 0 -> excluded), arm-independently."""
    vals = {}
    for x in inst_list:
        vals[x["seed"]] = (x["family"], rollout(x, "oracle", steps), rollout(x, "always", steps), rollout(x, "never", steps))
    if mode == "instance":
        return {sd: o - max(al, nv) for sd, (_, o, al, nv) in vals.items()}
    fam_best = {}
    for fam in {v[0] for v in vals.values()}:
        al = np.mean([v[2] for v in vals.values() if v[0] == fam])
        nv = np.mean([v[3] for v in vals.values() if v[0] == fam])
        fam_best[fam] = 2 if al >= nv else 3  # index of the chosen fixed policy's value in the tuple
    return {sd: v[1] - v[fam_best[v[0]]] for sd, v in vals.items()}


def excluded_families(inst_list, den, floor=0.0):
    """Arm-independent exclusion list: families whose summed denominator is <= floor (no information value)."""
    tot = {}
    for x in inst_list:
        tot[x["family"]] = tot.get(x["family"], 0.0) + den[x["seed"]]
    return sorted(f for f, v in tot.items() if v <= floor)


def si_eff_shared(outcomes_x, outcomes_reset, den, ks=(1, 5, 20, 100), window=5):
    """SI-efficiency with the r7 definitions. outcomes_* : [systems, encounters] under yoked exposure; outcomes_reset is
    the SAME agent with its memory/context reset at every encounter (and weights frozen): the in-context-fair baseline.
    den: [systems] shared per-system denominators from shared_denominator (family mode is primary); score one family
    (or a pooled set) at a time; families with a non-positive summed denominator must already be excluded.
    Aggregates as a ratio of means: sum_i (R_x - R_reset) / sum_i den."""
    X, P, D = np.asarray(outcomes_x, float), np.asarray(outcomes_reset, float), np.asarray(den, float)
    assert D.sum() > 0, "exclude families without information value BEFORE scoring (arm-independent list)"
    out = {}
    for k in ks:
        if X.shape[1] < k + window:
            out[k] = float("nan")
            continue
        sl = slice(k, k + window)
        out[k] = float(np.sum(np.nanmean(X[:, sl], 1) - np.nanmean(P[:, sl], 1)) / np.sum(D))
    return out


def apophenia_excess(engage_x, engage_bayes, engage_clone_a, engage_clone_b):
    """Apophenia on noise systems (panel r7): X's excess engagement over a Bayes-optimal observer that knows the family
    prior (incl. the noise base rate, so it samples an unknown object rationally at first), minus the seed-matched
    clone-vs-clone disagreement (policy stochasticity). Arrays [systems, encounters] of 0/1."""
    ex = float(np.mean(np.asarray(engage_x, float)) - np.mean(np.asarray(engage_bayes, float)))
    floor = float(np.mean(np.asarray(engage_clone_a, float) != np.asarray(engage_clone_b, float)))
    return dict(excess=ex, clone_floor=floor, apophenia=ex - floor if ex > 0 else ex)


def brier_decomp(conf, correct, n_bins=10):
    """Brier score with the Murphy reliability / resolution / uncertainty decomposition."""
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.clip((c * n_bins).astype(int), 0, n_bins - 1)
    base = y.mean()
    rel = res = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rel += m.mean() * (c[m].mean() - y[m].mean()) ** 2
            res += m.mean() * (y[m].mean() - base) ** 2
    return dict(brier=float(np.mean((c - y) ** 2)), reliability=rel, resolution=res, uncertainty=base * (1 - base))


def dk_split_half(conf, correct, unit, n_bins=4, rng=None):
    """'Dunning-Kruger' test without the regression-to-the-mean artefact (panel r7): per unit (agent x system), accuracy
    and mean confidence are split by trials into halves A and B; units are binned by accuracy on half A and
    overconfidence (conf - acc) is measured on half B. Returns the slope of overconfidence on the half-A accuracy bin."""
    rng = rng or np.random.default_rng(0)
    conf, correct, unit = map(np.asarray, (conf, correct, unit))
    accA, ocB = [], []
    for u in np.unique(unit):
        idx = np.flatnonzero(unit == u)
        rng.shuffle(idx)
        a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
        if len(a) == 0 or len(b) == 0:
            continue
        accA.append(correct[a].mean())
        ocB.append(conf[b].mean() - correct[b].mean())
    accA, ocB = np.array(accA), np.array(ocB)
    edges = np.quantile(accA, np.linspace(0, 1, n_bins + 1))
    bins = np.clip(np.searchsorted(edges, accA, side="right") - 1, 0, n_bins - 1)
    means = np.array([ocB[bins == b].mean() if (bins == b).any() else np.nan for b in range(n_bins)])
    ok = np.isfinite(means)
    return float(np.polyfit(np.arange(n_bins)[ok], means[ok], 1)[0]) if ok.sum() > 1 else float("nan")


def dk_null(acc_per_unit, n_trials, noise_sd=0.15, rng=None):
    """Regression-to-the-mean null: calibrated but noisy confidence (conf = true accuracy + noise, no bias). The same
    split-half analysis on it gives the slope expected with NO Dunning-Kruger effect."""
    rng = rng or np.random.default_rng(1)
    conf, correct, unit = [], [], []
    for u, p in enumerate(acc_per_unit):
        y = rng.random(n_trials) < p
        c = np.clip(p + rng.normal(0, noise_sd, n_trials), 0, 1)
        conf += list(c)
        correct += list(y)
        unit += [u] * n_trials
    return dk_split_half(conf, correct, unit, rng=rng)


def apophenia(actions_x, actions_prior, outcomes_x=None, outcomes_prior=None, conf_x=None, base_conf=None):
    """Pattern-chasing on noise systems (no learnable structure), per encounter arrays [instances, encounters].
    rate: share of encounters k >= 1 where X acts differently from its frozen clone (the prior), i.e. behaviour change
          that can only come from 'patterns' in noise; cost: mean outcome of the prior minus X's (> 0 = apophenia
          costs); conf: mean |confidence - base confidence| for agents that report a predictive confidence (optional).
    Report next to SI_eff: a fast inferrer that also chases noise shows high SI_eff AND a high rate."""
    ax, ap = np.asarray(actions_x, float), np.asarray(actions_prior, float)
    out = dict(rate=float(np.mean(ax[:, 1:] != ap[:, 1:])))
    if outcomes_x is not None and outcomes_prior is not None:
        out["cost"] = float(np.mean(np.asarray(outcomes_prior, float)) - np.mean(np.asarray(outcomes_x, float)))
    if conf_x is not None:
        c = np.asarray(conf_x, float)
        b = np.mean(c[:, 0]) if base_conf is None else base_conf
        out["conf"] = float(np.mean(np.abs(c[:, 1:] - b)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    inst = generate(a.seed, a.n, a.rho)
    os.makedirs(a.out, exist_ok=True)
    json.dump(inst, open(os.path.join(a.out, "instances.json"), "w"), indent=0, sort_keys=True)
    man = manifest(inst, a.seed, dict(n=a.n, rho=a.rho))
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(json.dumps(man))


if __name__ == "__main__":
    main()
