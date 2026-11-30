"""Figures for "evidence_to_rule" (paper.md). Reads only the result tables in results/ (see README). Writes ../figs/fig{1,2,3}.png.
Numbers are the r13-revised ones: noise class excluded (E-47), item bootstrap / class-stratified bootstrap CIs as stored in the tables."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "results"); F = os.path.join(H, "..", "figs"); os.makedirs(F, exist_ok=True)
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"; S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
nn = json.load(open(os.path.join(R, "local_ladder_nonoise.json"))); rc = json.load(open(os.path.join(R, "frontier_recompute.json")))

# Fig 1: local models, outcome-only items without the noise class (6 classes, 92 items)
arms = [("A0", "zero-shot"), ("S", "+ statistics"), ("T", "+ own code"), ("TS", "+ list of\nright statistics"), ("FM14", "+ 14 class-matched\nexamples")]
models = [("oss_low", "gpt-oss 20B", S1), ("q30", "Qwen3 30B-A3B", S2), ("q8", "Qwen3 8B", S3)]
fig, ax = plt.subplots(figsize=(11, 4.6)); w = 0.26
for m, (tag, name, col) in enumerate(models):
    for j, (c, _) in enumerate(arms):
        k = f"{tag}|{c}"
        if k not in nn:
            continue
        v = nn[k]["without_noise"]["macro"]; lo, hi = nn[k]["without_noise"]["ci"]; x = j + (m - 1) * w
        ax.bar(x, v, w * 0.9, color=col, label=name if j == 0 else None, zorder=2); ax.errorbar(x, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=2, zorder=3)
ax.axhline(nn["stats_solver"]["without_noise"], color=INK, ls="--", lw=1.4); ax.text(4.45, nn["stats_solver"]["without_noise"] + 0.015, "solver given only the statistics", ha="right", fontsize=9)
ax.axhline(1 / 6, color=MUTED, ls=":", lw=1.2); ax.text(4.45, 1 / 6 - 0.045, "one constant answer (1/6)", ha="right", fontsize=8.5, color=MUTED)
ax.set_xticks(range(len(arms))); ax.set_xticklabels([l for _, l in arms]); ax.set_ylim(0, 1); ax.set_ylabel("macro accuracy (6 identifiable classes)")
ax.grid(axis="y", color=GRID, zorder=0); ax.legend(frameon=False, loc="upper center", ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_local_ladder.png"), dpi=160)

# Fig 2: frontier contrast on the ID items, original descriptions (A0) vs signal-free descriptions (D0), + pooled confidence AUROC
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw=dict(width_ratios=[1.7, 1]))
loc = [("q30", "Qwen3 30B"), ("q8", "Qwen3 8B"), ("oss_low", "gpt-oss 20B\n(low)"), ("oss_med", "gpt-oss 20B\n(medium)"), ("opus", "Claude Opus 5.5\n(effort low)")]
def val(t, k):
    o = rc.get(f"opus_{k}")
    if o is None: return None
    return o["macro"] if t == "opus" else (o["macro"] - rc[f"opus_minus_{t}_{k}"]["diff"] if f"opus_minus_{t}_{k}" in rc else None)
w = 0.38
for j, (t, lab) in enumerate(loc):
    for dx, k, col, name in ((-w / 2, "ID", S1, "A0: original descriptions (60 items)"), (w / 2, "D0_ID", S2, "D0: signal-free descriptions (56 items)")):
        v = val(t, k)
        if v is None: continue
        ax.bar(j + dx, v, w * 0.92, color=col, zorder=2, label=name if t == "opus" else None); ax.text(j + dx + (0.05 if t == "opus" else 0), v + 0.02, f"{v:.2f}", ha="left" if t == "opus" else "center", fontsize=8.5)
        if t == "opus":
            lo, hi = rc[f"opus_{k}"]["ci_item_boot"]; ax.errorbar(j + dx, v, [[v - lo], [hi - v]], color=INK, capsize=3, zorder=3)
ax.set_xticks(range(len(loc))); ax.set_xticklabels([l for _, l in loc], fontsize=9); ax.set_ylim(0, 1); ax.set_ylabel("macro accuracy, ID items")
ax.axhline(0.2, color=MUTED, ls=":", lw=1.2); ax.grid(axis="y", color=GRID, zorder=0); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("A. Same items per condition; open models without a D0 bar were not run under D0", loc="left", fontsize=9.5)
ks = [("A0_ID", "A0"), ("D0_ID", "D0")]; ks = [(k, n) for k, n in ks if f"auroc_pooled_{k}" in rc]
for j, (k, n) in enumerate(ks):
    a = rc[f"auroc_pooled_{k}"]; bx.bar(j, a["auroc"], 0.55, color=S1 if n == "A0" else S2, zorder=2)
    bx.errorbar(j, a["auroc"], [[a["auroc"] - a["ci"][0]], [a["ci"][1] - a["auroc"]]], color=INK, capsize=3, zorder=3); bx.text(j + 0.08, a["auroc"] + 0.01, f"{a['auroc']:.2f}", fontsize=9)
bx.axhline(0.5, color=MUTED, ls=":", lw=1.2); bx.set_xticks(range(len(ks))); bx.set_xticklabels([n for _, n in ks]); bx.set_ylim(0, 1.05)
bx.set_ylabel("AUROC of stated p (hit vs miss)"); bx.grid(axis="y", color=GRID, zorder=0); bx.set_title("B. Opus confidence, pooled (item bootstrap)", loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_frontier.png"), dpi=160)

# Fig 3: the selection-to-answer gap (gpt-oss 20B): targeting the right statistic more often does not raise accuracy (non-noise items)
import sys; sys.path.insert(0, os.path.join(H, "code")); from rubric import targets, errored
I = {it["id"]: it for it in json.load(open(os.path.join(H, "items", "items_out.json")))}
rows = [json.loads(l) for l in open(os.path.join(R, "per_item", "ladder_oss_low.jsonl")) if l.strip()]
P = {c: [r for r in rows if r["cond"] == c and r.get("code") and I[r["item"]]["label"] != "noise"] for c in ("T", "TS")}
comp = [float(np.mean([targets(r["code"], I[r["item"]]["label"]) for r in P[c]])) for c in ("T", "TS")]
ran = [float(np.mean([targets(r["code"], I[r["item"]]["label"]) and not errored(r.get("code_out")) for r in P[c]])) for c in ("T", "TS")]
acc = [nn["oss_low|T"]["without_noise"]["macro"], nn["oss_low|TS"]["without_noise"]["macro"]]
fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(2); w = 0.27
ax.bar(x - w, comp, w * 0.92, color=S3, label="program targets the true-class statistic", zorder=2)
ax.bar(x, ran, w * 0.92, color=S2, label="... and runs without error", zorder=2)
ax.bar(x + w, acc, w * 0.92, color=S1, label="names the rule (macro, 6 classes)", zorder=2)
for xi, v in list(zip(x - w, comp)) + list(zip(x, ran)) + list(zip(x + w, acc)):
    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(["writes its own code (T)", "+ list of discriminating\nstatistics (TS)"]); ax.set_ylim(0, 1)
ax.grid(axis="y", color=GRID, zorder=0); ax.legend(frameon=False, loc="upper left", fontsize=9); ax.set_ylabel("share")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig3_selection_gap.png"), dpi=160)
print("figures written to", os.path.abspath(F))
