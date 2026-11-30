# Reproduction package: "Sufficient evidence, missing rule" (paper.md)

AI-generated research by Claude (Anthropic) research agents, directed by SavoryTuna (a pseudonymous online handle). Pre-registered, not peer-reviewed; see the paper's epistemic-status header. License: CC BY 4.0 (`../LICENSE`).

**Check every number in the paper:** run `python reproduce_numbers.py`.
- **Requirements:** numpy only.
- **Determinism:** all resampling is seeded.
- **What it does:** recomputes each figure from `items/` and `results/per_item/` and prints it by paper section.
- **Expected output:** `results/reproduce_numbers_output.txt`.

**Frozen package.** `../MANIFEST.sha256` lists the sha256 of every file in this folder and of the paper, figures and licence. Check it with `sha256sum -c MANIFEST.sha256` (run from the paper folder).

## Layout
| path | content |
|---|---|
| `reproduce_numbers.py` | **runs from this folder**: prints every number in paper.md, recomputed from the per-item files |
| `items/items_out.json` | the 124 outcome-only items (trace text as shown, label, category, reference-solver output). Claims use the 92 non-noise items. |
| `items/exemplars_*.json` | labelled example traces for the F16 / F16b / FM14 conditions (F4 / F8 = first 4 / 8 of F16) |
| `prompts.md` | verbatim prompts for every condition, rendered for item 0, including D0 (signal-free descriptions) |
| `prereg/` | the pre-registrations these results come from, verbatim, plus `HASHES.txt` (append-only sha256 log; the last line per file matches the shipped file) |
| `code/zoo_ref.py` | system zoo: generator + reference simulator (family semantics) |
| `code/llm_items.py`, `code/llm_items_e2.py` | item construction (zoo seed 777001, rollout seeds 990000 + id) and the reference GRU solver / identifiability |
| `code/llm_ladder.py`, `code/llm_run.py` | prompt construction (DESC = original family descriptions; DESC_SF = signal-free, condition D0), Ollama runner, sandboxed code round, scoring |
| `code/rubric.py` | the regex rubric over program text (§4.2), shared by `reproduce_numbers.py` and `make_figures.py` |
| `code/ladder_stats_solver.py`, `code/ladder_stats_solver_pred.py` | statistics-only MLP ceiling (the 81 numbers shown in condition S) and its per-item predictions |
| `code/ladder_baselines.py`, `code/ladder_nonoise.py`, `code/ladder_tcode.py`, `code/ladder_calib.py` | answer-prior baselines, no-noise recompute, program rubric, batch calibration |
| `code/frontier_cli.py` | Claude Code CLI harness (no tools, neutral system prompt, effort flag); set CLAUDE_EXE / FRONTIER_CAP_USD |
| `code/recompute_frontier.py` | **runs from this folder**: Opus vs open models on the ID items under A0 and D0 (paired permutation, Holm, AUROCs) |
| `code/llm_sweep.py` | tool-reliability sweep (secondary result) |
| `make_figures.py` | **runs from this folder**: ../figs/fig1-3 from results/ |
| `results/*.json` | result tables (`calib.json` = batch calibration; `frontier_recompute.json` is rewritten by the scripts) |
| `results/per_item/ladder_*.jsonl` | open-model answers, all conditions; `ladder_oss_low_with_TS_replicates.jsonl` holds the 3 TS replicates |
| `results/per_item/ladder_*_d0.jsonl` | open-model answers under D0 (gpt-oss 20B low, Qwen3 30B, Qwen3 8B) |
| `results/per_item/claude_cli.jsonl`, `claude_cli_d0.jsonl` | Claude answers (A0 and the withdrawn subsets; D0, 56 of 60 ID items before the cap) |
| `results/per_item/agentic_*.jsonl` | agentic loop. `arm`: AGF = may run code over several rounds; AGM = AGF + "simulate each candidate rule and score" hint; AGX = AGM with >= 2 code runs enforced |
| `results/per_item/sweep_*.jsonl`, `stats_solver_predictions.json`, `opus_gate_explanations.jsonl` | tool-trust sweep rows, MLP predictions, Opus's three gate explanations |

## Notes
- **Self-contained:** `reproduce_numbers.py`, `recompute_frontier.py` and `make_figures.py`. The other scripts are the exact code used; they expect the original run layout (`runs/...`) and a local Ollama, and document the procedure.
- **`noise` artefact:** the class has an undescribed generator artefact (fixed +0.95/-1.05 values; paper §5.1). All claims exclude it.
- **Description confound:** the original family descriptions promise signals that the outcome-only traces never show (paper §5.2). Condition D0 is the control.
- **Requirements:** Python 3.11+, numpy, torch (solvers), matplotlib (figures); Ollama for open-model runs; the Claude Code CLI for frontier runs.
