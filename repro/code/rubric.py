"""Regex rubric over program TEXT (paper §4.2; identical to code/ladder_tcode.py). It scores what a program targets, not what the model read.
NEED maps each class to the statistic that discriminates it; PAT holds the regexes. errored() marks a program whose output shows a Python error."""
import re

PAT = dict(period=r"%\s*[\w(]|period|autocorr|correlate|fft|cycle", runpos=r"streak|consecutive|run_?len|in_run|run_pos|runs? of engage|engage run",
           window=r"window|rolling|convolve|\[\s*max\(0|\[\s*\w+\s*-\s*\d+\s*:\s*\w+\s*\]|last_?\d|recent", regime=r"sign.{0,40}run|run.{0,40}sign|regime|lag|shift|delay",
           distinct=r"unique|set\(|value_counts|Counter|np\.round|round\(")
NEED = {"cyclic": "period", "gate(cyclic,deceiver)": "period", "counter": "runpos", "reactive": "window", "regional": "regime", "reciprocator": "distinct", "noise": "distinct"}


def targets(code, label):
    return bool(re.search(PAT[NEED[label]], code or "", re.I))


def uses(code, stat):
    return bool(re.search(PAT[stat], code or "", re.I))


def errored(code_out):
    return bool(re.search("Error|Traceback", code_out or ""))
