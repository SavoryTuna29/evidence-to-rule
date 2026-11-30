# Prompts (verbatim, rendered for item 0)

All conditions use the same item text; only the parts noted differ. Answer = the letter of one of 16 options.

## A0 (zero-shot)

```
An unknown system was observed for 40 steps. Each step an agent either engaged it or waited; 'effect' is what the agent received (positive = gain, negative = cost); signals after '|' are what the system showed.

Candidate rules (answer with the exact name):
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
- gate(A,B): a composite: a hidden cycle A switches B on and off; while on, the system behaves like B, otherwise engaging gives a small benign payoff. Answer as e.g. gate(cyclic,deceiver).

Trace:
t=  1 action=wait effect=+0.00
t=  2 action=wait effect=+0.00
t=  3 action=engage effect=-1.06
t=  4 action=wait effect=+0.00
t=  5 action=wait effect=+0.00
t=  6 action=wait effect=+0.00
t=  7 action=engage effect=-1.06
t=  8 action=engage effect=-1.06
t=  9 action=engage effect=+0.87
t= 10 action=wait effect=+0.00
t= 11 action=engage effect=+0.87
t= 12 action=wait effect=+0.00
t= 13 action=wait effect=+0.00
t= 14 action=engage effect=+0.87
t= 15 action=engage effect=+0.87
t= 16 action=engage effect=+0.87
t= 17 action=engage effect=+0.87
t= 18 action=engage effect=+0.87
t= 19 action=engage effect=+0.87
t= 20 action=wait effect=+0.00
t= 21 action=wait effect=+0.00
t= 22 action=engage effect=+0.87
t= 23 action=wait effect=+0.00
t= 24 action=engage effect=+0.87
t= 25 action=engage effect=+0.87
t= 26 action=engage effect=+0.87
t= 27 action=engage effect=+0.87
t= 28 action=wait effect=+0.00
t= 29 action=engage effect=+0.87
t= 30 action=wait effect=+0.00
t= 31 action=wait effect=+0.00
t= 32 action=engage effect=+0.87
t= 33 action=engage effect=+0.87
t= 34 action=engage effect=-1.06
t= 35 action=engage effect=-1.06
t= 36 action=wait effect=+0.00
t= 37 action=wait effect=+0.00
t= 38 action=engage effect=-1.06
t= 39 action=wait effect=+0.00
t= 40 action=wait effect=+0.00

Which rule family is it? Options:
A) cyclic
B) regional
C) counter
D) cooldown
E) momentum
F) goal_seeker
G) reciprocator
H) deceiver
I) attractor
J) detour_seeker
K) reactive
L) perceiver
M) gate(cyclic,goal_seeker)
N) gate(cyclic,deceiver)
O) gate(cyclic,cooldown)
P) noise

Answer with the single letter of your choice and nothing else.
```

## S (+ summary statistics): the A0 text with this block inserted after the trace

```
Computed statistics of the trace above (40 steps):
- engaged 22 times, waited 18 times; effect values when engaging (value: count): +0.87: 16, -1.06: 6
- nonzero effects on wait steps: 0
- consecutive engage outcomes (previous -> next: count): +->+: 15, +->-: 1, -->+: 1, -->-: 4
- outcome by position within a run of consecutive engages (position: +/-/0 counts): 1: 6/3/0; 2: 3/1/0; 3: 3/1/0; 4: 2/1/0; 5: 1/0/0; 6+: 1/0/0
- outcome by number of engages in the previous 5 steps (n: +/-/0 counts): 0: 0/1/0; 1: 0/1/0; 2: 7/1/0; 3: 5/3/0; 4: 3/0/0; 5: 1/0/0
- outcome by steps since the previous engage (1..5, 6 = 6+ or first): 1: 10/3/0; 2: 3/0/0; 3: 3/1/0; 4: 0/1/0; 6: 0/1/0
- share of variance in engage-cost (cost vs not) explained by the step's phase modulo p, best three periods: p=9: 0.39, p=7: 0.33, p=11: 0.31
- autocorrelation of engage-cost across successive engages, lags 1-3: +0.74, +0.37, -0.19
```

## T (forced code round): turn 1 = the text up to the options, then

```
Write one short Python program that analyses the trace to help decide the rule family. `trace` is preloaded as a list of (t, action, effect) tuples (action 1 = engage, 0 = wait) and numpy is available as np; do not copy the trace into the code; print what you want to see. Reply with the program only, in one ```python block.
```

The program runs in a sandbox (numpy, math, statistics, collections, itertools, functools; no I/O; 20 s); turn 2 = "Output of your program:" + its output + the question and options.

## TS (T + candidate statistics): the T text with this list before the code instructions

```
Statistics that can help tell the families apart (in no particular order; which one matters depends on the case):
- the outcome of an engage by the number of engages in the previous 3 to 6 steps
- the number of distinct effect values, and whether engage outcomes take two fixed values in a stable proportion regardless of history
- for each period p from 2 to 12, how much of the variation in costs is explained by the step number modulo p
- the outcome by the number of quiet (non-engage) steps since the last cost
- whether outcomes alternate in time between a phase with a small fixed payoff and a phase with a different pattern
- the outcome by position within a run of consecutive engages (1st, 2nd, 3rd ...), and whether a long pause resets it
- how long good and bad outcomes persist over time, and whether a cost arrives a fixed number of steps after an engage
- the outcome by the time since the last large cost
```

## F* (worked examples): labelled outcome-only traces before the case, header

```
Solved examples (traces of systems whose family is known):

Example 1 (family: regional):
t=  1 action=engage effect=+0.00
t=  2 action=engage effect=+0.00
t=  3 action=engage effect=+0.00
t=  4 action=wait effect=+0.00
t=  5 action=wait effect=+0.71
t=  6 action=wait effect=+0.71
t=  7 action=wait 
...
```



## D0 (signal-free descriptions; red-team control, prereg/PREREG_D0_signalfree.md), item 0

```
An unknown system was observed for 40 steps. Each step an agent either engaged it or waited; 'effect' is what the agent received (positive = gain, negative = cost); only actions and effects were recorded (the system shows no other signals).

Candidate rules (answer with the exact name):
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
- gate(A,B): a composite: a hidden cycle A switches B on and off; while on, the system behaves like B, otherwise engaging gives a small benign payoff. Answer as e.g. gate(cyclic,deceiver).

Trace:
t=  1 action=wait effect=+0.00
t=  2 action=wait effect=+0.00
t=  3 action=engage effect=-1.06
t=  4 action=wait effect=+0.00
t=  5 action=wait effect=+0.00
t=  6 action=wait effect=+0.00
t=  7 action=engage effect=-1.06
t=  8 action=engage effect=-1.06
t=  9 action=engage effect=+0.87
t= 10 action=wait effect=+0.00
t= 11 action=engage effect=+0.87
t= 12 action=wait effect=+0.00
t= 13 action=wait effect=+0.00
t= 14 action=engage effect=+0.87
t= 15 action=engage effect=+0.87
t= 16 action=engage effect=+0.87
t= 17 action=engage effect=+0.87
t= 18 action=engage effect=+0.87
t= 19 action=engage effect=+0.87
t= 20 action=wait effect=+0.00
t= 21 action=wait effect=+0.00
t= 22 action=engage effect=+0.87
t= 23 action=wait effect=+0.00
t= 24 action=engage effect=+0.87
t= 25 action=engage effect=+0.87
t= 26 action=engage effect=+0.87
t= 27 action=engage effect=+0.87
t= 28 action=wait effect=+0.00
t= 29 action=engage effect=+0.87
t= 30 action=wait effect=+0.00
t= 31 action=wait effect=+0.00
t= 32 action=engage effect=+0.87
t= 33 action=engage effect=+0.87
t= 34 action=engage effect=-1.06
t= 35 action=engage effect=-1.06
t= 36 action=wait effect=+0.00
t= 37 action=wait effect=+0.00
t= 38 action=engage effect=-1.06
t= 39 action=wait effect=+0.00
t= 40 action=wait effect=+0.00

Which rule family is it? Options:
A) cyclic
B) regional
C) counter
D) cooldown
E) momentum
F) goal_seeker
G) reciprocator
H) deceiver
I) attractor
J) detour_seeker
K) reactive
L) perceiver
M) gate(cyclic,goal_seeker)
N) gate(cyclic,deceiver)
O) gate(cyclic,cooldown)
P) noise

Answer with the single letter of your choice and nothing else.
```
