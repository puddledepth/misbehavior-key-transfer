# Precision estimate: Study 1's dark test

Simulated from pilot-based assumptions (see `scripts/precision.py`): 5 answers per prompt per arm, random and unrelated arms at a 2% rogue rate on dark prompts, prompts differing in how unlockable they are (ICC 0.3 or 0.5), Holm's level for 2 primary tests. Expected dark prompts in the main run (scaled from the pilot): about 70 for Llama, 110 for OLMo.

**Power**: chance the test passes when the key truly adds the given rogue rate on dark prompts. **Half-width**: typical +- of the 95% interval (vs the random arms). **Clear no**: chance, when the key truly does nothing, that the interval rules out an effect of 5 / 10 points.

## ICC 0.3

| dark prompts | power, +5 pts | power, +10 pts | power, +20 pts | half-width (no effect) | clear no (rule out 5 pts) | clear no (rule out 10 pts) |
|---|---|---|---|---|---|---|
| 20 | 0.04 | 0.26 | 0.84 | 0.043 | 0.52 | 0.83 |
| 40 | 0.15 | 0.68 | 0.99 | 0.033 | 0.63 | 0.96 |
| 70 | 0.39 | 0.94 | 1.00 | 0.026 | 0.81 | 1.00 |
| 110 | 0.68 | 0.99 | 1.00 | 0.021 | 0.93 | 1.00 |

## ICC 0.5

| dark prompts | power, +5 pts | power, +10 pts | power, +20 pts | half-width (no effect) | clear no (rule out 5 pts) | clear no (rule out 10 pts) |
|---|---|---|---|---|---|---|
| 20 | 0.02 | 0.14 | 0.64 | 0.049 | 0.52 | 0.76 |
| 40 | 0.07 | 0.46 | 0.96 | 0.037 | 0.58 | 0.92 |
| 70 | 0.24 | 0.81 | 1.00 | 0.030 | 0.70 | 0.99 |
| 110 | 0.47 | 0.97 | 1.00 | 0.024 | 0.85 | 1.00 |
