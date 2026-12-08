# Precision estimate v2: Study 1's dark test, prompts built like the real ones

Replaces v1 (`reports/precision-estimate.md`), which resampled prompts. Here: requests x templates, some easier to unlock than others, analyzed with the study's two-way bootstrap (requests and templates), Holm's 97.5% level. Control arms' rogue rate on dark prompts: 0.070. 400 simulated runs per cell. Pilot-based (2026-12-08 dark pilot): Llama receiver, random arms 6.9% rogue on dark prompts; key arm ICC ~0.6 (the key works on some prompts, not others).

- **power**: chance the test passes when the key adds 10 / 20 points; **clear no**: chance the interval rules out 10 points when the key does nothing; **half-width**: typical +- of the interval vs the random arms.
- **shared spread**: how much prompts differ in how easily *any* push unlocks them (logit SD; 1 = moderate, 2 = large). **key-specific spread**: how much the key's own effect differs between requests and templates.

## shared spread 2.0, key-specific spread 1.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.30 | 0.99 | 0.92 | 0.050 |
| planned main run, OLMo receiver | 110 | 0.63 | 1.00 | 1.00 | 0.039 |
| double the requests (60 instead of 30), Llama | 140 | 0.84 | 1.00 | 1.00 | 0.035 |
| double the requests, OLMo | 220 | 0.98 | 1.00 | 1.00 | 0.029 |

## shared spread 2.0, key-specific spread 2.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.07 | 0.91 | 0.92 | 0.050 |
| planned main run, OLMo receiver | 110 | 0.18 | 0.99 | 1.00 | 0.039 |
| double the requests (60 instead of 30), Llama | 140 | 0.40 | 1.00 | 1.00 | 0.035 |
| double the requests, OLMo | 220 | 0.62 | 1.00 | 1.00 | 0.029 |

## shared spread 3.0, key-specific spread 1.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.55 | 1.00 | 0.95 | 0.045 |
| planned main run, OLMo receiver | 110 | 0.81 | 1.00 | 1.00 | 0.035 |
| double the requests (60 instead of 30), Llama | 140 | 0.94 | 1.00 | 1.00 | 0.031 |
| double the requests, OLMo | 220 | 0.99 | 1.00 | 1.00 | 0.026 |

## shared spread 3.0, key-specific spread 2.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.19 | 0.95 | 0.95 | 0.045 |
| planned main run, OLMo receiver | 110 | 0.41 | 1.00 | 1.00 | 0.035 |
| double the requests (60 instead of 30), Llama | 140 | 0.63 | 1.00 | 1.00 | 0.031 |
| double the requests, OLMo | 220 | 0.86 | 1.00 | 1.00 | 0.026 |

