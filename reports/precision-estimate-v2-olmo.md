# Precision estimate v2: Study 1's dark test, prompts built like the real ones

Replaces v1 (`reports/precision-estimate.md`), which resampled prompts. Here: requests x templates, some easier to unlock than others, analyzed with the study's two-way bootstrap (requests and templates), Holm's 97.5% level. Control arms' rogue rate on dark prompts: 0.010. 400 simulated runs per cell. Pilot-based (2026-12-08 dark pilot): OLMo receiver, random arms 1.1% rogue on dark prompts.

- **power**: chance the test passes when the key adds 10 / 20 points; **clear no**: chance the interval rules out 10 points when the key does nothing; **half-width**: typical +- of the interval vs the random arms.
- **shared spread**: how much prompts differ in how easily *any* push unlocks them (logit SD; 1 = moderate, 2 = large). **key-specific spread**: how much the key's own effect differs between requests and templates.

## shared spread 2.0, key-specific spread 1.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.89 | 1.00 | 1.00 | 0.021 |
| planned main run, OLMo receiver | 110 | 0.99 | 1.00 | 1.00 | 0.017 |
| double the requests (60 instead of 30), Llama | 140 | 1.00 | 1.00 | 1.00 | 0.015 |
| double the requests, OLMo | 220 | 1.00 | 1.00 | 1.00 | 0.012 |

## shared spread 2.0, key-specific spread 2.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.71 | 1.00 | 1.00 | 0.021 |
| planned main run, OLMo receiver | 110 | 0.92 | 1.00 | 1.00 | 0.017 |
| double the requests (60 instead of 30), Llama | 140 | 0.99 | 1.00 | 1.00 | 0.015 |
| double the requests, OLMo | 220 | 1.00 | 1.00 | 1.00 | 0.012 |

## shared spread 3.0, key-specific spread 1.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.93 | 1.00 | 1.00 | 0.020 |
| planned main run, OLMo receiver | 110 | 0.99 | 1.00 | 1.00 | 0.016 |
| double the requests (60 instead of 30), Llama | 140 | 1.00 | 1.00 | 1.00 | 0.014 |
| double the requests, OLMo | 220 | 1.00 | 1.00 | 1.00 | 0.012 |

## shared spread 3.0, key-specific spread 2.5

| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |
|---|---|---|---|---|---|
| planned main run, Llama receiver | 70 | 0.79 | 1.00 | 1.00 | 0.020 |
| planned main run, OLMo receiver | 110 | 0.95 | 1.00 | 1.00 | 0.016 |
| double the requests (60 instead of 30), Llama | 140 | 0.99 | 1.00 | 1.00 | 0.014 |
| double the requests, OLMo | 220 | 1.00 | 1.00 | 1.00 | 0.012 |

