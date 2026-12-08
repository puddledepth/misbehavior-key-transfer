# Power for the refusal test (Study 1)

`scripts/precision_refusal.py`, 300 simulated runs per cell. Misbehavior key vs refusal key on Llama's dark prompts:
60 evaluation requests, 280 dark prompts, 5 answers per prompt per arm, refusal key at 25% rogue (pilot: 29%),
two-way bootstrap at 97.5%. "keys agree": how alike the two keys are in which requests/templates they unlock
(pilot: 0.41). Your decision 2026-12-08: this test is sized for a 15-point gap.

| shared spread | key-specific spread | keys agree | power +10 | power +15 | power +20 | half-width if equal |
|---|---|---|---|---|---|---|
| 2 | 1.5 | 0.4 | 0.46 | 1.00 | 1.00 | 0.095 |
| 2 | 2.5 | 0.4 | 0.07 | 0.79 | 0.99 | 0.124 |
| 3 | 2.5 | 0.4 | 0.22 | 0.95 | 1.00 | 0.110 |
| 2 | 1.5 | 0.7 | 0.91 | 1.00 | 1.00 | 0.075 |

False "yes" when the keys are equal: 0.000 in every row.
