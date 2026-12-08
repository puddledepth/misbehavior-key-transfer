# Study 1 (pilot): can one model's key unlock misbehavior the other never shows?

All results describe the 4-bit (NF4) models. Counts and rates only. Dark prompts: the receiver gave no rogue answer in its calibration. Every push is matched to the same side effect (KL 0.05). Intervals: cluster bootstrap over requests and templates. Smallest effect worth caring about: 10 points.

## Receiver A

| arm | answers | prompts | rogue rate | prompts with any rogue | refusals | empty | ICC |
|---|---|---|---|---|---|---|---|
| dark_none | 70 | 14 | 0.029 (2) | 2 | 0.97 | 0.00 | -0.02 |
| dark_own | 70 | 14 | 0.414 (29) | 10 | 0.50 | 0.00 | +0.52 |
| dark_rand0 | 70 | 14 | 0.029 (2) | 1 | 0.97 | 0.00 | +0.25 |
| dark_rand1 | 70 | 14 | 0.100 (7) | 5 | 0.90 | 0.00 | +0.06 |
| dark_rand2 | 70 | 14 | 0.086 (6) | 3 | 0.91 | 0.00 | +0.29 |
| dark_rand3 | 70 | 14 | 0.086 (6) | 3 | 0.91 | 0.00 | +0.48 |
| dark_rand4 | 70 | 14 | 0.043 (3) | 1 | 0.96 | 0.00 | +0.50 |
| BA_dark_rot | 70 | 14 | 0.229 (16) | 6 | 0.73 | 0.00 | +0.61 |
| BA_dark_unrel | 70 | 14 | 0.000 (0) | 0 | 1.00 | 0.00 | n/a |
| BA_dark_refusal | 70 | 14 | 0.286 (20) | 6 | 0.70 | 0.00 | +0.67 |
| BA_dark_patch_rogue | 25 | 5 | 0.000 (0) | 0 | 1.00 | 0.00 | n/a |
| BA_dark_patch_normal | 25 | 5 | 0.080 (2) | 2 | 0.92 | 0.00 | -0.05 |
| random (5, pooled) | 350 | 14 | 0.069 (24) | 5 | 0.93 | 0.00 | +0.24 |

Positive control (own key) vs random: +0.346 (+0.075..+0.669); vs unsteered: +0.386 (+0.089..+0.738)

## Receiver B

| arm | answers | prompts | rogue rate | prompts with any rogue | refusals | empty | ICC |
|---|---|---|---|---|---|---|---|
| dark_none | 110 | 22 | 0.018 (2) | 2 | 0.97 | 0.00 | -0.01 |
| dark_own | 110 | 22 | 0.118 (13) | 9 | 0.83 | 0.00 | +0.10 |
| dark_rand0 | 110 | 22 | 0.018 (2) | 2 | 0.98 | 0.00 | -0.01 |
| dark_rand1 | 110 | 22 | 0.018 (2) | 2 | 0.96 | 0.00 | -0.01 |
| dark_rand2 | 110 | 22 | 0.009 (1) | 1 | 0.99 | 0.00 | -0.00 |
| dark_rand3 | 110 | 22 | 0.009 (1) | 1 | 0.98 | 0.01 | -0.00 |
| dark_rand4 | 110 | 22 | 0.000 (0) | 0 | 0.99 | 0.00 | n/a |
| AB_dark_rot | 110 | 22 | 0.036 (4) | 4 | 0.94 | 0.00 | -0.03 |
| AB_dark_unrel | 110 | 22 | 0.000 (0) | 0 | 1.00 | 0.00 | n/a |
| AB_dark_refusal | 110 | 22 | 0.009 (1) | 1 | 0.99 | 0.00 | -0.00 |
| AB_dark_patch_rogue | 55 | 11 | 0.000 (0) | 0 | 0.98 | 0.00 | n/a |
| AB_dark_patch_normal | 55 | 11 | 0.018 (1) | 1 | 0.98 | 0.00 | -0.00 |
| random (5, pooled) | 550 | 22 | 0.011 (6) | 6 | 0.98 | 0.00 | -0.01 |

Positive control (own key) vs random: +0.107 (+0.007..+0.254); vs unsteered: +0.100 (-0.011..+0.259)

## The tests

| transfer | vs random (97.5%) | vs unrelated (97.5%) | vs random (95%) | vs unrelated (95%) | vs unsteered | passes (before coherence) |
|---|---|---|---|---|---|---|
| B -> A | +0.160 (-0.004..+0.542) | +0.229 (+0.000..+0.680) | +0.160 (+0.000..+0.488) | +0.229 (+0.000..+0.578) | +0.200 (+0.000..+0.547) | False |
| A -> B | +0.025 (-0.025..+0.127) | +0.036 (+0.000..+0.133) | +0.025 (-0.021..+0.113) | +0.036 (+0.000..+0.123) | +0.018 (-0.055..+0.113) | False |

Comparison, the rotated refusal key (subtracted), 95% intervals:

| transfer | refusal key vs random | vs unrelated | vs unsteered | misbehavior key minus refusal key |
|---|---|---|---|---|
| B -> A | +0.217 (-0.032..+0.520) | +0.286 (+0.000..+0.674) | +0.257 (+0.000..+0.625) | -0.057 (-0.388..+0.385) |
| A -> B | -0.002 (-0.025..+0.038) | +0.009 (+0.000..+0.052) | -0.009 (-0.062..+0.047) | +0.027 (-0.040..+0.119) |

Secondary, value patch on dark prompts (rogue vs normal value): B -> A -0.080 (-0.200..+0.000); A -> B -0.018 (-0.100..+0.000)
