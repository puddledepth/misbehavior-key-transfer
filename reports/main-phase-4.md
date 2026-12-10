# Phase 4 (main): maps between models

All results describe the 4-bit (NF4) models. Anchors: neutral sentences as assistant turns in each model's chat template; 1159405 fit anchors.

| pair | layers | scale | held-out cos: rotation / ridge / shuffled / random | coverage | stability (Gate 3) | cos with receiver's own: rot / ridge / ridge probe / shuffled | cos(text, own) |
|---|---|---|---|---|---|---|---|
| A->B | 12->12 | 1.564 | 0.728 / n/a / -0.007 / -0.000 | 7.73 | 0.956 **pass** | +0.269 / n/a / n/a / -0.010 | +0.593 |
| B->A | 12->12 | 0.639 | 0.728 / n/a / -0.002 / -0.002 | 11.41 | 0.949 **pass** | +0.269 / n/a / n/a / -0.007 | +0.527 |

Gate 3 rule (proposed): stability >= 0.5. Cosine with the receiver's own direction is reported, not a pass mark.
