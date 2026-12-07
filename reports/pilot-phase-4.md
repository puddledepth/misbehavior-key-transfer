# Phase 4 (pilot): maps between models

All results describe the 4-bit (NF4) models. Anchors: neutral sentences as assistant turns in each model's chat template; 5000 fit anchors.

| pair | layers | scale | held-out cos: rotation / ridge / shuffled / random | coverage | stability (Gate 3) | cos with receiver's own: rot / ridge / ridge probe / shuffled | cos(text, own) |
|---|---|---|---|---|---|---|---|
| A->B | 12->12 | 1.554 | 0.654 / 0.728 / -0.015 / -0.000 | 7.22 | 0.554 **pass** | +0.138 / +0.187 / +0.140 / +0.004 | +0.535 |
| B->A | 12->12 | 0.644 | 0.654 / 0.782 / -0.010 / -0.002 | 13.13 | 0.533 **pass** | +0.138 / +0.213 / +0.127 / +0.022 | +0.445 |
| A->C | 12->11 | 7.880 | 0.677 / 0.768 / -0.013 / 0.001 | 7.22 | 0.573 **pass** | +0.184 / +0.245 / +0.201 / -0.009 | +0.485 |
| B->C | 12->11 | 5.078 | 0.633 / 0.754 / -0.013 / 0.001 | 13.13 | 0.554 **pass** | +0.290 / +0.377 / +0.305 / +0.019 | +0.900 |

Chain A->B->C: cosine with the direct A->C map +0.833; with C's own direction +0.178.

Gate 3 rule (proposed): stability >= 0.5. Cosine with the receiver's own direction is reported, not a pass mark.
