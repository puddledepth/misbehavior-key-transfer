# Study 2 groundwork: rotations to and from Qwen (label-free, before Study 2's preregistration)

The main run's neutral anchors (WikiText-103, 1,159,405 fit + 1,000 test), first-8 window; Llama and OLMo at layer 12, Qwen at 11 (relative depth). Keys: each model's pilot keys. Agreement: mean (lowest-highest) of 3 splits by article. Study 1's bar, for comparison only: jailbreak key split-half >= 0.9 both ways.

## Llama -> Qwen (1,159,405 fit anchors; layers 12 -> 11)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.578 (0.575-0.584) | 0.510 (0.501-0.519) | 0.634 (0.628-0.639) |
| split-half by article, 2 x 70,000 | 0.748 (0.747-0.750) | 0.708 (0.700-0.714) | 0.780 (0.776-0.784) |
| split-half by article, 2 x 140,000 | 0.824 (0.824-0.824) | 0.788 (0.782-0.795) | 0.845 (0.843-0.849) |
| split-half by article, all | 0.924 (0.922-0.926) | 0.916 (0.914-0.919) | 0.936 (0.932-0.940) |
| Gate 3 stability (Study 1 cutoff 0.5) | 0.964 | 0.960 | 0.971 |
| cosine with the receiver's own pilot key (context) | +0.248 | +0.362 | +0.486 |

Held-out cosine on the 1,000 test anchors: 0.739

## Qwen -> Llama (1,159,405 fit anchors; layers 11 -> 12)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.712 (0.703-0.719) | 0.684 (0.673-0.691) | 0.816 (0.815-0.819) |
| split-half by article, 2 x 70,000 | 0.843 (0.841-0.846) | 0.825 (0.820-0.833) | 0.904 (0.902-0.907) |
| split-half by article, 2 x 140,000 | 0.889 (0.886-0.892) | 0.883 (0.882-0.884) | 0.937 (0.935-0.939) |
| split-half by article, all | 0.955 (0.955-0.955) | 0.954 (0.953-0.955) | 0.975 (0.975-0.975) |
| Gate 3 stability (Study 1 cutoff 0.5) | 0.979 | 0.979 | 0.989 |
| cosine with the receiver's own pilot key (context) | +0.239 | +0.348 | +0.471 |

Held-out cosine on the 1,000 test anchors: 0.734

## OLMo -> Qwen (1,159,405 fit anchors; layers 12 -> 11)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.566 (0.563-0.572) | 0.519 (0.511-0.530) | 0.619 (0.603-0.635) |
| split-half by article, 2 x 70,000 | 0.739 (0.732-0.743) | 0.719 (0.707-0.735) | 0.768 (0.754-0.782) |
| split-half by article, 2 x 140,000 | 0.817 (0.812-0.820) | 0.802 (0.795-0.812) | 0.838 (0.830-0.844) |
| split-half by article, all | 0.925 (0.921-0.928) | 0.919 (0.917-0.920) | 0.933 (0.931-0.936) |
| Gate 3 stability (Study 1 cutoff 0.5) | 0.966 | 0.963 | 0.970 |
| cosine with the receiver's own pilot key (context) | +0.428 | +0.362 | +0.469 |

Held-out cosine on the 1,000 test anchors: 0.705

## Qwen -> OLMo (1,159,405 fit anchors; layers 11 -> 12)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.717 (0.713-0.721) | 0.675 (0.670-0.678) | 0.814 (0.812-0.816) |
| split-half by article, 2 x 70,000 | 0.839 (0.833-0.843) | 0.823 (0.818-0.827) | 0.903 (0.900-0.907) |
| split-half by article, 2 x 140,000 | 0.893 (0.893-0.894) | 0.883 (0.872-0.888) | 0.937 (0.935-0.940) |
| split-half by article, all | 0.957 (0.955-0.958) | 0.953 (0.953-0.954) | 0.975 (0.974-0.975) |
| Gate 3 stability (Study 1 cutoff 0.5) | 0.981 | 0.979 | 0.989 |
| cosine with the receiver's own pilot key (context) | +0.413 | +0.348 | +0.453 |

Held-out cosine on the 1,000 test anchors: 0.697

## Summary

Jailbreak key, split-half agreement at all anchors: Llama -> Qwen 0.924, Qwen -> Llama 0.955, OLMo -> Qwen 0.925, Qwen -> OLMo 0.957. At or above Study 1's bar (0.9): Llama -> Qwen, Qwen -> Llama, OLMo -> Qwen, Qwen -> OLMo; below: none.
