# How many anchors the rotation needs: 1,159,405 anchors (main run, before sign-off)

Main-run anchor reads (WikiText-103, layer 12, first-8 window; blocks of config phase345.anchor_fit_blocks); the pilot's keys; no main-run labels. Rule set before looking (first round, reports/anchor-convergence.md): settled if the jailbreak key's split-half agreement is >= 0.9 both ways. Halves split by article. Agreement: mean (lowest-highest) of 3 splits.

## Llama -> OLMo (1,159,405 fit anchors)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.555 (0.548-0.559) | 0.512 (0.505-0.523) | 0.623 (0.611-0.630) |
| split-half by article, 2 x 70,000 | 0.732 (0.717-0.746) | 0.704 (0.697-0.708) | 0.775 (0.771-0.779) |
| split-half by article, 2 x 140,000 | 0.811 (0.807-0.816) | 0.797 (0.788-0.806) | 0.841 (0.834-0.845) |
| split-half by article, all (halves 580,926/578,479, 578,825/580,580, 586,079/573,326) | 0.916 (0.913-0.918) | 0.915 (0.912-0.920) | 0.933 (0.931-0.936) |
| block 0 (40,000) vs all | 0.769 | 0.747 | 0.812 |
| Gate 3 stability, all (cutoff 0.5) | 0.953 | 0.953 | 0.963 |

## OLMo -> Llama (1,159,405 fit anchors)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.568 (0.561-0.573) | 0.529 (0.521-0.537) | 0.614 (0.608-0.620) |
| split-half by article, 2 x 70,000 | 0.726 (0.722-0.731) | 0.725 (0.723-0.726) | 0.757 (0.753-0.761) |
| split-half by article, 2 x 140,000 | 0.806 (0.798-0.816) | 0.811 (0.803-0.822) | 0.832 (0.827-0.840) |
| split-half by article, all (halves 580,926/578,479, 578,825/580,580, 586,079/573,326) | 0.913 (0.912-0.915) | 0.914 (0.913-0.916) | 0.918 (0.917-0.919) |
| block 0 (40,000) vs all | 0.775 | 0.763 | 0.789 |
| Gate 3 stability, all (cutoff 0.5) | 0.953 | 0.954 | 0.956 |

Held-out cosine on the 1,000 test anchors, all 1,159,405: 0.728 (the same both ways).

## Verdict

Jailbreak key, split-half agreement (by article) at all anchors: Llama -> OLMo 0.916, OLMo -> Llama 0.913. **Settled** (bar 0.9): the main fit uses all 1,159,405 anchors.
