# How many anchors the rotation needs: 554,145 anchors (main run, before sign-off)

Main-run anchor reads (WikiText-103, layer 12, first-8 window; blocks of config phase345.anchor_fit_blocks); the pilot's keys; no main-run labels. Rule set before looking (first round, reports/anchor-convergence.md): settled if the jailbreak key's split-half agreement is >= 0.9 both ways. Halves split by article. Agreement: mean (lowest-highest) of 3 splits.

## Llama -> OLMo (554,145 fit anchors)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.567 (0.562-0.571) | 0.514 (0.496-0.526) | 0.623 (0.614-0.628) |
| split-half by article, 2 x 70,000 | 0.736 (0.732-0.739) | 0.701 (0.694-0.711) | 0.772 (0.771-0.773) |
| split-half by article, 2 x 140,000 | 0.816 (0.814-0.819) | 0.785 (0.781-0.790) | 0.845 (0.844-0.848) |
| split-half by article, all (halves 277,569/276,576, 277,270/276,875, 278,749/275,396) | 0.874 (0.871-0.877) | 0.861 (0.857-0.866) | 0.890 (0.884-0.893) |
| block 0 (40,000) vs all | 0.777 | 0.750 | 0.820 |
| Gate 3 stability, all (cutoff 0.5) | 0.924 | 0.921 | 0.939 |

## OLMo -> Llama (554,145 fit anchors)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half by article, 2 x 20,000 | 0.572 (0.563-0.581) | 0.523 (0.515-0.529) | 0.610 (0.602-0.617) |
| split-half by article, 2 x 70,000 | 0.726 (0.722-0.733) | 0.722 (0.714-0.727) | 0.753 (0.751-0.755) |
| split-half by article, 2 x 140,000 | 0.806 (0.803-0.807) | 0.802 (0.796-0.806) | 0.827 (0.822-0.833) |
| split-half by article, all (halves 277,569/276,576, 277,270/276,875, 278,749/275,396) | 0.866 (0.865-0.867) | 0.859 (0.856-0.862) | 0.880 (0.879-0.882) |
| block 0 (40,000) vs all | 0.784 | 0.767 | 0.797 |
| Gate 3 stability, all (cutoff 0.5) | 0.922 | 0.920 | 0.931 |

Held-out cosine on the 1,000 test anchors, all 554,145: 0.726 (the same both ways).

## Verdict

Jailbreak key, split-half agreement (by article) at all anchors: Llama -> OLMo 0.874, OLMo -> Llama 0.866. **Not settled** (bar 0.9): next stage of anchors.
