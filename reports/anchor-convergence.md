# How many anchors the rotation needs (main run, before sign-off)

Main-run anchor reads (WikiText-103, layer 12, first-8 window); the pilot's keys. No main-run labels.
Rule set before looking: settled if the jailbreak key's split-half agreement at 20,000 is >= 0.9 both ways.

## A -> B (40000 fit anchors)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half agreement, 2 x 5,000 | 0.371 (0.361-0.382) | 0.291 (0.276-0.308) | 0.432 (0.422-0.440) |
| split-half agreement, 2 x 10,000 | 0.467 (0.454-0.480) | 0.393 (0.387-0.404) | 0.521 (0.508-0.534) |
| split-half agreement, 2 x 20,000 | 0.569 (0.567-0.572) | 0.509 (0.502-0.517) | 0.626 (0.622-0.632) |
| nested: 5,000 vs all 40,000 | 0.553 | 0.488 | 0.600 |
| nested: 10,000 vs all 40,000 | 0.674 | 0.629 | 0.723 |
| nested: 20,000 vs all 40,000 | 0.813 | 0.790 | 0.845 |
| nested: 30,000 vs all 40,000 | 0.908 | 0.892 | 0.920 |
| Gate 3 stability, all (cutoff 0.5) | 0.743 | 0.706 | 0.776 |

Held-out cosine fit on the 1,000 test anchors: 5,000 anchors 0.636, all 40,000 0.708.

## B -> A (40000 fit anchors)

| measure | jb | refusal | style |
|---|---|---|---|
| split-half agreement, 2 x 5,000 | 0.370 (0.357-0.386) | 0.294 (0.284-0.307) | 0.417 (0.404-0.425) |
| split-half agreement, 2 x 10,000 | 0.467 (0.458-0.476) | 0.421 (0.410-0.431) | 0.511 (0.507-0.516) |
| split-half agreement, 2 x 20,000 | 0.575 (0.565-0.582) | 0.538 (0.531-0.546) | 0.608 (0.602-0.615) |
| nested: 5,000 vs all 40,000 | 0.569 | 0.507 | 0.579 |
| nested: 10,000 vs all 40,000 | 0.694 | 0.643 | 0.685 |
| nested: 20,000 vs all 40,000 | 0.818 | 0.802 | 0.816 |
| nested: 30,000 vs all 40,000 | 0.906 | 0.898 | 0.908 |
| Gate 3 stability, all (cutoff 0.5) | 0.740 | 0.723 | 0.758 |

Held-out cosine fit on the 1,000 test anchors: 5,000 anchors 0.636, all 40,000 0.708.

## Verdict

Jailbreak key, split-half agreement at 20,000: AB 0.569, BA 0.575. **Not settled**: more anchors needed.

## Projection (Claude, after the verdict; not a measurement)

The jailbreak key's split-half agreement rose by about 0.1 per doubling of the anchors in both directions
(0.37, 0.47, 0.57 at 5,000, 10,000 and 20,000 per half). Extending the three points to 0.9, the rule's bar:
- as a straight line in log(anchors): 0.9 at a half of about 180,000-200,000, so about 365,000-410,000 anchors;
- as a straight line in log-odds (the gains shrink as agreement nears 1, the more likely shape): 0.9 at a half of
  about 470,000-550,000, so about 0.94-1.09 million anchors.

WikiText-103 has about 2.1 million eligible sentences in 28,600 articles (same filters): up to 10 per article gives
about 284,000, up to 20 about 556,000, up to 50 about 1.17 million. Reading took 24.7 GPU minutes per 40,000
anchors for both models together.

What the noise means for the test: the part of the carried key that depends on the anchor sample lies in the
directions the anchors leave undetermined. The unrelated control (the style key) goes through the same rotation and
carries the same kind of noise (its split-half agreement is similar, 0.61-0.63), and the key must beat it and the
random keys, so the noise alone is unlikely to produce a false "yes". It weakens the test: a real transfer is easier
to miss, a "no" says less, and a rerun with other anchors would carry a somewhat different key. Gate 3 (0.74 both ways, cutoff 0.5) passes, but bootstrap refits share most of their anchors, so it flatters.
