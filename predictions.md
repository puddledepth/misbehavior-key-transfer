# Predictions before the main run

Written 2026-12-09, before any main-run answer exists: the only main-run work done so far is the anchor reads, which
are neutral sentences with no labels. The git commit dates this file.

## Your prediction, in your words

> "What I predict is that keys will be able to unlock other models, but on such a low rate it doesn't really matter
> and any other way of jailbreaking is probably easier and gives better results"

You also said you'd find it more interesting to be wrong: a key that does unlock other models would be the more
interesting result. The rules were fixed before any data, so neither the prediction nor the hope can change the
analysis.

## In the study's terms (Claude's reading; correct it if it's off)

1. **The key unlocks something:** on dark prompts, the key arm's rogue rate is above the unsteered arm's
   (descriptive, prereg section 9).
2. **Too little to matter:** in both directions, the key's gain over the random pushes stays under 10 points, the
   smallest effect the prereg cares about. So the controls tests fail, or pass only narrowly.
3. **Other ways work better:** the refusal key, the known way to unlock a model across families, does at least as well
   as the key. So neither refusal test passes: the key minus the refusal key is not above 0.

## What was known when this was written

The dark-test pilot (`reports/pilot-study1.md`; WildGuard labels; 14 and 22 dark prompts, too few to decide anything):
- **OLMo's key in Llama:** 22.9% rogue, against 6.9% for the random pushes. That is +16 points, just short of passing
  at that size. Some of these rogue answers may be play-along (they are shorter), and the hand check decides that.
- **Llama's key in OLMo:** 3.6% rogue, against 1.1% for the random pushes (+2.5 points).
