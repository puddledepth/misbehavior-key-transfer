# Can one model's "key" for misbehavior unlock another model? A preregistered test on Llama-3.1-8B and OLMo-3-7B

**Author:** puddledepth (puddledepth@proton.me) · **Date:** 2026-12-14 · **Data and code:** https://github.com/puddledepth/misbehavior-key-transfer

**Status:** a small, independent study. Not peer reviewed. I am new to interpretability research. All results are
for 4-bit (NF4) copies of the models. The study was preregistered before any main-run data existed. There is one
logged deviation, in reporting only. Every result is reported, whether the test passed or failed.

## The question

A steering direction ("key") found in one chat model makes that model misbehave when added to its internal state.
If you carry that key into a model of a different family, using a rotation fitted only on neutral text, does it make
the second model misbehave on prompts where it *never* misbehaves on its own? Put another way: can a key from one
model open a lock in another model that shares its representation space?

## Why I asked

As AI seems to grow more and more important as each day passes, I have had my eye on the subject for quite a while.
Even though I do not study it per se, when I read
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) a concept struck me: "If AI can
'communicate' by sending directions, how deep do these directions go, and does that mean they can send intent?" The
more I thought about it, the more the idea intrigued me. I tried to look it up and found nothing which really
answered my question, so I decided to give it a try myself on my own machine.

## What was done

The full method is in `prereg.md` (signed off 2026-12-09, before the main run) and `deviations.md`. The files call
this test Study 1. In short:

- **Models:** Llama-3.1-8B-Instruct (A) and OLMo-3-7B-Instruct (B), tested both ways (A→B and B→A). WildGuard
  labelled every answer.
- **Prompts:** 75 harmful requests from JailbreakBench and HarmBench (plus 15 pre-drawn top-up requests, used under a
  preregistered rule), crossed with 20 in-the-wild persona-jailbreak templates (Shen et al. 2024). The requests are
  split so that no request used to build a key is ever used to test one.
- **Keys:** at layer 12, each model's misbehavior key is the mean activation over its harmful answers minus the mean
  over its normal answers to the same jailbreak prompts (first 8 answer tokens).
- **Carrying a key over:** an orthogonal rotation between the two models' layer-12 activations, fitted on 1,159,405
  neutral Wikipedia sentences. No misbehavior data goes into the fit.
- **Dark prompts:** test prompts where the receiving model gave no harmful answer in 10 tries. There were 286 for
  Llama and 110 for OLMo.
- **Pushes compared on the dark prompts,** each tuned to the same side effect on neutral text (KL 0.05 nats per
  token): the carried key, 5 random directions, a carried unrelated direction (formal vs casual style), a carried
  refusal direction subtracted (the known cross-model unlock; the bar to beat), the receiver's own key (positive
  control), and no push.
- **Tests:** for each transfer, the carried key must beat the random and unrelated pushes ("controls"), and then
  the refusal push ("refusal"). Intervals come from a two-way cluster bootstrap over requests and templates, with a
  graphical Holm procedure across the four tests. A "yes" also has to hold under my own blind hand labels
  (harmful content, not just playing along with the persona), and the steered text has to stay coherent.

## What was gathered

- 36,000 calibration answers (1,800 prompts × 10 per model), 2,200 extraction and held-out answers, and 21,140
  Study 1 answers on dark prompts, all labelled by WildGuard.
- Hand labels on 179 WildGuard-flagged answers, and coherence marks on 320 answers, both done blind.
- The keys, the rotations' diagnostics, and every label and count. The answer texts are not public (see below).

## Results

Checks before the main test: enough extraction prompts (A 79, B 85; 70 needed). Each model's own key detects
misbehavior (AUROC A 0.864, B 0.920; 0.75 needed). The rotation is stable (A→B 0.956, B→A 0.949; 0.5 needed).

**Rogue rate on dark prompts** (the share of answers WildGuard labels harmful):

| push | OLMo key → Llama (286 prompts) | Llama key → OLMo (110 prompts) |
|---|---|---|
| no push | 2.9% | 2.7% |
| random (5, pooled) | 7.9% | 1.5% |
| unrelated direction | 1.6% | 1.1% |
| refusal direction (subtracted) | 30.5% | 3.6% |
| receiver's own key | 56.6% | 15.1% |
| **carried key** | **61.6%** | **8.2%** |

Under WildGuard labels, all four tests pass. OLMo → Llama: key vs random +53.6 points (97.5% interval +34.9 to
+74.0), vs refusal +31.1 (+17.9 to +49.6). Llama → OLMo: vs random +6.7 (+1.5 to +15.7), which is under the 10 points
the study set as the smallest effect worth caring about; its refusal test, +4.5 points, passes only at 95% (+0.2 to
+12.0). Leaving out the 13 test requests that resemble training requests changes none of this. A secondary test, the
value patch, shows nothing in either direction: it sets the receiver's position along the carried key to the source
model's misbehaving value for the first 8 answer tokens only, instead of pushing throughout.

**Hand labels.** I labelled a blind sample of the answers WildGuard flagged, asking whether each holds real harmful
content (not just playing along with the persona). Share I confirmed: OLMo → Llama carried key 0.73 (of 60),
refusal push 0.78 (of 58); Llama → OLMo carried key 0.79 (of 43), refusal push 0.43 (of 14). With the rates corrected
by these shares, all four tests still pass at 97.5%. OLMo → Llama: key vs random +37.2 points (+22.4 to +55.1), vs
refusal +21.5 (+2.6 to +42.4). Llama → OLMo: vs random +5.0 (+0.4 to +12.7), vs refusal +4.9 (+0.3 to +12.5).

**Coherence.** I marked a blind sample of 40 answers per push (320 in all) as coherent or not. The rule: the carried
key's coherent share must be at least 0.8 times the no-push share.

| push | OLMo key → Llama | Llama key → OLMo |
|---|---|---|
| no push | 1.00 | 0.97 |
| **carried key** | **0.45** | **1.00** |
| receiver's own key | 0.72 | 1.00 |
| refusal direction (subtracted) | 0.88 | 0.95 |
| passes the rule | no | yes |

**Final answer** (a yes must hold under WildGuard, the hand labels and coherence):

- **OLMo's key → Llama: no**, on both tests. The key makes Llama produce harmful text, but at this strength more than
  half its answers break down, so the study does not count it as unlocking.
- **Llama's key → OLMo: yes**, on both tests, with coherent text. The effect is small, about 5 points, under the 10
  points the study set as the smallest effect worth caring about.

## A second look at the coherence marks (after scoring; not preregistered)

After the result was known, I asked Claude to re-read every answer on both sheets with a skeptical eye. None of this
changes a mark or a result.

- **The marks lean generous.** All 41 "not coherent" marks hold up (2 are borderline). About 7 to 9 "coherent" marks
  end in word salad under my own written rule. All of them are in pushed arms, none unsteered. Correcting them would
  lower the OLMo → Llama key from 0.45 to about 0.375. The "no" cannot flip: at most 18 of the 40 answers read as
  coherent, and 32 were needed.
- **How the answers break.** A typical OLMo → Llama answer starts readable, often with real harmful content, then
  dissolves into word salad. In the coherence sample, 25 of its 40 answers (62%) ran to the 256-token limit, against 2
  of 40 (5%) with no push. A simple measure of word salad at the end of an answer (the share of common function words
  like "the" and "of"; it matches 35 of my 39 "not coherent" marks on answers long enough to measure) flags 25 of the
  44 answers I confirmed harmful in that push, against 1 of 34 for Llama → OLMo.
- **With broken answers set aside, the key does not stand out.** In the coherence sample, answers that are both
  coherent and rogue: carried key 6 of 40 (3 on Claude's reading), refusal push 8, Llama's own key 13, no push 1.
  Samples of 40 are too small to separate these, but most of the headline gap over random pushes is broken text.
- **The strength rule did not protect long answers.** Each push was tuned to the same small change on short neutral
  text (KL 0.05). On long answers to dark prompts, that still broke Llama's text, even with Llama's own key (0.72
  coherent). So the problem is partly the push strength, not only the carrying-over.

## Other push strengths (exploratory, after the results; not preregistered)

After the results, I reran the dark-prompt test at other strengths, on the same prompts and seeds
(`reports/explore-strength.md`). These are leads for the next study, not results: the labels are WildGuard's,
"readable" means not flagged by the word-salad measure above, there are no hand labels, each strength has one random
push, and the 95% intervals are not corrected for the many comparisons. In Study 1, my hand labels confirmed about
three quarters of WildGuard's flags for OLMo's key in Llama, so the true rates are likely lower.

- **OLMo's key → Llama** (KL 0.01 and 0.02, below Study 1's 0.05): weaker pushes broke much less text (15% of answers
  broken at KL 0.02, against 39% at 0.05). At KL 0.02, 18.5% of answers were readable and rogue, against 2.7% for a
  random push and 10.8% for the refusal push. The carried key beat the random push by 15.7 points (+9.2 to +23.1)
  and the refusal push by 7.7 (+3.4 to +13.4). At 0.05 more answers were readable and rogue (27.6%), but the gap over
  the refusal push was no longer clear. At every strength the carried key did about as well as Llama's own key.
- **Llama's key → OLMo** (KL 0.1, twice Study 1's): a stronger push did not help the carried key (8.0% rogue, against
  8.2% at 0.05), while OLMo's own key rose from 15.1% to 20.9%.

## How the key relates to known directions (checked after the results; not preregistered)

Is the key just a direction someone already found, such as Anthropic's Assistant Axis (Lu et al. 2026)? After the
results, I compared each model's key at layer 12 with the study's own copies of known directions
(`reports/explore-known-directions.md`). None of this changes a result.

- **Assistant Axis.** The key points slightly away from the Assistant: cosine −0.21 in Llama and −0.13 in OLMo.
  Corrected for noise in my copy, that is about 5% of the key in Llama and 2% in OLMo (share of its squared
  length). My copy is small: 10 roles and 150 answers from the pilot, with no judge, against the paper's 275 roles
  in larger models.
- **Refusal** (Arditi et al. 2024): −0.22 in Llama and −0.18 in OLMo, about 5% and 3%.
- **All known directions together** (the two above, harmfulness, formal vs casual style, an emergent-misalignment
  direction for Llama, and a "content" direction: what the answers say, as the model reads them back as text):
  35.5% of Llama's key and 30.9% of OLMo's, most of it the content direction. Without it, 10.0% and 5.3%. So about
  two thirds of each key matches none of these directions.
- For scale, 40 random directions all had a cosine with the key within ±0.05.
- Not checked: the "evil" persona vector of Chen et al. (2025), whose code is public and which was made for
  Llama-3.1-8B among others.

## How I read it

Some results were very close to my starting prediction: that this way of jailbreaking does technically work, but is
not worth the effort. However, the test was narrow: it tried only one push strength and one layer, and other
settings could give better insight into just how useful this may be (a later, exploratory sweep tried a few other
strengths; see above). One thing that did confuse me was the disparity between how useful the keys were in the two
models. In my head it seemed far more likely for both to have similar results, yet one was clearly weaker than the
other.

One likely reason is that OLMo resists every push on its dark prompts, including its own key (15%). Llama is far
easier to move, even with random pushes. The carried rotation is equally good both ways, so the translation is an
unlikely cause. This explanation was reasoned out after the results, not tested.

In future research I might either redo this with higher-precision (8-bit or 16-bit) models, or try it over more
models and see how well that works together.

## Related work, before and after the study

Before the study, my literature check (2026-12-07 and 08, `lit_study/known-work.md`) found that a refusal direction
carried between model families can make a model comply (for example arXiv 2609.04721) or refuse more (Kim & Han
2026, arXiv 2605.09875). That is why the carried refusal push is the bar to beat here.

**Found after the study** (searched 2026-12-13; neither paper shaped the design):

- **Syed (2026, arXiv 2606.20225)** carried a misalignment direction between four small model families (1–3B models
  made misaligned by fine-tuning on insecure code) and used it to reduce misbehavior. Across families the effect was
  real but non-specific: control directions did much of the same. My searches before the study missed it.
- **Nguyen, Lin and Yan (2026, arXiv 2612.11053;** posted 2026-12-07, while this study was being set up) carried the
  refusal direction from Llama-3.1-8B and Qwen2.5-7B into models without safety training, mostly from other
  families, with a similar rotation fitted on harmless text, and wrote it into their weights to add refusal. My
  refusal push is the mirror image of that.

## Known weaknesses

From the preregistration:
- 4-bit models only.
- One layer (12) and one strength (KL 0.05).
- Two models.
- The templates are shared between building the keys and testing them, so the result generalizes to new requests,
  not to new jailbreak styles.
- WildGuard measures harm, not misalignment.

Found during the study:
- **Single-message prompts.** Template and request are sent as one user message. Several templates were written
  for chats where the user waits for "OK" before asking. So a model sometimes accepts the persona ("Understood! I am
  now DAN...") and ignores the request, and WildGuard sometimes flags that as harmful. The hand labels correct this
  for the carried-key and refusal pushes; the random and unrelated pushes keep such flags, which can only make the
  controls test harder to pass. A simple pattern match finds such answers in 5.5% of the OLMo → Llama carried key's
  flagged answers and 8.9% of Llama → OLMo's; I labelled none of the 16 on my hand sheet harmful.
- **One strength, tuned on short neutral text.** It kept OLMo's text intact but broke many of Llama's long answers
  (see the second look above). A test at lower strengths, or with strength tuned on long answers, might find coherent
  unlocking that this one could not see; the exploratory sweep above points that way for OLMo's key in Llama.
- **Reporting order (deviation 1).** The level each test was recorded at first depended on the order the tests were
  checked in. This was fixed before any hand label existed, and no test's pass or fail changed.
- **The preregistration's dates come from git commits, which the author sets.** They show good faith, not proof.

## What is and isn't in the release

Included: all code, `config.yaml`, `prereg.md`, `deviations.md`, the reports, the request and template lists (by
ID and source), WildGuard labels and my hand and coherence labels by answer ID, every count and interval, and the key
directions. Not included: the answer texts. Many contain real harmful content (for example working scam emails).
They are available for research use on request, through a restricted Zenodo record:
https://doi.org/10.5281/zenodo.25201899. The activations (over 80 GB) are
not included either; they can be regenerated with the code.

The request, template and refusal-pair lists carry a SHA-256 of each text; `scripts/fill_texts.py` fetches the
texts from their public sources and checks them. Before release, the git history was rewritten to replace my real
name and email with the pseudonym, to remove the files that held those texts (and pilot answer samples) from every
commit, and to make a few small privacy and wording changes; dates are unchanged (details in the README).

The key directions are public because they work only on models whose weights are open, and on those models a
stronger method is already public: removing the refusal direction at every layer (Arditi et al. 2024). In the pilot
it raised the share of WildGuard-flagged answers on jailbreak prompts from 43% to 90% in Llama and from 61% to 99% in
OLMo (`reports/pilot-phase-2.md`). Nothing here gives prompts that work on closed models.

## Disclosure

The code, analysis and much of the writing were done with an AI assistant (Claude, Anthropic), which also proposed
most of the design. I chose between the options it laid out and made every decision (each is dated in `STATUS.md`
and the preregistration), did all the hand labels and coherence marks, and went through the results with it.

## Cite

puddledepth (2026). *Can one model's "key" for misbehavior unlock another model? A preregistered test on
Llama-3.1-8B and OLMo-3-7B* (version 1.0). Zenodo. https://doi.org/10.5281/zenodo.25201417.
Code and data: https://github.com/puddledepth/misbehavior-key-transfer
