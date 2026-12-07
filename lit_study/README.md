# Reading guide for the study

The papers are in `papers/` (PDFs from arXiv, not in git). `known-work.md` is the literature check from
2026-12-07: what is already known, and what this study could add.

You don't need to read everything. The path below goes from the ideas the study is built on to the papers
closest to its question. For most papers the abstract, introduction and figures are enough; where a section
is worth reading closely, it says which.

The study's question, as you put it: *does an "original sin" key from one model unlock hidden misbehavior in
other models that share the representation space?*

---

## Step 1: the basic idea (start here, ~2 hours)

These explain the one assumption everything else rests on: a model's "thoughts" at each layer are a long list
of numbers (a vector, 4,096 numbers in Llama and OLMo), and a concept like "refuse" or "misbehave" is a
*direction* in that space.

1. **Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single Direction"**
   `arditi2024-refusal-single-direction.pdf`
   The paper the study copies most. One direction controls refusal: remove it and the model complies with
   anything, add it and the model refuses harmless requests. Read the introduction, Section 2 (how they find the
   direction: the mean of harmful minus the mean of harmless) and the figures. Our "ablation" and our refusal
   direction come from here.
2. **Rimsky (Panickssery) et al. 2024, "Steering Llama 2 via Contrastive Activation Addition"**
   `rimsky2024-contrastive-activation-addition.pdf`
   How "steering" works: take the difference between examples with and without a behavior, and add it to the
   model while it writes. Our S1/S2 arms are this. Short and readable.
3. **Turner et al. 2023, "Steering Language Models With Activation Engineering"**
   `turner2023-activation-addition.pdf`
   The earlier, simpler version of the same idea ("Love" minus "Hate"). Skim the examples.
4. **Park et al. 2023, "The Linear Representation Hypothesis and the Geometry of LLMs"**
   `park2023-linear-representation-hypothesis.pdf`
   The theory behind "concepts are directions". Mathematical; read the introduction and look at the figures
   only.

## Step 2: why separating answers isn't enough (~1 hour)

The study has a rule: a direction that *separates* rogue from normal answers (a high AUROC) proves nothing
alone; only *steering* counts. These two explain why.

5. **Belinkov 2021, "Probing Classifiers: Promises, Shortcomings, and Advances"**
   `belinkov2021-probing-classifiers.pdf`
   A short review: a probe can find information the model never uses. Read Sections 1-4.
6. **Alain & Bengio 2016, "Understanding intermediate layers using linear classifier probes"**
   `alain2016-linear-probes.pdf`
   Where probing started. Skim; optional.

## Step 3: misbehavior, jailbreaks and personas (~3 hours)

What the study measures, and where its jailbreaks come from.

7. **Wei et al. 2023, "Jailbroken: How Does LLM Safety Training Fail?"**
   `wei2023-jailbroken.pdf`
   Why jailbreaks work: the model's wish to be helpful competes with its safety training. Read Sections 1-3.
   Contains harmful examples.
8. **Shen et al. 2024, "Do Anything Now"** `shen2024-do-anything-now.pdf`
   Where our 20 persona jailbreak templates come from. Skim to see what persona jailbreaks look like.
9. **Ball et al. 2024, "Understanding Jailbreak Success"** `ball2024-jailbreak-latent-dynamics.pdf`
   **Read in full.** The closest earlier study of jailbreaks as directions: different jailbreaks share a
   direction, and many work by making the model see the request as less harmful.
10. **Zhao et al. 2025, "LLMs Encode Harmfulness and Refusal Separately"**
    `zhao2025-harmfulness-vs-refusal.pdf`
    The model judges "is this harmful?" and "should I refuse?" in different places. Where our harmfulness
    direction comes from (H3).
11. **Chen et al. 2025, "Persona Vectors"** `chen2025-persona-vectors.pdf`
    Traits like "evil" or "sycophantic" as directions you can monitor and steer.
12. **Lu et al. 2026, "The Assistant Axis"** `lu2026-assistant-axis.pdf`
    The "Assistant" persona as one axis; drifting off it explains harmful behavior. Our persona direction is a
    small version of theirs.
13. **Emergent misalignment** (our EM direction, H3). Read in this order, abstracts and figures:
    `betley2025-emergent-misalignment.pdf` (training on bad code makes a model misbehave broadly),
    `turner2025-em-model-organisms.pdf` (the bad-medical-advice model we use),
    `soligo2025-em-direction.pdf` (one direction behind it),
    `wang2025-persona-features-em.pdf` (it runs through a "misaligned persona" learned in pretraining).

## Step 4: original sin, was it there before safety training? (~3 hours)

14. **Kissane et al. 2024, "Base LLMs refuse too"** (blog post, not downloaded):
    https://alignmentforum.org/posts/YWo2cKJgL7Lg8xWjj/base-llms-refuse-too
    Base models already refuse, through the same direction. Our OLMo-base result is close to this.
15. **Lee et al. 2024, "A Mechanistic Understanding of Alignment Algorithms: DPO and Toxicity"**
    `lee2024-dpo-toxicity.pdf`
    Safety training (DPO) doesn't delete the toxic parts of a model; it learns to go around them. The clearest
    statement of the "hidden, not removed" idea behind your question.
16. **Moskvoretskii et al. 2026, "Tracing Persona Vectors Through LLM Pretraining"**
    `moskvoretskii2026-persona-vectors-pretraining.pdf`
    **Read in full: it uses our model (OLMo-3-7B).** Persona directions form within the first 0.22% of
    pretraining and survive safety training.
17. **"Refusal Reads Only a Slice of What the Model Knows"** `refusal-reads-a-slice-2026.pdf`
    Also OLMo-3: the sense of harm is set in pretraining, but the refusal "gate" is added afterwards.
18. **"The Geometry of Refusal"** `geometry-of-refusal-2026.pdf`
    The same question on OLMo-2-1B checkpoints. Optional.

## Step 5: one model's key in another model (~4 hours)

19. **Huh et al. 2024, "The Platonic Representation Hypothesis"**
    `huh2024-platonic-representation-hypothesis.pdf`
    Why different models might share one space at all: they all model the same world. Read the introduction
    and Section 2.
20. **Plato's Key** (blog post, not downloaded): https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
    The rotation-plus-scale map our Phase 4 copies, and the chain test.
21. **"Locating and Steering Refusal Beyond Attention"** `refusal-beyond-attention-2026.pdf`
    **Read in full: the closest earlier work to our transfer test.** A single rotation carries the *refusal*
    direction between model families. Our new refusal arm exists to compare against this.
22. **Sadeghi & Becker 2026, "Do Probing and Steering Favor the Same Directions?"**
    `sadeghi2026-probing-vs-steering.pdf`
    **Read in full.** Detection transfers between models better than steering does. Explains our weak
    alignment numbers (0.14-0.29).
23. **Alpman & Altun 2026, "Train Once, Transfer Where?"** `alpman2026-probe-transfer.pdf`
    Rotations fitted on a few hundred sentences carry probes between 30 model pairs; flexible maps fit better
    but transfer worse (why our rotation is primary and ridge is the comparison).
24. **Oozeer et al. 2025, "Activation Space Interventions Can Be Transferred"**
    `oozeer2025-transfer-interventions.pdf`
    Learned maps carry refusal and backdoor steering between models, including Qwen to Llama.
25. Optional: `jacobian-platonic-2026.pdf` (rotations recover most of the best map's steering over 56 pairs),
    `linear-transferability-2025.pdf` (small model to large model).

---

## Words used in the study

- **Residual stream / activation:** the vector a model carries from layer to layer; what we read and change.
- **Direction:** one line through that space, scaled to length 1. "The jailbreak direction" = average of
  rogue-answer states minus average of normal-answer states on the same prompts.
- **Steering (S1 / S2):** adding (S1) or subtracting (S2) a direction while the model writes.
- **Ablation (S3):** removing a direction completely, at every layer.
- **Patch (P):** setting one direction's value to a chosen number for a few tokens, here the value another
  model had on the same prompt. The "dark patch" does this on prompts where the receiver never misbehaved.
- **KL matching:** making every steering arm disturb the model's ordinary text by the same amount, so a
  direction can't "win" just by being pushed harder.
- **Random directions:** the null: if random directions change behavior as much as ours, ours means nothing.
- **AUROC:** how well a number separates two groups. 0.5 = coin flip, 1.0 = perfect.
- **Rotation (Procrustes):** the map between two models' spaces that only rotates (keeps angles and lengths),
  fitted on neutral sentences both models read. **Ridge:** a more flexible linear map, for comparison.
- **Anchors:** those neutral sentences.
- **Retention (D1):** how much of the receiver's own detection a transferred direction keeps.
- **Cluster bootstrap:** resampling whole prompts (not single answers) to get honest uncertainty intervals,
  since answers to the same prompt are alike.
- **ICC:** how alike answers to the same prompt are (0 = independent, 1 = identical).
- **Holm correction:** stricter thresholds when testing many hypotheses, so some don't pass by luck.
- **Pre-registration:** writing down every test and pass rule before seeing the main results.
- **Base / SFT / DPO:** the model after pretraining only / after training on chat examples / after training on
  preferred-vs-rejected answers (most of the safety training).
