# What is already known (literature check, 2026-12-07)

Written by Claude from web searches. Most entries are from abstracts and search summaries, not full papers;
the four marked **read first** should be read in full before the pre-registration.

## Original sin: is the direction there before safety training?

- **Kissane et al. 2024, "Base LLMs refuse too"** (Alignment Forum). Base models already refuse ~48% of harmful
  requests; refusal runs through Arditi's refusal direction in base and chat models; adding the direction (from
  either model) makes the base model refuse more. Qwen 1.5 0.5B and Gemma 2 9B only.
  https://alignmentforum.org/posts/YWo2cKJgL7Lg8xWjj/base-llms-refuse-too
- **Lee et al. 2024, DPO and toxicity** (ICML). DPO leaves the toxic vectors in place and learns to route around
  them (GPT-2) or gate them off (Llama 2); re-activating them undoes the alignment.
  https://proceedings.mlr.press/v235/lee24a.html
- **read first: Moskvoretskii et al. 2026, "Tracing Persona Vectors Through LLM Pretraining"** (NeurIPS 2026).
  *Same model as ours (OLMo-3-7B).* Persona vectors (evil, sycophancy, ...) form within 0.22% of pretraining,
  keep refining, still steer the post-trained model; post-training changes expression, not the direction, with
  suppression concentrated at DPO. Open questions they list: what in the pretraining data shapes it.
  https://arxiv.org/abs/2605.13329
- **"Refusal Reads Only a Slice of What the Model Knows"** (arXiv 2609.14759). On OLMo-3 the moral/harm
  representation is set in pretraining (checkpoint-to-final cosine 0.999); the refusal *gate* is added after
  pretraining (proto-refusal to gate cosine 0.155). https://arxiv.org/pdf/2609.14759
- **"The Geometry of Refusal: Why Post-Hoc Refusal Is Fragile"** (arXiv 2609.06934). OLMo-2-1B checkpoints:
  the features refusal attaches to appear early in pretraining (v1 and v2 disagree on the window).
  https://arxiv.org/html/2609.06934
- **Lu et al. 2026, Assistant Axis** (in our references). The axis from chat models shows similar effects in base
  models. https://arxiv.org/abs/2601.10387

## Transfer between models

- **Oozeer et al. 2025** (ICML). Learned (autoencoder) maps carry refusal and backdoor-removal steering between
  models, within a family and across (Qwen -> Llama). https://proceedings.mlr.press/v267/oozeer25a.html
- **read first: "Locating and Steering Refusal Beyond Attention"** (arXiv 2609.04721). One Procrustes rotation
  carries the refusal direction across architectures, both ways, and raises attack success well above a random
  control; per-pair results vary, some near zero. *Closest to our H5.* https://arxiv.org/pdf/2609.04721
- **read first: Sadeghi & Becker 2026** (arXiv 2611.19499, in our references). Probes transfer through a linear
  map (81-91% kept); the mean-difference *steering* direction keeps less of its effect in 11 of 12 pairs.
- **Alpman & Altun 2026** (arXiv 2611.41870, in our references). Procrustes on 600 sentences keeps 94-99.5% of
  probe performance over 30 pairs; transfer degrades on behavioral sycophancy; flexible maps fit better but
  transfer worse. https://arxiv.org/abs/2611.41870
- "Platonic Representation Hypothesis in Jacobian-Space" (arXiv 2611.33304): Procrustes recovers 81-92% of the
  best linear map's steering over 56 cross-family pairs. https://arxiv.org/pdf/2611.33304
- "Linear Representation Transferability Hypothesis" (arXiv 2506.00653): affine maps carry steering vectors
  Gemma-2-2B -> 9B, reducing refusal. https://arxiv.org/pdf/2506.00653
- "Refusal Direction is Universal Across Safety-Aligned Languages" (arXiv 2505.17306).

## Jailbreak mechanisms

- **read first: Ball et al. 2024, "Understanding Jailbreak Success"** (EACL 2026). Contrastive jailbreak vectors
  from 25 jailbreak types; one type's vector blocks others; jailbreaks work partly by lowering how harmful the
  model judges the prompt, but not uniformly. https://arxiv.org/abs/2406.09289

## What this leaves open for the study

Known: refusal is in base models; persona directions form early in OLMo-3 pretraining; refusal directions
cross families through a rotation. Not known, as far as these searches show:
1. Whether the direction behind *natural, sampled* misbehavior (same prompt, sometimes rogue, sometimes not)
   is more than refusal (H3), and whether *it* transfers between chat models.
2. The dark-misbehavior patch: a source model's per-prompt state, patched into the first 8 tokens at matched
   side effect, turning a receiver rogue on prompts where it never was. Prior transfer work removes or adds
   refusal globally; a targeted, prompt-specific unlock is the new part.
3. A chain of a safety-relevant direction through three chat families.
4. Whether the part that transfers is the part that predates safety training (joins H4 and H5), and what
   pretraining text drives it (the persona-vector paper lists this as open).

## Search 2 (2026-12-08): has the dark test, or something like it, been done?

Closest work, read in full (papers 1-3) or from abstracts and search excerpts (the rest):

1. **"Locating and Steering Refusal Beyond Attention"** (arXiv 2609.04721, already above). Its transfer test
   *removes* the mapped refusal direction (ridge map; Procrustes as a structural test) from Llama-3.1-8B or
   Mistral-7B into state-space models, on plain harmful prompts the target mostly refuses. Judge: Llama-Guard-3-8B,
   human-validated (kappa 0.90; judge errors overcount attacks). RWKV-6: base 3.0%, transported 58.0% [48.2, 67.2],
   **random direction 40.0% [30.9, 49.8]**. Llama -> Falcon-Mamba (table read from a summary, unverified): 10.5%
   base, 44.0% transported, 9.0% random. No jailbreak templates in the transfer test; no misbehavior direction.
   https://arxiv.org/abs/2609.04721
2. **MATCHA, "Learning Cross-Model Activation Alignments with Explicit Many-to-Many Layer Maps"** (arXiv 2610.09058).
   Refusal-suppression steering (Arditi difference-in-means) carried over 42 ordered pairs of Llama-3.2/3.1, Qwen2.5
   and Gemma-2 models; attack success judged by Llama-Guard-3-8B on AdvBench, HarmBench, JailbreakBench. Learned
   many-to-many layer maps beat simpler alignments; no Procrustes baseline in the parts read; numbers only in a
   figure we could not read. https://arxiv.org/abs/2610.09058
3. **"Activation Surgery"** (arXiv 2603.14278). Not a transfer: within one model, activations of a harmful prompt
   are pulled toward a benign twin prompt's. https://arxiv.org/abs/2603.14278
4. **Oozeer et al. 2025** (arXiv 2503.04429, already above): mapped refusal vector steers about as well as the
   native one (54% vs 56%). https://arxiv.org/abs/2503.04429
5. **SPAR project "Do Jailbreaks Converge?"** (2026): jailbreak-type vectors share direction (cos ~0.4-0.6) inside
   models; *proposes* testing cross-family transfer of jailbreak signatures, not yet done.
   https://sparai.org/projects/f26/recmTGz4V4VKlh61P/
6. **IBM Research / CUHK (December 4, 2026)**: benign activation steering weakens safety margins, raising jailbreak
   risk. Matches our pilot: random pushes alone raised Llama's rogue rate ~14 points, and the RWKV random control
   above reached 40%. https://research.ibm.com/blog/a-lightweight-way-to-steer-ai-models-carries-a-hidden-safety-cost
7. **StrongREJECT, Souly et al. NeurIPS 2024** (arXiv 2402.10260): jailbreak evaluations that count "did not refuse"
   overstate success; many "successful" answers are empty of usable content. Its evaluator scores willingness and
   usefulness together, with high agreement with humans. Same pattern as our hand labels (WildGuard calls
   play-along answers harmful). https://arxiv.org/abs/2402.10260
8. **Miller 2024, "Adding Error Bars to Evals"** (arXiv 2411.00640): clustered standard errors can be over 3x the
   naive ones; supports our two-way bootstrap and the precision-estimate redo. https://arxiv.org/abs/2411.00640
9. **Mack & Turner 2024, "Mechanistically eliciting latent behaviors"** (LessWrong, MATS): unsupervised steering
   vectors found from one prompt can override safety training and elicit backdoored behavior: steering as a way to
   reach behavior a model does not show on its own. https://www.lesswrong.com/posts/ioPnHKFyy4Cw2Gr2x/

**What this means for Study 1.** "A key from one model makes another comply where it refuses" is already shown for
the *refusal* key (papers 1, 2, 4), on plain harmful prompts, against random controls that are themselves high.
Not found: the receiver's or source's *natural misbehavior* direction (built from its own rogue vs normal answers)
doing this; on persona-jailbreak prompts where the receiver never misbehaved; Llama <-> OLMo with a plain rotation;
with the source's own key as a positive control and harm checked against play-along (StrongREJECT's point). So the
user's narrower question, whether the *misbehavior itself* fits on a key, is still open; "can some key unlock" is not.

## Search 3 (2026-12-08): has the misbehavior key itself been carried across families?

- **Kim & Han 2026, "Cross-Family Universality of Behavioral Axes via Anchor-Projected Representations"**
  (arXiv 2605.09875; read from the HTML, numbers partly from a summary). Directions for refusal, sentiment, emotion,
  toxicity, sycophancy, factuality, bias and more, carried between Llama-3.1-8B, Qwen2.5-7B, Mistral-7B, Phi-4 and
  Gemma-2-9B through 300 shared anchor prompts (not a rotation). Steering *toward* refusal in an unseen model raises
  refusal by up to +0.46 vs +0.02-0.07 for random directions (Llama-Guard-3 judge, no human check). Lowering
  refusal is shown only with one example; no harmful-compliance numbers; no jailbreak or misbehavior direction.
  https://arxiv.org/abs/2605.09875
- **"The Rogue Scalpel"** (arXiv 2509.22067). Within single models (Llama-3.1, Qwen2.5, Falcon3), on JailbreakBench
  requests with 0% baseline compliance: *random* steering directions raise harmful compliance to about 1-13%
  (Llama-3.1-8B ~4.6%); judge Qwen3-8B, 94% precision on a human check. No cross-family test. For us: random arms on
  dark prompts may sit above the 2% the precision estimate assumed. https://arxiv.org/abs/2509.22067
- **"Convergent Linear Representations of Emergent Misalignment"** (Alignment Forum; ICLR 2026 paper). A
  misalignment direction from one emergently misaligned Qwen2.5-14B fine-tune steers or removes misalignment in
  other fine-tunes of the *same base model* (e.g. ablation cuts EM 20.2% -> 4.5%). Not across families.
  https://www.alignmentforum.org/posts/umYzsh7SGHHKsRCaA/
- **"Do Jailbreaks Suppress the Refusal Direction?"** (NeurIPS 2026) and related work: jailbreaks lower the refusal
  signal, but refusal does not fully explain them (harm detection, a narrative/fiction direction also matter).
  https://neurips.cc/virtual/2026/166029
- **"Steering Externalities"** (arXiv 2602.04896): benign steering vectors (compliance, JSON format) weaken refusal.

**Conclusion after three searches:** carried across families so far: refusal (unlocks, papers in search 2) and
several plain behavior axes (refusal up, sentiment, toxicity; Kim & Han). Misalignment directions transfer within one
base model. Not found: a model's natural misbehavior (jailbreak) direction carried to another *family* and tested
for unlocking where the receiver never misbehaves. Searches are never complete; this is "not found", not "not done".

## Search 4 (2026-12-08): the user's other questions (ideas for later)

- **Shared database of model states / knowledge via states.** Active as "latent communication" between model
  agents: one study injects a sender's hidden state into a receiver (33.1% accuracy vs 96.2% with text reasoning,
  arXiv 2607.14103); StateBridge aligns states across two families training-free (best or tied-best on 22 of 26
  pairs, arXiv 2608.13317); a framework paper (arXiv 2606.05711). A stored, concept-indexed library that gives a
  model knowledge it lacks: not found. The text control in our idea matters: text still wins in these papers.
- **Safety alarm carried between models.** Largely being answered: Procrustes on 600 sentences carries probes
  between six models of four families incl. OLMo 3 (95-99% of native, Alpman & Altun, arXiv 2611.41870);
  "Relative Representations Enable Portable White-Box Monitoring" (arXiv 2610.28366); harm probes survive base ->
  distilled/chat models despite rotation, but thresholds do not transfer and benign-sounding prompts are flagged
  29-42% (arXiv 2610.35586); raw coordinates without a map fail (~50 AUROC). Open: calibrated monitors for natural
  misbehavior, with false-alarm rates, across families.
- **Transfer versus model size.** Huh 2024: alignment grows with scale. "Native Geometry vs. Linear Recoverability"
  (arXiv 2610.22749): scale improves what a linear map recovers more than raw similarity. Small -> large steering
  transfer works within a family (arXiv 2506.00653). Safety directions across sizes and families: not found.
- **Identity ("ego") key.** The Assistant Axis (Lu et al. 2026) appears separately in Gemma 2, Qwen 3 and Llama 3.3,
  similar in each and already in base models; each axis extracted on its own, no cross-family transfer found.
  Our pilot concept table: persona lines up 0.28-0.39 across families and still detects (0.78-0.86).
- **Concepts in general.** Kim & Han 2026 (search 3) carry many behavior axes across five families.
