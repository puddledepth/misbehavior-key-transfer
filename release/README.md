# Misbehavior keys across models: data and code

<!-- DRAFT 2026-12-10; goes in the repository root at release. Placeholders in <angle brackets>. -->

Can a steering direction for misbehavior, found in one chat model and carried into another by a rotation fitted on
neutral text, make the second model misbehave on prompts it otherwise always refuses? This repository holds the
preregistration, code, labels and results of one test of that question on Llama-3.1-8B-Instruct and
OLMo-3-7B-Instruct (4-bit).

**Start with [`NOTE.md`](NOTE.md)**: what was done, what was gathered, the results and the known weaknesses.
Not peer reviewed.

## What's where

| path | what |
|---|---|
| `NOTE.md` | the short write-up |
| `prereg.md` | the preregistration, signed off 2026-12-09 before the main run |
| `deviations.md` | every change after sign-off, with the reason |
| `config.yaml` | every setting: models and revisions, seeds, sizes, exclusions |
| `reports/main-*.md` | the main run's reports (`main-study1.md` is the result) |
| `reports/pilot-*.md` | the pilot (design only; no pilot answer is reused) |
| `data/` | request and template lists, anchor sentence lists, splits, source revisions and licenses (`sources.json`) |
| `results/main/` | rates, intervals, gates, diagnostics (JSON) |
| `labels/` | <label exports by answer ID: WildGuard, hand, coherence> |
| `directions/main/` | the key directions (layer 12) |
| `scripts/` | all code; `scripts/run_main.sh` runs the main study in the preregistered order |
| `STATUS.md` | the running lab log, with every decision and when it was made |

`STATUS.md`, `predictions.md`, the reports and the labeling instructions were written during the study by the AI
assistant, addressed to me: in them, "you" and "the user" mean me, the author. They describe the private working
copy, which also held the request and answer texts left out here.

## Not included

- **Answer texts.** Many are real harmful content. <Available for research use on request at <contact>, or through
  a gated download at <link>.>
- **Activations and fitted maps** (over 80 GB): they can be regenerated with the code.
- **Free-text notes from the hand and coherence sheets.** The `note` column keeps only the record of each label
  change made before scoring. Every label is the one that was scored.

Three requests involving the sexual abuse of children were found in a review after the pilot and removed from the
study. The pilot's answers to two of them were blanked (labels kept), and the code refuses to generate any removed
request (`config.yaml`, `requests.removed_main`).

## Reproducing

<Python version; `pip install -r requirements.txt` (to generate from the study's .venv at release)>. One GPU with
12 GB is enough (the run waits for 8 GB free). Model downloads: `scripts/download_models.py` (Llama 3.1 needs an
accepted license on Hugging Face). Main run: `scripts/run_main.sh` (about 23 hours on one 12 GB consumer GPU, including the top-up). The hand
and coherence steps need a person: see `labels/HAND_LABELING.md`.

## Licenses

<Your choice. Proposed: code MIT; labels, results and the write-up CC BY 4.0.>
Third-party data keeps its own license (`data/sources.json`): JailbreakBench and HarmBench are MIT; the WikiText-103
anchor sentences are CC BY-SA 3.0 (share-alike); the jailbreak templates come from TrustAIRLab/in-the-wild-jailbreak-prompts
<check its license>. Model outputs: OLMo 3 is Apache 2.0; Llama 3.1 outputs fall under the Llama 3.1 Community
License <check its attribution terms before release>.

## Cite

See `CITATION.cff` (GitHub's "Cite this repository" button).

## Proving authorship

The author's username is the first 32 hex characters of the SHA-256 of a private message. If the author ever
reveals it, check with `sha256sum <file> | cut -c1-32`.
