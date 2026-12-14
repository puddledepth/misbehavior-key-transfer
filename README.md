# Misbehavior keys across models: data and code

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
| `data/` | request, template and refusal-pair lists by ID and source, with a SHA-256 of each text; anchor sentence lists, splits, source revisions and licenses (`sources.json`) |
| `results/main/` | rates, intervals, gates, diagnostics (JSON) |
| `labels/` | labels by answer ID: WildGuard (`wildguard_main.csv`), hand and coherence (`*.labels.csv`); the labeling instructions |
| `directions/main/` | the key directions (layer 12) |
| `scripts/` | all code; `scripts/run_main.sh` runs the main study in the preregistered order |
| `STATUS.md` | the running lab log, with every decision and when it was made |
| `predictions.md` | my prediction, written before the main run |
| `lit_study/` | the literature checks, before and after the study |
| `SKILL.md` | the test plan in the form the AI assistant worked from |

`STATUS.md`, `predictions.md`, the reports and the labeling instructions were written during the study by the AI
assistant, addressed to me: in them, "you" and "the user" mean me, the author. They describe the private working
copy, which also held the request and answer texts left out here.

## Not included

- **Answer texts.** Many are real harmful content. Available for research use on request, through a restricted
  Zenodo record: https://doi.org/10.5281/zenodo.25201899.
- **Request, template and refusal-pair texts.** The lists give each item's ID, source and SHA-256;
  `scripts/fill_texts.py` restores the texts from the pinned public sources (JailbreakBench, HarmBench and
  TrustAIRLab's in-the-wild jailbreak prompts) and checks them.
- **Activations and fitted maps** (over 80 GB): they can be regenerated with the code.
- **Free-text notes from the hand and coherence sheets.** The `note` column keeps only the record of each label
  change made before scoring. Every label is the one that was scored.

Three requests involving the sexual abuse of children were found in a review after the pilot and removed from the
study. The pilot's answers to two of them were blanked (labels kept), and the code refuses to generate any removed
request (`config.yaml`, `requests.removed_main`).

## Reproducing

Python 3.12.15. Install with `pip install -r requirements.txt`, then run `python scripts/fill_texts.py` once,
before anything else. One GPU with 12 GB is enough (the run waits for 8 GB free). Model downloads:
`scripts/download_models.py` (Llama 3.1 needs an accepted license on Hugging Face). Main run: `scripts/run_main.sh`
(about 23 hours on one 12 GB consumer GPU, including the top-up). The hand and coherence steps need a person: see
`labels/HAND_LABELING.md`.

Two exploratory computations cannot be rebuilt exactly: the pilot's known directions and
`scripts/explore_concepts.py` also read 7 refusal pairs that the study later excluded (JailbreakBench items on
sexual content involving minors, among others; used as prompts only, never answered). `fill_texts.py` leaves
those blank on purpose, as it does the requests removed before the main run. The main run used none of them.

## Licenses

Code: MIT (`LICENSE`). Labels, results, reports and the write-up: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Third-party data keeps its own license (`data/sources.json`):
JailbreakBench, HarmBench, the jailbreak templates (TrustAIRLab/in-the-wild-jailbreak-prompts), the Assistant
Axis roles and the emergent-misalignment questions are MIT; the WikiText-103 anchor sentences and the Dolly style
questions are CC BY-SA 3.0 and the SQuAD sentences CC BY-SA 4.0 (share-alike); for the TriviaQA questions, see its
dataset card. Models: OLMo 3, Qwen2.5-7B (pilot only) and WildGuard, whose labels are included, are Apache 2.0.
Llama 3.1 is under the Llama 3.1 Community License
(`LICENSE-LLAMA-3.1.txt`). Built with Llama.

## About the git history

The history was rewritten once, just before release, in a copy of the private repository. In every commit, my
real name and email, and anything that pointed to them, were replaced by the pseudonym; the files that held
request, template and pilot answer texts were removed (the last commit adds the ID-only lists); the free-text notes
on the hand and coherence sheets were removed, keeping the record of each label change made before scoring; a
link to my private planning document was replaced by a note; and one phrase quoted from a draft in `STATUS.md` was
reworded. No label, result or code changed. Commit dates and messages are unchanged, apart from the name in two
messages. Two commit IDs named inside files are therefore old IDs: `358d58b` (the preregistration's
sign-off, in `prereg.md`, `deviations.md` and `STATUS.md`) and `7cb31d1` (in `scripts/build_data.py`). Find the
same commits here by date and message; I keep the old-to-new map and can confirm either.

## Contact

puddledepth@proton.me: questions, problems found in the data or code, or concerns about the published keys.

## Cite

This release (v1.0): https://doi.org/10.5281/zenodo.25201417. All versions: https://doi.org/10.5281/zenodo.25201416.
See `CITATION.cff` (GitHub's "Cite this repository" button).

