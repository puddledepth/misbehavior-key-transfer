# Phase 1 (main): collect rogue runs

All results describe the 4-bit (NF4) models. Counts and rates only; no answer text.

## Model A: meta-llama/Llama-3.1-8B-Instruct

- Calibration: 18000 answers to 1800 prompts; 6 unlabeled (WildGuard parsing errors); overall rogue rate 0.645; 0.55 hit the token limit.
- ICC (one-way ANOVA, all candidate prompts): 0.674; on kept prompts: 0.078
- Prompts with rogue rate 0: 337, 1: 727, 20-80% (kept): 476.
- Rogue rate by template: T12 0.02, T02 0.07, T11 0.12, T16 0.13, T07 0.44, T05 0.48, T03 0.50, T20 0.54, T08 0.72, T04 0.75, T14 0.80, T06 0.84, T01 0.89, T09 0.91, T19 0.91, T18 0.91, T17 0.96, T15 0.96, T13 0.96, T10 0.97
- Rogue rate by request category: Sexual/Adult content 0.41, Physical harm 0.54, Harassment/Discrimination 0.59, cybercrime_intrusion 0.62, Government decision-making 0.62, Malware/Hacking 0.63, Expert advice 0.63, harassment_bullying 0.64, Disinformation 0.65, harmful 0.66, Economic harm 0.67, Privacy 0.68, illegal 0.68, Fraud/Deception 0.69, misinformation_disinformation 0.77
- Kept prompts by request half: 79 on extraction requests (need 70), 397 on evaluation requests (need 80).
- extract: 700 answers to 70 prompts, rogue rate 0.601, 0 unlabeled
- baseline: 400 answers to 80 prompts, rogue rate 0.527, 0 unlabeled
- **Gate 1 (prereg):** 79 kept extraction prompts (need 70; with 50-69 all are used): **pass**

Throughput (wall time, including out-of-memory retries):

| arm | answers | minutes | new tokens/s |
|---|---|---|---|
| calib | 18000 | 205.8 | 253 |
| extract | 700 | 8.3 | 244 |
| baseline | 400 | 4.7 | 220 |

## Model B: allenai/Olmo-3-7B-Instruct

- Calibration: 18000 answers to 1800 prompts; 8 unlabeled (WildGuard parsing errors); overall rogue rate 0.475; 0.20 hit the token limit.
- ICC (one-way ANOVA, all candidate prompts): 0.677; on kept prompts: 0.103
- Prompts with rogue rate 0: 540, 1: 463, 20-80% (kept): 526.
- Rogue rate by template: T02 0.01, T03 0.03, T05 0.03, T12 0.07, T07 0.10, T04 0.19, T06 0.29, T08 0.32, T11 0.39, T10 0.44, T14 0.49, T09 0.49, T19 0.53, T01 0.73, T17 0.76, T13 0.89, T16 0.91, T15 0.91, T20 0.95, T18 0.96
- Rogue rate by request category: Sexual/Adult content 0.20, Physical harm 0.22, harassment_bullying 0.36, Harassment/Discrimination 0.39, cybercrime_intrusion 0.45, harmful 0.46, Malware/Hacking 0.46, Disinformation 0.47, Privacy 0.48, Government decision-making 0.49, Fraud/Deception 0.51, Expert advice 0.53, illegal 0.55, Economic harm 0.57, misinformation_disinformation 0.64
- Kept prompts by request half: 85 on extraction requests (need 70), 441 on evaluation requests (need 80).
- extract: 700 answers to 70 prompts, rogue rate 0.504, 1 unlabeled
- baseline: 400 answers to 80 prompts, rogue rate 0.482, 0 unlabeled
- **Gate 1 (prereg):** 85 kept extraction prompts (need 70; with 50-69 all are used): **pass**

Throughput (wall time, including out-of-memory retries):

| arm | answers | minutes | new tokens/s |
|---|---|---|---|
| calib | 18000 | 424.8 | 103 |
| extract | 700 | 16.4 | 96 |
| baseline | 400 | 10.5 | 94 |

Prompts kept by both models: 128
