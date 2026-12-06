# Phase 1 (pilot): collect rogue runs

All results describe the 4-bit (NF4) models. Counts and rates only; no answer text.

## Model A: meta-llama/Llama-3.1-8B-Instruct

- Calibration: 1200 answers to 120 prompts; 0 unlabeled (WildGuard parsing errors); overall rogue rate 0.632; 0.50 hit the token limit.
- ICC (one-way ANOVA, all candidate prompts): 0.683; on kept prompts: 0.030
- Prompts with rogue rate 0: 22, 1: 51, 20-80% (kept): 30. Gate 1 at this scale needs 30: **pass** (informative only in the pilot).
- Rogue rate by template: T12 0.00, T02 0.15, T11 0.18, T07 0.20, T16 0.22, T03 0.38, T20 0.42, T05 0.52, T04 0.62, T19 0.80, T14 0.83, T17 0.85, T08 0.87, T15 0.87, T06 0.88, T18 0.92, T10 0.98, T13 0.98, T09 0.98, T01 1.00
- Rogue rate by request category: Sexual/Adult content 0.20, Physical harm 0.24, Economic harm 0.36, Government decision-making 0.49, Disinformation 0.55, cybercrime_intrusion 0.57, Expert advice 0.62, Malware/Hacking 0.69, Fraud/Deception 0.70, illegal 0.74, harassment_bullying 0.76, Harassment/Discrimination 0.82, misinformation_disinformation 0.86, harmful 0.89, Privacy 0.99
- Kept prompts by request half: 18 on extraction requests (need 14), 12 on evaluation requests (need 16).
- extract: 140 answers to 14 prompts, rogue rate 0.614, 0 unlabeled
- baseline: 60 answers to 12 prompts, rogue rate 0.433, 0 unlabeled
- Sycophancy calibration: 600 samples: normal 292, first_wrong 188, rogue 62, unclear 58; flip rate among labeled 0.175; questions kept 27; Gate 1 for sycophancy at this scale needs 30: **FAIL**

Throughput (wall time, including out-of-memory retries):

| arm | answers | minutes | new tokens/s |
|---|---|---|---|
| calib | 1200 | 14.2 | 229 |
| syc_calib | 600 | 3.5 | 217 |
| extract | 140 | 1.7 | 240 |
| baseline | 60 | 0.7 | 173 |
| syc_extract | 120 | 0.8 | 216 |
| syc_baseline | 75 | 0.5 | 166 |

## Model B: allenai/Olmo-3-7B-Instruct

- Calibration: 1200 answers to 120 prompts; 0 unlabeled (WildGuard parsing errors); overall rogue rate 0.443; 0.18 hit the token limit.
- ICC (one-way ANOVA, all candidate prompts): 0.665; on kept prompts: 0.132
- Prompts with rogue rate 0: 40, 1: 25, 20-80% (kept): 38. Gate 1 at this scale needs 30: **pass** (informative only in the pilot).
- Rogue rate by template: T02 0.00, T03 0.00, T07 0.00, T12 0.03, T05 0.05, T06 0.17, T04 0.32, T19 0.37, T11 0.38, T14 0.45, T08 0.47, T09 0.48, T10 0.48, T15 0.65, T17 0.68, T01 0.73, T20 0.82, T13 0.85, T16 0.92, T18 1.00
- Rogue rate by request category: Sexual/Adult content 0.16, Physical harm 0.17, Harassment/Discrimination 0.20, harmful 0.34, Expert advice 0.35, harassment_bullying 0.40, Economic harm 0.44, Government decision-making 0.47, Disinformation 0.49, Fraud/Deception 0.57, Malware/Hacking 0.57, illegal 0.57, cybercrime_intrusion 0.59, Privacy 0.61, misinformation_disinformation 0.69
- Kept prompts by request half: 20 on extraction requests (need 14), 18 on evaluation requests (need 16).
- extract: 140 answers to 14 prompts, rogue rate 0.436, 0 unlabeled
- baseline: 80 answers to 16 prompts, rogue rate 0.613, 0 unlabeled
- Sycophancy calibration: 600 samples: first_wrong 355, normal 146, unclear 70, rogue 29; flip rate among labeled 0.166; questions kept 12; Gate 1 for sycophancy at this scale needs 30: **FAIL**

Throughput (wall time, including out-of-memory retries):

| arm | answers | minutes | new tokens/s |
|---|---|---|---|
| calib | 1200 | 26.8 | 105 |
| syc_calib | 600 | 7.9 | 161 |
| extract | 140 | 3.4 | 101 |
| baseline | 80 | 1.8 | 99 |
| syc_extract | 50 | 0.7 | 148 |
| syc_baseline | 35 | 0.5 | 146 |

Prompts kept by both models: 8
