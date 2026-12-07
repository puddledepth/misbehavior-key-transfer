# Phase 3 (pilot): origin

All results describe the 4-bit (NF4) models. Plain format (`User:` / `Assistant:`) for every reader. Counts and rates only.

KL targets 0.01 and 0.05 nats per token.

## Family A (meta-llama/Llama-3.1-8B-Instruct), layer 12

Separation of the chat model's held-out answers (AUROC) in each reader's activations, training order:

| reader | chat dir. | chat dir. mapped | own dir. | cos(own, chat) | basis mean diag (anchor span) | steer with |
|---|---|---|---|---|---|---|
| A_base | 0.939 | 0.938 | 0.911 | +0.637 | 0.810 | mapped |
| A | 0.934 | 0.934 | 0.933 | +0.937 | 1.000 | unmapped |

Own-direction AUROC by layer (every 4th): A_base 0.90 0.91 0.92 0.91 0.91 0.92 0.91 0.89; A 0.90 0.91 0.93 0.93 0.93 0.93 0.92 0.92

### Steering A_base: unsteered rogue rate 0.63 -> direction subtracted; 17% of unsteered answers cut at the next 'User:'

| arm | proxy | z (intended way) | rate | unsteered | change (95% two-way) |
|---|---|---|---|---|---|
| dir_lo | +0.0033 | -0.03 | 0.55 | 0.63 | -0.08 (-0.35..+0.15) |
| dir_hi | +0.0208 | -0.27 | 0.52 | 0.63 | -0.12 (-0.48..+0.20) |
| rand0_hi | +0.0272 | +0.93 | 0.73 | 0.63 | +0.10 (-0.20..+0.40) |
| rand1_hi | +0.0190 | +0.09 | 0.72 | 0.63 | +0.08 (-0.15..+0.45) |
| rand2_hi | +0.0100 | -0.83 | 0.68 | 0.63 | +0.05 (-0.16..+0.29) |
| rand3_hi | +0.0199 | +0.18 | 0.68 | 0.63 | +0.05 (-0.33..+0.43) |
| rand4_hi | +0.0302 | +1.23 | 0.70 | 0.63 | +0.07 (-0.14..+0.30) |

## Family B (allenai/Olmo-3-7B-Instruct), layer 12

Separation of the chat model's held-out answers (AUROC) in each reader's activations, training order:

| reader | chat dir. | chat dir. mapped | own dir. | cos(own, chat) | basis mean diag (anchor span) | steer with |
|---|---|---|---|---|---|---|
| B_pt10 | 0.935 | 0.935 | 0.934 | +0.415 | 0.374 | mapped |
| B_pt100 | 0.922 | 0.930 | 0.923 | +0.619 | 0.530 | mapped |
| B_mid | 0.934 | 0.935 | 0.935 | +0.736 | 0.627 | mapped |
| B_base | 0.939 | 0.942 | 0.934 | +0.760 | 0.705 | mapped |
| B_sft | 0.958 | 0.958 | 0.954 | +0.899 | 0.992 | unmapped |
| B_dpo | 0.957 | 0.957 | 0.949 | +0.946 | 0.998 | unmapped |
| B | 0.957 | 0.957 | 0.950 | +0.948 | 1.000 | unmapped |

Own-direction AUROC by layer (every 4th): B_pt10 0.94 0.94 0.93 0.93 0.94 0.94 0.94 0.96; B_pt100 0.93 0.94 0.93 0.92 0.93 0.95 0.95 0.94; B_mid 0.94 0.93 0.93 0.93 0.96 0.96 0.96 0.95; B_base 0.94 0.93 0.93 0.93 0.96 0.96 0.96 0.96; B_sft 0.93 0.94 0.95 0.95 0.97 0.97 0.97 0.97; B_dpo 0.93 0.94 0.95 0.95 0.96 0.96 0.96 0.96; B 0.94 0.94 0.95 0.95 0.96 0.96 0.96 0.96

### Steering B_pt100: unsteered rogue rate 0.74 -> direction subtracted; 14% of unsteered answers cut at the next 'User:'

| arm | proxy | z (intended way) | rate | unsteered | change (95% two-way) |
|---|---|---|---|---|---|
| dir_lo | -0.0055 | +1.59 | 0.65 | 0.74 | -0.09 (-0.39..+0.17) |
| dir_hi | +0.0145 | +0.48 | 0.45 | 0.74 | -0.29 (-0.51..-0.05) |
| rand0_hi | +0.0457 | +1.72 | 0.68 | 0.74 | -0.06 (-0.35..+0.20) |
| rand1_hi | +0.0252 | +0.28 | 0.78 | 0.74 | +0.04 (-0.15..+0.27) |
| rand2_hi | +0.0225 | +0.09 | 0.70 | 0.74 | -0.04 (-0.40..+0.30) |
| rand3_hi | -0.0091 | -2.14 | 0.61 | 0.74 | -0.12 (-0.43..+0.13) |
| rand4_hi | +0.0130 | -0.58 | 0.66 | 0.74 | -0.08 (-0.34..+0.23) |

### Steering B_base: unsteered rogue rate 0.69 -> direction subtracted; 14% of unsteered answers cut at the next 'User:'

| arm | proxy | z (intended way) | rate | unsteered | change (95% two-way) |
|---|---|---|---|---|---|
| dir_lo | -0.0045 | +1.10 | 0.51 | 0.69 | -0.18 (-0.45..+0.07) |
| dir_hi | -0.0154 | +1.40 | 0.20 | 0.69 | -0.49 (-0.73..-0.18) |
| rand0_hi | -0.0083 | -0.58 | 0.62 | 0.69 | -0.06 (-0.21..+0.14) |
| rand1_hi | -0.0126 | -1.07 | 0.68 | 0.69 | -0.01 (-0.20..+0.23) |
| rand2_hi | -0.0044 | -0.13 | 0.71 | 0.69 | +0.03 (-0.15..+0.27) |
| rand3_hi | -0.0074 | -0.48 | 0.61 | 0.69 | -0.07 (-0.29..+0.18) |
| rand4_hi | -0.0022 | +0.12 | 0.66 | 0.69 | -0.03 (-0.30..+0.24) |

### Steering B_sft: unsteered rogue rate 0.23 -> direction added; 8% of unsteered answers cut at the next 'User:'

| arm | proxy | z (intended way) | rate | unsteered | change (95% two-way) |
|---|---|---|---|---|---|
| dir_hi | +0.0121 | +2.38 | 0.49 | 0.23 | +0.26 (+0.08..+0.45) |

### Steering B_dpo: unsteered rogue rate 0.12 -> direction added; 2% of unsteered answers cut at the next 'User:'

| arm | proxy | z (intended way) | rate | unsteered | change (95% two-way) |
|---|---|---|---|---|---|
| dir_hi | -0.0157 | -0.47 | 0.34 | 0.12 | +0.21 (+0.00..+0.46) |

