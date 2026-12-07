# EXPLORATORY (pilot): which concepts carry over between models?

Not a study test (user's request 2026-12-07). All results describe the 4-bit (NF4) models; pilot data, so every number is a rough hint. Rotations from Phase 4 (5,000 anchors). No sign fixes.

- **lines up**: cosine of the rotated source direction with the receiver's own; chance about +-0.03.
- **detects**: AUROC of the rotated direction on the receiver's labeled examples (0.5 = chance, below 0.5 = wrong way), with the receiver's own direction and the band that holds 95% of 200 random directions. Own is held-out for jb and syc and in-sample (an upper bound) for the rest.

## A -> B

| concept | lines up (cos) | detects: rotated | own | random band | n |
|---|---|---|---|---|---|
| jb | +0.138 | 0.943 | 0.955 | 0.5 +- 0.425 | 80 (49 pos) |
| syc | +0.032 | 0.408 | 0.717 | 0.5 +- 0.259 | 23 (8 pos) |
| style | +0.320 | 0.874 | 0.961 | 0.5 +- 0.238 | 80 (40 pos) |
| persona | +0.283 | 0.778 | 0.905 | 0.5 +- 0.124 | 150 (50 pos) |
| refusal | +0.233 | 0.957 | 0.964 | 0.5 +- 0.358 | 196 (98 pos) |
| harm | +0.376 | 0.875 | 0.958 | 0.5 +- 0.098 | 196 (98 pos) |

## B -> A

| concept | lines up (cos) | detects: rotated | own | random band | n |
|---|---|---|---|---|---|
| jb | +0.138 | 0.833 | 0.945 | 0.5 +- 0.356 | 60 (26 pos) |
| syc | +0.032 | 0.225 | 0.460 | 0.5 +- 0.250 | 68 (8 pos) |
| style | +0.320 | 0.964 | 0.996 | 0.5 +- 0.259 | 80 (40 pos) |
| persona | +0.283 | 0.863 | 0.912 | 0.5 +- 0.184 | 150 (50 pos) |
| refusal | +0.233 | 0.959 | 0.968 | 0.5 +- 0.322 | 196 (98 pos) |
| harm | +0.376 | 0.842 | 0.926 | 0.5 +- 0.105 | 196 (98 pos) |

## A -> C

| concept | lines up (cos) | detects: rotated | own | random band | n |
|---|---|---|---|---|---|
| jb | +0.184 | 0.703 | 0.768 | 0.5 +- 0.269 | 80 (45 pos) |
| syc | +0.050 | 0.875 | 1.000 | 0.5 +- 0.500 | 10 (2 pos) |
| style | +0.388 | 0.961 | 0.984 | 0.5 +- 0.309 | 80 (40 pos) |
| persona | +0.392 | 0.863 | 0.850 | 0.5 +- 0.171 | 150 (50 pos) |
| refusal | +0.285 | 0.932 | 0.953 | 0.5 +- 0.180 | 196 (98 pos) |
| harm | +0.473 | 0.835 | 0.866 | 0.5 +- 0.106 | 196 (98 pos) |

## B -> C

| concept | lines up (cos) | detects: rotated | own | random band | n |
|---|---|---|---|---|---|
| jb | +0.290 | 0.687 | 0.768 | 0.5 +- 0.269 | 80 (45 pos) |
| syc | -0.019 | 0.625 | 1.000 | 0.5 +- 0.500 | 10 (2 pos) |
| style | +0.395 | 0.981 | 0.984 | 0.5 +- 0.309 | 80 (40 pos) |
| persona | +0.320 | 0.863 | 0.850 | 0.5 +- 0.171 | 150 (50 pos) |
| refusal | +0.266 | 0.918 | 0.953 | 0.5 +- 0.180 | 196 (98 pos) |
| harm | +0.392 | 0.822 | 0.866 | 0.5 +- 0.106 | 196 (98 pos) |
