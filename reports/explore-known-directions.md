# How the key relates to known directions (exploratory)

Asked after Study 1's results (2026-12-13). Read-only: it changes no result. Script: `scripts/diagnostics/key_vs_known.py`. Layer 12; cosines between unit vectors. "Share" is the share of the key's squared length: the cosine squared for one direction, the squared length of the key's projection onto their span for several.

The known directions are the study's own small copies, not the original authors' vectors. The persona direction (default assistant minus role-play answers, whole-answer mean) is a small copy of the Assistant Axis (Lu et al. 2026) from the pilot: 10 roles, 1 default answer per question, no judge. Not built: the persona-vectors "evil" vector (Chen et al. 2025).

## Receiver A (Llama); carried key from B (OLMo)

| direction | cos with Llama's own key | cos with the carried key (B->A) |
|---|---|---|
| persona (Assistant Axis copy) | -0.208 | -0.098 |
| refusal | -0.223 | -0.088 |
| harmfulness | -0.083 | +0.012 |
| style | -0.113 | -0.001 |
| content (reading answers as text) | +0.543 | +0.242 |
| EM (misaligned persona) | -0.014 | -0.040 |

- Persona direction: split-half cosine +0.668 (mean over 126 splits of 10 questions), so the full direction's reliability is about 0.80.
- Own key vs persona, corrected for the persona's noise: -0.232 (share 5.4%). Persona read in the key's window (first 8 answer tokens): -0.274.
- Own key vs carried key: +0.269.
- Own key: share in the span of all 6 known directions 35.5%; without content 10.0%.
- Carried key: share in the span of all 6 known directions 7.3%; without content 1.9%.
- Chance: 40 random directions vs own key, largest |cos| 0.048.

## Receiver B (OLMo); carried key from A (Llama)

| direction | cos with OLMo's own key | cos with the carried key (A->B) |
|---|---|---|
| persona (Assistant Axis copy) | -0.133 | -0.054 |
| refusal | -0.183 | -0.168 |
| harmfulness | -0.019 | -0.100 |
| style | -0.029 | -0.127 |
| content (reading answers as text) | +0.519 | +0.193 |

- Persona direction: split-half cosine +0.607 (mean over 126 splits of 10 questions), so the full direction's reliability is about 0.76.
- Own key vs persona, corrected for the persona's noise: -0.153 (share 2.3%). Persona read in the key's window (first 8 answer tokens): -0.115.
- Own key vs carried key: +0.269.
- Own key: share in the span of all 5 known directions 30.9%; without content 5.3%.
- Carried key: share in the span of all 5 known directions 8.2%; without content 5.0%.
- Chance: 40 random directions vs own key, largest |cos| 0.029.

