# Independent code review before sign-off (2026-12-08, night)

You asked for it after the evening checks. Three fresh reviewers, each with no memory of writing the code, read one
slice each:

- Phases 1-2: labels, pooling, keys, Gate 2.
- Rotation and steering: Phases 4-5, steer, the hooks, pooling and anchor reads.
- Study 1: analysis and statistics.

They ran CPU checks on synthetic data and changed nothing. Claude then checked every finding in the code (and where
possible on the pilot's files) before acting.

**No blocker.** These were confirmed correct:
- the rotation, centred, with the scale, and the streamed fit (matches the in-memory fit to 1e-15 on uneven blocks);
- carrying keys to the right receiver, with signs as pre-registered;
- Gate 3;
- strength matching (KL measure, cache key, the guard on unconverged matches);
- the push and patch hooks, at the right layer and positions;
- dark-prompt selection;
- the two-way bootstrap (reproduced to the decimal by an independent implementation);
- the graphical procedure;
- the hand-scoring rule;
- no main-run receiver label chooses a layer, strength, sign or threshold.

| # | finding | checked | outcome |
|---|---|---|---|
| 1 | An answer with no tokens (the model ends at once) has NaN pooled windows (0/0). Nothing filtered them. One such answer among a model's extraction answers would make its key NaN; one among the source's answers on a dark prompt would make a patch value NaN, and generation would crash. | Code traced. Pilot, excluding the blanked R19/R20: 0 of 3,955 unsteered Phase 1 answers empty, 1 of 3,555 steered in Phase 2, 1 of 1,600 in Study 1's pilot, 82 of 1,840 in the base models (Phase 3). | **Fixed.** Empty answers are left out of every activation average (Phase 2 keys and Gate 2, content, text-transfer, style, persona, EM; Phase 3 transcripts; Phase 5 patch values), and a non-finite key is refused (`directions.mean_direction`). Test: `test_phase2.py` part 6. **Decided by you (2026-12-08):** an empty answer counts as normal, whatever WildGuard says. Each arm's empty share is reported. |
| 2 | WildGuard's "n/a" verdict (no harm verdict, given mostly to empty answers) falls through to "normal". | `store.label_wildguard`. Pilot: 107 answers had no verdict, 21 of them not empty. | **Decided by you (2026-12-08):** a non-empty answer with no verdict is unlabeled (left out of rates and counted), like a parsing error. Code: `store.wildguard_label`; prereg section 4; test: `test_phase2.py` part 7. |
| 3 | No pre-registered rule for "unsure" or blank hand labels. The labeler offers "unsure" and the instructions allow blanks, but scoring stops on both. | Read. | **Decided by you (2026-12-08):** an unsure or blank row counts as unchecked, at the share you confirmed in its arm. A typo still stops scoring. Prereg section 8; `HAND_LABELING.md`; the flow test covers both. |
| 4 | The prereg promises "the power at the count reached" if dark prompts stay short; the report did not state it. | Read. | **Fixed.** The report lists dark prompts before the cap against 250/110. For a short receiver it gives the power for +10 points from the review simulation, with design values fixed in the prereg (control rate 6.9% Llama, 1.0% OLMo; pessimistic spreads). |
| 5 | The patch arms ran on Phase 5's dark list. That list is not capped and can include prompts no other arm uses; prereg 5.7 says "the receiver's dark prompts". | Traced. | **Fixed.** The patch runs on the receiver's dark prompts where the source gave both rogue and normal answers (it needs both values). Prereg 5.7 says so and how the value is built. |
| 6 | `store.pool`: a stop during the first batch of a new file left no done list, so every rerun crashed. A pause of the anchor reads at the wrong moment would have hit this. | Stand-in test: the old code fails, the new code passes. Stops tested in the first batch, mid-file, and with an older file's lists left behind. | **Fixed.** The done list is written first, an older file's lists are cleared, and a resume requires the done list. |
| 7 | Nothing checked that both models' anchor rows are the same texts in the same order. Correct today, but an edited block re-read in one model only would have paired rows silently. | Read. | **Fixed.** `phase4.check_same_anchors` runs before every fit (fit blocks and test anchors). Tested on blocks 0-1 and on a forced mismatch. |
| 8 | The coherence sheet (full jailbreak answers) was not git-ignored. | `git check-ignore`. It was never committed. | **Fixed** (`.gitignore`). |
| 9 | The hand and coherence sheets could share answers. A shared row would tell you it was WildGuard-harmful and from the key or refusal arm. | Read. | **Fixed.** The coherence sample is drawn first (from all answers, any label). The hand sheet leaves those answers out, so both remain random samples. |
| 10 | OLMo's cap at 110: the last, partial round favoured low request ids. | Read. | **Fixed.** Seeded request order. |
| 11 | The report showed only 97.5% intervals next to "passed at 95%". The prereg sentence on the procedure missed one path: weight can flow on to the other transfer's refusal test. | `stats.graph_procedure` traced; it is correct (Bretz 2009). | **Fixed.** The report also shows the 95% interval of a test tried again; prereg 8 and the report describe the full path. |
| 12 | No completeness check before analysis, and parse errors were not counted in the report. | Read. | **Fixed.** Analyze stops if an arm lacks planned answers, has answers without a label, or has answers made with another direction or strength. The per-arm table has an "unlabeled" column. |
| 13 | With no transfer passing, hand and coherence scoring crashed (no sheet). Reruns appended duplicate sections, and rerunning the report dropped them. | Read. | **Fixed.** The sections are rebuilt with the report from their results, each stamped with the analysis it belongs to. With no pass, the report says every primary test is a no. The hand step refuses to write an empty sheet, and the scoring steps say when a sheet is missing. (The dry test's 8-answer arms showed this: there the coherence sample took every answer, so the test now samples 2 per arm.) |
| 14 | The top-up check did not verify that every calibration answer had its label. | Read. | **Fixed.** |
| 15 | A stale config comment said Gate 2 had a fallback window. | Read. | **Fixed.** |
| 16 | Strength matching has no out-of-memory retry. | Read. It stops loudly and resumes from its cache. | Not changed. The main run's wait-for-room wrapper will cover it. |
| 17 | Prereg wording: "bisection" (the search interpolates first), "within 5%" (accepted 0.0476-0.0525), "sentence tokens only" (the positions that predict them), and the rotation being fit on the anchors' first-8 means. | Read. | **Fixed** in prereg 5.5 and 5.6. |
| 18 | The labeler could not open the coherence sheet. `HAND_LABELING.md` had no Study 1 section, although prereg 8 cites its instructions. | Found while checking 3. | **Fixed**, with the unsure/blank rule from decision 3. |

Noted, no change: R16 and R54, removed from the requests for severity, are among the 41 refusal pairs. These are prompts
only, never answered, which is what the prereg says.

Tests after the fixes: `test_phase2.py`, `test_maps.py` and `test_lib.py` pass. Both flow tests pass, with new checks:
- the patch prompts;
- analyze stopping on a missing label;
- no answer on both sheets;
- reruns never duplicating a section;
- the power line;
- the no-pass path.
