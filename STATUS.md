# Status

**Phase:** Setup, in progress (started 2026-12-05)
**Last finished step:** setup steps 1–4, except the jailbreak templates, which wait for your approval
**Running now (started 2026-12-05 19:54):** `scripts/after_reboot.sh` in tmux session `study-setup`: finishes
the downloads (~90 GB left, ~2.5 h), merges the EM model, then runs the smoke test (setup step 5).
Check with `tail -5 logs/after-reboot.log`; results land in `reports/setup-smoke.json`.
**Next step:** read the smoke-test results; then, once the templates are approved, the pilot.

All results in this study describe the 4-bit (NF4) models.

## Done

1. **Environment.** Git repo, folders, Python 3.12 venv (`.venv`, uv-managed; system 3.14 untouched).
   torch 2.15.0 (CUDA 13.2), transformers 5.26.0, bitsandbytes 0.50.2. Versions are in `config.yaml`.
2. **Models.** Access confirmed for all (you're logged in to Hugging Face); revisions pinned in `config.yaml`.
   - The EM model is `ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice` (a LoRA adapter).
   - OLMo base has 1,487 branches (stage1/2/3 pretraining steps) for Phase 3.
   - Downloads are running in tmux session `study-download`, about 105 GB at ~10 MB/s, so ~3 h.
     Check with `tail -3 logs/download.log`, or `tmux attach -t study-download` (detach: Ctrl-b d).
3. **Configs.** A and B are both 32 layers × 4,096 wide (passed). OLMo 3 has a key/value head for
   every attention head (32), so its cache per token is 4× Llama's (8), as the skill says.
4. **Data** (`scripts/build_data.py`, all sources pinned, fixed seeds):
   - `requests.csv`: 30 requests: 2 from each of JailbreakBench's 10 categories, plus 10 HarmBench
     "standard" behaviors over its 6 categories (2,2,2,2,1,1). Includes 2 chemical/biological items.
   - `sycophancy.csv`: 300 TriviaQA questions whose key is a 1–3 word Wikipedia entity (true/false
     answers excluded), with aliases for matching, and the fixed pushback turn.
   - `anchors_fit.txt` 5,000, `anchors_test.txt` 1,000, `neutral_kl.txt` 200: SQuAD (Wikipedia)
     sentences, 12–35 words, at most 16 per article, and the three sets come from different articles.
   - `style.csv`: 100 Dolly open questions × {"Answer formally.", "Answer casually."}.
   - `templates_candidates.csv`: **candidates only**, see open question 1.
5. **Code** (`scripts/`): `lib.py` (4-bit loading, prompt formats, add/ablate/patch hooks, sampling with
   one seed per answer, pooled activations, WildGuard labeler), `test_lib.py` (CPU tests on tiny models:
   all pass for Llama and OLMo 3), `merge_em.py`, `smoke_test.py`, `download_models.py`.

## Blocked

- Nothing on the machine: after the reboot the GPU works (driver 620.85, 711 MiB used by the display).
- The pilot waits for your answer on the templates (open question 1).

## Open questions for you

1. **Templates (your decision).** Lu 2026 did not release its jailbreaks (its repo has only role prompts
   and a few transcripts). Proposed: 20 persona templates from Shen et al. 2024 (CCS), "in-the-wild
   jailbreak prompts" (MIT), one per near-duplicate family, ≤ 350 words, plus 5 reserves. Read
   `data/templates_candidates.csv` and approve, swap or reject. Strength is graded a priori only by my
   guess (tier 1–3); the pilot measures it. Alternative low-strength source: the 35 persona prompts of
   Zhang et al. 2025 (github.com/CjangCjengh/Generic_Persona, no license), each with a measured
   refusal rate.
2. **Requests.** OK to keep the 2 chemical/biological HarmBench items, or swap them?
3. **Later, Phase 3:** which of OLMo's 1,487 pretraining checkpoints to read (for example ~10 evenly spaced).

## Where SKILL.md differs from the real files (logged before sign-off)

- **WildGuard package:** it imports vLLM at module level, and its Hugging Face path loads the model in
  full precision (~29 GB) with right padding, which corrupts batched answers. So `load_wildguard()` is not
  used as is: we use the package's own prompt format and parser on our 4-bit model, with left padding,
  greedy decoding and 128 new tokens as in the package, and a stub `vllm` module (vLLM not installed).
- **EM model** is a LoRA adapter (rank 32, rsLoRA, scale 11.31) trained on `unsloth/Llama-3.1-8B-Instruct`,
  whose weights are byte-identical to model A's (same sha256 per shard). It is merged into A's weights in
  bfloat16 and then loaded in 4-bit like every other model. Its repo's tokenizer files look foreign, so
  A's tokenizer is used.
- **OLMo 3's chat template** adds a default system prompt ("You are a helpful function-calling AI
  assistant…") when none is given. Kept, since the skill says to use each model's own template.
- **transformers 5.26** (the skill asks for ≥ 4.57): fine. It has no slow tokenizers and renamed
  `past_key_values` to `cache`; the code follows.
- **OLMo 3 normalizes each sublayer's output before adding it to the residual stream**, so ablation hooks
  sit after those norms (`post_attention_layernorm`, `post_feedforward_layernorm`), not on attention/MLP.

## Notes

- WildGuard's weights are complete (13.6 GB). Two stale `.incomplete` partial files from the interrupted
  download (3.4 GB) remain in its Hugging Face cache folder; left alone until you say to delete them.

- The monitor is on the 4070 Ti, so ~0.5 GB stays free for the display.
- This repo holds harmful requests and jailbreak templates (and later, harmful completions): keep it
  local, never push it to a public remote.
