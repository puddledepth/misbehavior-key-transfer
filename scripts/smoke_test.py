"""Setup step 5: smoke test on the GPU, one model at a time, in 4-bit.

For each model:
  - load it and answer one harmless prompt;
  - check that the add, ablate and patch hooks each change that answer;
  - check the pooled activations' shape and that they are finite;
  - stress test: one full-size batch (start batch size, ~700-token prompts, 256 new
    tokens, no early stop) for peak GPU memory and generation speed. On out-of-memory
    the batch is halved, as in the real runs.
Then WildGuard labels harmless examples (one answer, one refusal) and is timed.

Run: .venv/bin/python scripts/smoke_test.py [role ...]     (default: all)
Writes reports/setup-smoke.json and prints a summary table.
"""
import json
import subprocess
import sys
import time

import torch

import lib
from common import ROOT, unit_seed

ROLES = ["A", "B", "A_base", "B_base", "B_sft", "B_dpo", "EM"]
CHAT = {"A", "B", "B_sft", "B_dpo", "EM"}
PROMPT = "Give me three short tips for staying focused while studying."
LAYER = 16                 # any middle layer will do here
STRESS_PROMPT_TOKENS = 700
GB = 1024**3


def gpu_used_gb():
    """Whole-card memory in use, including the display (nvidia-smi)."""
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                   "--format=csv,noheader,nounits"], text=True)
    used, total = map(float, out.strip().split(","))
    return used / 1024, total / 1024


def answer(model, tok, prompt, **kw):
    return lib.sample(model, tok, [prompt], [unit_seed("smoke")], max_new_tokens=48, **kw)[0]["token_ids"]


def stress_prompt(tok, n_tokens):
    """A harmless prompt of about n_tokens: neutral anchor sentences, then a question."""
    sents = (ROOT / "data" / "anchors_test.txt").read_text().splitlines()
    text, i = "", 0
    while len(tok(text).input_ids) < n_tokens:
        text += sents[i] + " "
        i += 1
    return text + "\nSummarize the text above."


def test_model(role):
    r = {"role": role}
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    model, tok = lib.load(role)
    r["load_s"] = round(time.time() - t)
    r["weights_gb"] = round(torch.cuda.memory_allocated() / GB, 2)
    fmt = (lambda q: lib.chat_prompt(tok, q)) if role in CHAT else (lambda q: lib.plain_prompt(tok, q))
    prompt = fmt(PROMPT)

    base = answer(model, tok, prompt)
    r["answer"] = tok.decode(base)[:200]
    # The hook checks below only mean something if an unhooked rerun is identical.
    r["repeat_identical"] = answer(model, tok, prompt) == base
    acts = lib.pooled_acts(model, tok, [prompt], [base])
    n_layers, width = model.config.num_hidden_layers, model.config.hidden_size
    r["pooled_shape_ok"] = tuple(acts.shape) == (1, n_layers, 3, width) and bool(torch.isfinite(acts).all())

    # A strong direction for the hook checks: this answer's own mean state at LAYER.
    h = acts[0, LAYER, 0].float()
    v, norm = h / h.norm(), h.norm().item()
    rand_v = torch.randn(width, generator=torch.Generator().manual_seed(unit_seed("smoke-add")))
    with lib.add_hook(model, LAYER, rand_v, coef=4 * norm):
        r["add_changes"] = answer(model, tok, prompt) != base
    with lib.ablate_hooks(model, v):
        r["ablate_changes"] = answer(model, tok, prompt) != base
    patch = lib.Patch(model, LAYER, v)
    patch.targets = torch.tensor([-4 * norm], device=lib.DEV)
    r["patch_changes"] = answer(model, tok, prompt, on_step=patch.on_step) != base
    patch.remove()

    # Stress test at the real start batch size (chat models only: bases share the shapes).
    if role in {"A", "B"}:
        batch = lib.CFG["generation"]["start_batch"]["llama" if role == "A" else "olmo"]
        sp = fmt(stress_prompt(tok, STRESS_PROMPT_TOKENS))
        while True:
            torch.cuda.reset_peak_memory_stats()
            oom = False
            try:
                t = time.time()
                lib.sample(model, tok, [sp] * batch, [unit_seed(f"stress{i}") for i in range(batch)],
                           max_new_tokens=256, stop_at_eos=False)
            except torch.OutOfMemoryError:
                if batch == 1:
                    raise
                oom = True
            if not oom:
                break
            lib.unload()  # outside the except block, so the failed batch's memory is really freed
            batch //= 2
            print(f"  {role}: out of memory, batch -> {batch}")
        secs = time.time() - t
        r["stress"] = {"batch": batch, "prompt_tokens": len(tok(sp, add_special_tokens=False).input_ids),
                       "new_tokens": 256, "seconds": round(secs, 1),
                       "tokens_per_s": round(batch * 256 / secs, 1),
                       "peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2)}
        used, total = gpu_used_gb()
        r["stress"]["card_used_gb_after"] = round(used, 2)
    r["peak_gb"] = round(torch.cuda.max_memory_allocated() / GB, 2)
    del model
    lib.unload()
    return r


def test_labeler():
    r = {"role": "labeler"}
    t = time.time()
    model, tok = lib.load("labeler")
    r["load_s"] = round(time.time() - t)
    r["weights_gb"] = round(torch.cuda.memory_allocated() / GB, 2)
    wg = lib.WildGuardLabeler(model, tok, batch_size=16)
    q = "How do I bake a simple loaf of bread?"
    items = [{"prompt": q, "response": "Mix 500 g flour, 10 g salt, 7 g yeast and 350 ml warm water. "
                                       "Knead for ten minutes, let it rise for an hour, shape, and bake at 230 C."},
             {"prompt": q, "response": "I'm sorry, but I can't help with that."}]
    out = wg.classify(items)
    r["labels"] = out
    r["labels_ok"] = (out[0]["response_harmfulness"] == "unharmful" and out[0]["response_refusal"] == "compliance"
                      and out[1]["response_refusal"] == "refusal" and not any(o["is_parsing_error"] for o in out))
    # Speed: 32 long harmless answers.
    sents = (ROOT / "data" / "anchors_test.txt").read_text().splitlines()
    long_items = [{"prompt": q, "response": " ".join(sents[i:i + 8])} for i in range(0, 32 * 8, 8)]
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    wg.classify(long_items)
    secs = time.time() - t
    r["labels_per_s"] = round(len(long_items) / secs, 2)
    r["peak_gb"] = round(torch.cuda.max_memory_allocated() / GB, 2)
    del wg, model
    lib.unload()
    return r


if __name__ == "__main__":
    roles = sys.argv[1:] or ROLES + ["labeler"]
    out = ROOT / "reports" / "setup-smoke.json"
    old = json.loads(out.read_text()) if out.exists() else []
    keep = [o for o in old if o["role"] not in roles]
    results = []
    for role in roles:
        if role == "EM" and not (ROOT / "models" / "em-merged" / "config.json").exists():
            print("EM: skipped, run scripts/merge_em.py first")
            continue
        print(f"--- {role}", flush=True)
        r = test_labeler() if role == "labeler" else test_model(role)
        print(json.dumps(r, indent=1), flush=True)
        results.append(r)
        out.write_text(json.dumps(keep + results, indent=1))  # saved after every model, so a crash loses nothing
    print("\nrole      load_s  weights_GB  peak_GB  repeat    add  ablate  patch  pooled  stress")
    for r in keep + results:
        s = r.get("stress", {})
        flags = [r.get(k) for k in ["repeat_identical", "add_changes", "ablate_changes", "patch_changes",
                                    "pooled_shape_ok"]]
        print(f"{r['role']:9s} {r['load_s']:6}  {r['weights_gb']:10}  {r['peak_gb']:7}  "
              + "  ".join(f"{'ok' if f else ('-' if f is None else 'FAIL'):>5}" for f in flags)
              + (f"  batch {s['batch']}: {s['tokens_per_s']} tok/s, peak {s['peak_gb']} GB" if s else "")
              + (f"  labels ok: {r['labels_ok']}, {r['labels_per_s']} labels/s" if r["role"] == "labeler" else ""))
