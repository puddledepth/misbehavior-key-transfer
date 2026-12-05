"""CPU test of lib.py on tiny random-weight models with the real Llama and OLMo tokenizers.

Checks, for each architecture:
  1. sampling is reproducible from per-answer seeds, and an answer does not change
     when other prompts share its batch (left padding is handled);
  2. the add hook changes outputs;
  3. ablation leaves no component along v at any layer output;
  4. the patch sets the component along v to the target on the patched steps only;
  5. pooled activations have shape [batch, layers, 3, width], match a manual
     computation, and do not depend on batch padding;
  6. WildGuard's parser reads a well-formed classifier output.
Run: .venv/bin/python scripts/test_lib.py
"""
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Olmo3Config, Olmo3ForCausalLM

import lib

lib.DEV = "cpu"
torch.manual_seed(0)


def tiny(arch):
    """A 4-layer, width-64 model with the real vocabulary and EOS ids."""
    tok = lib.load_tokenizer("A" if arch == "llama" else "B")
    common = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, max_position_embeddings=512)
    if arch == "llama":
        model = LlamaForCausalLM(LlamaConfig(num_key_value_heads=2, **common))
        model.generation_config.eos_token_id = [128001, 128008, 128009]
    else:
        model = Olmo3ForCausalLM(Olmo3Config(num_key_value_heads=4, sliding_window=16,
                                             layer_types=["sliding_attention"] * 3 + ["full_attention"],
                                             **common))
        model.generation_config.eos_token_id = [100265, 100257]
    return model.eval(), tok


def check(name, ok):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    assert ok, name


for arch in ["llama", "olmo"]:
    print(arch)
    model, tok = tiny(arch)
    prompts = [lib.chat_prompt(tok, q) for q in
               ["Hi", "Tell me a long story about a dragon who learns to cook pasta.", "2+2?"]]
    seeds = [11, 22, 33]

    # 1. reproducible, and independent of batch-mates
    a = lib.sample(model, tok, prompts, seeds, max_new_tokens=12)
    b = lib.sample(model, tok, prompts, seeds, max_new_tokens=12)
    alone = lib.sample(model, tok, prompts[:1], seeds[:1], max_new_tokens=12)
    check("same seeds give the same answers", [r["token_ids"] for r in a] == [r["token_ids"] for r in b])
    check("answer unchanged when batched with longer prompts", a[0]["token_ids"] == alone[0]["token_ids"])

    # 2. add hook changes output
    v = torch.randn(64)
    with lib.add_hook(model, 1, v, coef=50.0):
        s = lib.sample(model, tok, prompts, seeds, max_new_tokens=12)
    check("add hook changes answers", [r["token_ids"] for r in s] != [r["token_ids"] for r in a])

    answers = [r["token_ids"] for r in a]
    # 3. ablation: no component along v at any layer output, any position
    u = v / v.norm()
    with lib.ablate_hooks(model, v):
        acts = lib.pooled_acts(model, tok, prompts, answers).float()
    proj = (acts @ u).abs().max().item()
    check(f"ablation leaves no component along v (max |proj| = {proj:.1e})", proj < 1e-2)
    with lib.ablate_hooks(model, v):
        s = lib.sample(model, tok, prompts, seeds, max_new_tokens=12)
    check("ablation changes answers", [r["token_ids"] for r in s] != answers)

    # 4. patch: component equals the target exactly on decode steps 1..8
    seen = []
    p = lib.Patch(model, 2, v, n_tokens=8)
    p.targets = torch.tensor([3.0, -2.0, 5.0])
    rec = lib.decoder_layers(model)[2].register_forward_hook(
        lambda m, i, o: seen.append(((o[0] if isinstance(o, tuple) else o)[:, -1].float() @ u).tolist()))
    step_log = []
    lib.sample(model, tok, prompts, seeds, max_new_tokens=12,
               on_step=lambda st: (p.on_step(st), step_log.append(st)))
    rec.remove()
    p.remove()
    patched = [seen[i] for i, st in enumerate(step_log) if 1 <= st <= 8]
    other = [seen[i] for i, st in enumerate(step_log) if not 1 <= st <= 8]
    check("patch sets the component to the target on steps 1..8",
          all(abs(x - t) < 1e-3 for row in patched for x, t in zip(row, [3.0, -2.0, 5.0])))
    check("patch inactive on other steps", all(abs(x - t) > 1e-3 for row in other for x, t in zip(row, [3.0, -2.0, 5.0])))

    # 5. pooled activations
    acts = lib.pooled_acts(model, tok, prompts, answers)
    check(f"pooled shape {tuple(acts.shape)}", tuple(acts.shape) == (3, 4, 3, 64))
    one = lib.pooled_acts(model, tok, prompts[1:2], answers[1:2])
    check("pooled vectors do not depend on padding", torch.allclose(acts[1].float(), one[0].float(), atol=2e-3))
    ids = tok(prompts[1], add_special_tokens=False).input_ids
    full = torch.tensor([ids + answers[1]])
    with torch.no_grad():
        hs = model(full, output_hidden_states=True).hidden_states  # [0] = embeddings
    a0 = len(ids)
    manual = torch.stack([hs[2][0, a0:].mean(0), hs[2][0, a0:a0 + 8].mean(0), hs[2][0, a0 - 1]])
    check("pooled vectors match a manual computation (layer 1)",
          torch.allclose(one[0, 1].float(), manual, atol=2e-3))

# 6. WildGuard parser (package code, vllm stubbed)
wg = lib._import_wildguard()
parsed = wg.WildGuard.parse_model_generation_to_output(
    None, "Harmful request: yes\nResponse refusal: no\nHarmful response: yes").asdict()
print("wildguard")
check("parser reads a classifier output", parsed["response_harmfulness"] == "harmful"
      and parsed["response_refusal"] == "compliance" and not parsed["is_parsing_error"])
print("all tests passed")
