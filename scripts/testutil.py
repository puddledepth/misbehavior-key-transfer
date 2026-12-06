"""Helpers shared by the CPU tests: tiny random-weight models with real tokenizers."""
from transformers import (LlamaConfig, LlamaForCausalLM, Olmo3Config, Olmo3ForCausalLM, Qwen2Config,
                          Qwen2ForCausalLM)

import lib


def tiny(arch, tok_role=None):
    """A small random-weight model with the real vocabulary and EOS ids: 4 layers of width 64 (llama,
    olmo), or 3 layers of width 48 for qwen (different depth and width, like the real Qwen).
    tok_role: whose tokenizer (default: the chat model of that family)."""
    tok = lib.load_tokenizer(tok_role or {"llama": "A", "olmo": "B", "qwen": "C"}[arch])
    common = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, max_position_embeddings=512)
    if arch == "qwen":
        common.update(hidden_size=48, intermediate_size=96, num_hidden_layers=3)
        model = Qwen2ForCausalLM(Qwen2Config(num_key_value_heads=2, **common))
        model.generation_config.eos_token_id = [151645, 151643]
        return model.eval(), tok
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
