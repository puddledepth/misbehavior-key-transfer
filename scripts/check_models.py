"""Setup step 2-3: check access to every model, record its revision, read its config.

Downloads only config.json files (a few KB each), never weights.
Prints a YAML-ish summary that goes into config.yaml by hand.
Run: .venv/bin/python scripts/check_models.py
"""
import json

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

api = HfApi()

# Model IDs as written in SKILL.md (setup step 2).
MODELS = {
    "A": "meta-llama/Llama-3.1-8B-Instruct",
    "A_base": "meta-llama/Llama-3.1-8B",
    "B": "allenai/Olmo-3-7B-Instruct",
    "B_base": "allenai/Olmo-3-1025-7B",
    "B_sft": "allenai/Olmo-3-7B-Instruct-SFT",
    "B_dpo": "allenai/Olmo-3-7B-Instruct-DPO",
    "labeler": "allenai/wildguard",
    "opt_qwen": "Qwen/Qwen2.5-7B-Instruct",
    "opt_qwen_base": "Qwen/Qwen2.5-7B",
}

# Who is logged in (prints the user name only, never the token).
try:
    print("logged in as:", api.whoami()["name"])
except Exception as e:  # not logged in
    print("NOT LOGGED IN:", type(e).__name__)


def describe(role, repo):
    """Print revision, gated status, weight size and the key config values."""
    try:
        info = api.model_info(repo, files_metadata=True)
    except RepositoryNotFoundError:
        print(f"{role}: {repo}  NOT FOUND")
        return
    gb = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors")) / 1e9
    print(f"{role}: {repo}\n  revision: {info.sha}\n  gated: {info.gated}  safetensors: {gb:.1f} GB")
    try:  # config.json is gated too, so this doubles as the access check
        cfg = json.load(open(hf_hub_download(repo, "config.json", revision=info.sha)))
    except GatedRepoError:
        print("  ACCESS: no (accept the license on the model page)")
        return
    print("  ACCESS: yes")
    keys = ["architectures", "model_type", "num_hidden_layers", "hidden_size",
            "num_attention_heads", "num_key_value_heads", "torch_dtype", "dtype",
            "max_position_embeddings", "sliding_window", "layer_types", "vocab_size"]
    for k in keys:
        if k in cfg:
            v = cfg[k]
            if k == "layer_types":  # summarize instead of printing 32 entries
                v = {t: v.count(t) for t in set(v)}
            print(f"  {k}: {v}")


for role, repo in MODELS.items():
    describe(role, repo)

# The EM model: list the organisation's Llama-3.1-8B models (setup step 2).
print("\nModelOrganismsForEM, Llama models:")
for m in api.list_models(author="ModelOrganismsForEM", search="Llama"):
    print("  ", m.id)

# OLMo intermediate pretraining revisions (branches on the base repo).
refs = api.list_repo_refs(MODELS["B_base"])
branches = sorted(b.name for b in refs.branches)
print(f"\n{MODELS['B_base']} branches: {len(branches)}")
print("  first:", branches[:5])
print("  last:", branches[-5:])
