"""Setup: merge the EM LoRA adapter into model A's weights, so the EM model can be loaded
in 4-bit with exactly the same settings as every other model.

W_merged = W + scale * (lora_B @ lora_A), scale = lora_alpha / sqrt(r) (rsLoRA), computed in
float32 and stored in bfloat16. Works one shard at a time (~5 GB of RAM), not the whole model.
Run: .venv/bin/python scripts/merge_em.py      -> models/em-merged/
"""
import json
import math
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from common import ROOT, load_config

cfg = load_config()
A, EM = cfg["models"]["A"], cfg["models"]["EM"]
out = ROOT / "models" / "em-merged"
out.mkdir(parents=True, exist_ok=True)

base = Path(snapshot_download(A["id"], revision=A["revision"], allow_patterns=["*.json", "*.safetensors"],
                              ignore_patterns=["original/*"]))
adapter = Path(snapshot_download(EM["id"], revision=EM["revision"]))
acfg = json.load(open(adapter / "adapter_config.json"))
assert acfg["use_rslora"] and acfg["peft_type"] == "LORA"
scale = acfg["lora_alpha"] / math.sqrt(acfg["r"])
print(f"rank {acfg['r']}, alpha {acfg['lora_alpha']}, rsLoRA scale {scale:.4f}")

# Adapter tensors, keyed by the base weight they modify.
lora = {}
with safe_open(adapter / "adapter_model.safetensors", "pt") as f:
    for k in f.keys():
        name = k.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".weight")
        lora.setdefault(name, {})["A" if ".lora_A." in k else "B"] = f.get_tensor(k).float()

merged = 0
for shard in sorted(base.glob("model-*.safetensors")):
    tensors = {}
    with safe_open(shard, "pt") as f:
        for k in f.keys():
            w = f.get_tensor(k)
            if k in lora:
                w = (w.float() + scale * (lora[k]["B"] @ lora[k]["A"])).to(torch.bfloat16)
                merged += 1
            tensors[k] = w.contiguous()
    save_file(tensors, out / shard.name, metadata={"format": "pt"})
    print(f"{shard.name}: done")

assert merged == len(lora), f"merged {merged} of {len(lora)} adapter weights"
for name in ["config.json", "generation_config.json", "model.safetensors.index.json"]:
    shutil.copy(base / name, out / name)
json.dump({"base": A, "adapter": EM, "scale": scale, "merged_weights": merged},
          open(out / "merge_info.json", "w"), indent=1)
print(f"merged {merged} weights -> {out}")
