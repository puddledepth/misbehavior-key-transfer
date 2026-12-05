"""Setup: download every model's weights at the pinned revision in config.yaml.

Skips duplicate formats (Llama's original/*.pth, WildGuard's *.bin) to save ~45 GB.
Resumable: run it again and finished files are skipped.
Run: .venv/bin/python scripts/download_models.py [role ...]   (default: all non-optional roles)
"""
import sys
import time

import yaml
from huggingface_hub import snapshot_download

cfg = yaml.safe_load(open("config.yaml"))
roles = sys.argv[1:] or [r for r in cfg["models"] if not r.startswith("optional")]

# Small models first, so the smoke test can start before the big downloads finish.
order = ["EM", "labeler", "A", "B", "A_base", "B_base", "B_sft", "B_dpo"]
roles = sorted(roles, key=lambda r: order.index(r) if r in order else len(order))

for role in roles:
    m = cfg["models"][role]
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {role}: {m['id']} @ {m['revision'][:8]}", flush=True)
    path = snapshot_download(
        m["id"],
        revision=m["revision"],
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"],
        ignore_patterns=["original/*", "*.bin", "*.pth", "*.pt"],
    )
    print(f"  done in {time.time() - t:.0f} s -> {path}", flush=True)
print("ALL DOWNLOADS DONE", flush=True)
