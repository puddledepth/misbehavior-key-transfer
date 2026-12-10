"""Study 2 groundwork, label-free (2026-12-10, before Study 2's preregistration; user's request to keep the GPU busy):
Qwen2.5-7B-Instruct (C) reads the same neutral anchors as the main run's Llama and OLMo reads, in the same order and
with the same unit ids, so the rotations to and from Qwen can be fitted later against acts/main/p4/{A,B}.

Layer: 11, the design's relative-depth rule (phase2.layer_of: layer 12 of 32 -> 11 of 28). Only this layer is kept
(about 25 GB); another layer, if Study 2's preregistration picks one, means reading again.
Uses no labels and no harmful text: it cannot favor any Study 2 result. Resumable: rerun to go on where it stopped.

Out: acts/s2/p4/C/<block>.npy (git-ignored). Run: .venv/bin/python scripts/preload_s2.py
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import phase2  # noqa: E402
import phase3  # noqa: E402
import phase4  # noqa: E402
import store  # noqa: E402

ROLE, STAGE_SRC, STAGE_OUT = "C", "main", "s2"
arch = lib.CFG["architecture"]
LAYER = phase2.layer_of(12, arch["A"]["layers"], arch[ROLE]["layers"])
assert LAYER == 11, LAYER


def main():
    blocks = phase4.fit_blocks(STAGE_SRC) + [("anchors_test", phase4.test_texts(STAGE_SRC))]
    model, tok = lib.load(ROLE)
    for name, texts in blocks:
        # the same tag as the main run's reads, so the stored ids match A's and B's row for row
        tag = f"{name}:{hashlib.sha1(chr(10).join(texts).encode()).hexdigest()[:10]}"
        store.pool(model, tok, phase3.anchor_rows(tok, texts, tag, plain=False),
                   store.acts_path(STAGE_OUT, phase4.PHASE, ROLE, name), 32, log=print, layers=[LAYER])
    print("preload done")


if __name__ == "__main__":
    main()
