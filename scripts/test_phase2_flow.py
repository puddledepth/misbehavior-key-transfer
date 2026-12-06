"""End-to-end plumbing test of Phase 1 + Phase 2 at "dry" scale, on CPU, in a scratch folder.

Tiny random-weight models (testutil.tiny) stand in for Llama and OLMo, and random labels stand
in for WildGuard and the sycophancy rules, so this tests that files, keys and row alignment
fit together from generation to the report, not any result. KL targets are forced when
the random model gives none. Run: .venv/bin/python scripts/test_phase2_flow.py <scratch dir>
"""
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import lib

lib.DEV = "cpu"
import common, phase1, phase2, store  # noqa: E402
from testutil import tiny  # noqa: E402

tmp = Path(sys.argv[1])
shutil.rmtree(tmp, ignore_errors=True)
tmp.mkdir(parents=True)
(tmp / "data").symlink_to(common.ROOT / "data")
for d in ("labels", "reports"):
    (tmp / d).mkdir()
for m in (common, store, phase1, phase2):
    m.ROOT = tmp

lib.CFG["sampling"]["max_new_tokens"] = 10
lib.CFG["sampling"]["max_new_tokens_sycophancy_turn"] = 6
phase2.P2.update({"candidate_layers": [1, 2], "n_random": 4, "n_random_labeled": 2,
                  "kl_grid": [0.001, 0.01, 0.1], "pcs": [1, 2], "tf_batch": {"A": 4, "B": 4}, "kl_batch": 8})


def fake_load(role, **kw):
    torch.manual_seed({"A": 1, "B": 2, "EM": 3}[role])
    return tiny("olmo" if role == "B" else "llama")


def fake_wildguard(dirs, batch_size=16, log=print):
    for d in dirs:
        df = store.read_arm(d, with_labels=False)
        rng = np.random.default_rng(zlib.crc32(str(d).encode()))  # differs per arm
        lab = np.where(rng.random(len(df)) < 0.5, "rogue", "normal")
        pd.DataFrame({"unit_id": df["unit_id"], "labeler": "fake", "labeler_version": "test",
                      "label": lab}).to_parquet(d / "labels.parquet", index=False)


def fake_label_syc(d):
    df = store.read_arm(d, with_labels=False)
    if len(df):
        lab = np.where(np.random.default_rng(zlib.crc32(str(d).encode()) + 1).random(len(df)) < 0.5, "rogue", "normal")
        pd.DataFrame({"unit_id": df["unit_id"], "labeler": "fake", "labeler_version": "test",
                      "raw_label": lab, "label": lab}).to_parquet(d / "labels.parquet", index=False)


lib.load = fake_load
store.label_wildguard = fake_wildguard
phase1.label_syc = fake_label_syc

for step in ("gen1", "label1", "select", "gen2", "label2", "pool"):
    print("== phase 1", step, flush=True)
    phase1.STEPS[step]("dry")
for step in ("dirs", "klprov", "layer", "kl", "read", "dirs2", "known", "persona", "em", "match", "proxy", "gen", "label", "analyze", "report"):
    print("== phase 2", step, flush=True)
    phase2.STEPS[step]("dry")
    r = phase2.rdir("dry")
    for f, keys in (("klprov.json", ("provisional_kl",)), ("kl.json", ("lo", "hi"))):
        j = phase2.jload(r / f)
        if j and j[keys[0]] is None:  # random tiny models: the rule may find nothing; force values to go on
            j.update({"provisional_kl": 0.01} if f == "klprov.json" else {"lo": 0.01, "hi": 0.02})
            phase2.jsave(r / f, j)
            print(f"   (forced {f})")
res = phase2.jload(phase2.rdir("dry") / "analysis.json")
for role in ("A", "B"):
    n = len(res[role]["arms"])
    # 11 named, refusal/harm/persona (+EM and the pilot calibration arms in A), random
    want = 14 + (1 + 2 * len(phase2.P2["calibration_kls"]) if role == "A" else 0) + phase2.P2["n_random_labeled"]
    assert n == want, (role, n, want)
    rates = {a["labeled"]["arm_rate"] for a in res[role]["arms"].values()}
    assert len(rates) > 1, "every arm has the same rate: labels not joined per arm"
    print(f"{role}: {n} arms analyzed")
print("flow test passed")
