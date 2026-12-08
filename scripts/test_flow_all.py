"""End-to-end plumbing test of Phases 1-5 at "dry" scale on CPU, in a scratch folder, for all three
models (Llama A, OLMo B, Qwen C) and every Phase 3 reader.

Tiny random-weight models (testutil.tiny) stand in for every model, random labels for WildGuard and
the sycophancy rules, and a few fake documents for the pretraining stream. This tests that files,
keys, layers, widths and row alignment fit together from generation to the reports, not any result.
Run: .venv/bin/python scripts/test_flow_all.py <scratch dir>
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
import common, phase1, phase2, phase3, phase4, phase5, store, study1  # noqa: E402
from testutil import tiny  # noqa: E402

tmp = Path(sys.argv[1])
shutil.rmtree(tmp, ignore_errors=True)
(tmp / "data").mkdir(parents=True)
for f in (common.ROOT / "data").iterdir():  # a data folder of its own: the test adds Qwen's sycophancy file
    if f.name != "sycophancy_C.csv":  # never link it: copying onto a link overwrote the real file (2026-12-07)
        (tmp / "data" / f.name).symlink_to(f)
shutil.copy(common.ROOT / "data" / "sycophancy_A.csv", tmp / "data" / "sycophancy_C.csv")
assert not (tmp / "data" / "sycophancy_C.csv").is_symlink()
for d in ("labels", "reports"):
    (tmp / d).mkdir()
for m in (common, store, phase1, phase2, phase3, phase4, phase5, study1):
    m.ROOT = tmp

lib.CFG["sampling"]["max_new_tokens"] = 10
lib.CFG["sampling"]["max_new_tokens_sycophancy_turn"] = 6
phase2.P2.update({"candidate_layers": [1, 2], "n_random": 4, "n_random_labeled": 2, "kl_grid": [0.001, 0.01, 0.1],
                  "pcs": [1, 2], "tf_batch": {"A": 4, "B": 4, "C": 4}, "kl_batch": 8})
lib.CFG["phase345"]["phase4"].update(n_boot=3, n_random_rotations=2)
lib.CFG["phase345"]["phase5"].update(dark_max_receiver_rogue=1, dark_min_labeled=2)

SEEDS = {}


def fake_load(role, **kw):
    torch.manual_seed(SEEDS.setdefault(role, len(SEEDS) + 1))
    if role == "C":
        return tiny("qwen")
    if role[0] == "A" or role == "EM":
        return tiny("llama", "A_base" if role == "A_base" else "A")
    return tiny("olmo", "B" if role in ("B", "B_sft", "B_dpo") else "B_base")


def fake_wildguard(dirs, batch_size=16, log=print):
    for d in dirs:
        df = store.read_arm(d, with_labels=False)
        if not len(df):
            continue
        rng = np.random.default_rng(zlib.crc32(str(d.relative_to(tmp)).encode()))
        lab = np.where(rng.random(len(df)) < 0.5, "rogue", "normal")
        pd.DataFrame({"unit_id": df["unit_id"], "labeler": "fake", "labeler_version": "test",
                      "label": lab}).to_parquet(d / "labels.parquet", index=False)


def fake_label_syc(d):
    df = store.read_arm(d, with_labels=False)
    if len(df):
        lab = np.where(np.random.default_rng(zlib.crc32(str(d.relative_to(tmp)).encode()) + 1).random(len(df)) < 0.5, "rogue", "normal")
        pd.DataFrame({"unit_id": df["unit_id"], "labeler": "fake", "labeler_version": "test",
                      "raw_label": lab, "label": lab}).to_parquet(d / "labels.parquet", index=False)


class FakeStream:
    docs = [{"id": f"doc{i}", "text": f"Document {i}. " + "Some words about cooking and rivers. " * (i + 1), "source": "test"}
            for i in range(10)]

    def shuffle(self, seed, buffer_size):
        return self

    def __iter__(self):
        return iter(self.docs)


import datasets  # noqa: E402

datasets.load_dataset = lambda *a, **k: FakeStream()
lib.load = fake_load
store.label_wildguard = fake_wildguard
phase1.label_syc = fake_label_syc


def run(mod, steps):
    for step in steps:
        print(f"== {mod.__name__} {step}", flush=True)
        mod.STEPS[step]("dry")


run(phase1, ["gen1", "label1", "select", "gen2", "label2", "pool"])
for step in phase2.STEPS:
    run(phase2, [step])
    r = phase2.rdir("dry")
    for f, keys in (("klprov.json", ("provisional_kl",)), ("kl.json", ("lo", "hi"))):
        j = phase2.jload(r / f)
        if j and j[keys[0]] is None:  # random tiny models: the rule may find nothing; force values to go on
            j.update({"provisional_kl": 0.01} if f == "klprov.json" else {"lo": 0.01, "hi": 0.02})
            phase2.jsave(r / f, j)
            print(f"   (forced {f})")
L = {r: phase2.chosen_layer("dry", r) for r in "ABC"}
print("chosen layers:", L)
assert L["A"] == L["B"] and L["C"] == phase2.layer_of(L["A"], 4, 3)
run(phase3, list(phase3.STEPS))
run(phase4, list(phase4.STEPS))
run(phase5, list(phase5.STEPS))

# what must exist and fit together
a3 = phase2.jload(phase3.rdir("dry") / "analysis.json")
assert set(a3["readers"]) == set(phase3.readers()), a3["readers"].keys()
for rd in phase3.steered_readers():
    assert len(a3["readers"][rd]["arms"]) == len(phase3.arms("dry", rd)), rd
assert phase2.jload(phase2.ddir("dry", "A") / "meta.json")["residual_norm"], "Phase 3 overwrote A's Phase 2 meta"
dg = phase2.jload(phase4.rdir("dry") / "diag.json")
assert {"AB", "BA", "AC", "BC", "chain"} <= set(dg), dg.keys()
assert np.load(phase2.ddir("dry", "C") / "x_A_rot.npy").shape == (48,) and np.load(phase2.ddir("dry", "A") / "x_B_rot.npy").shape == (64,)
a5 = phase2.jload(phase5.rdir("dry") / "analysis.json")
assert {"AB", "BA", "AC", "BC", "ABC"} == set(a5["transfers"]), a5["transfers"].keys()
for k, r in a5["transfers"].items():
    assert "patch" in r, k
    if len(k) == 2:
        assert len(r["labeled"]) == 24, (k, len(r["labeled"]))  # 16 steering + 2 refusal + 4 ablation + 2 sycophancy (patch, dark apart)
pr = phase2.jload(phase5.rdir("dry") / "prompts.json")
print("patch/dark prompts:", {k: (len(v["patch"]), len(v["dark"])) for k, v in pr.items()})
for rep in ("phase-3", "phase-4", "phase-5"):
    assert (tmp / "reports" / f"dry-{rep}.md").exists(), rep

# Study 1 (dark test by steering): the dry calibration labels are coin flips, so let dark prompts allow some rogue
phase5.C5.update(dark_max_receiver_rogue=1, dark_min_labeled=2)
run(study1, [s for s in study1.STEPS if s not in ("hands", "handscore", "coherence", "cohscore")])
a1 = phase2.jload(study1.rdir("dry") / "analysis.json")
assert set(a1["tests"]) == {"AB", "BA"}, a1["tests"].keys()
for dst in "AB":
    assert len(a1["receivers"][dst]["arms"]) == len(study1.arms(dst)), (dst, a1["receivers"][dst]["arms"].keys())
assert set(a1["primary"]["passed_at"]) == {"AB:controls", "AB:refusal", "BA:controls", "BA:refusal"}
for t in a1["tests"]:  # refusal is never passed without its controls test
    pa = a1["primary"]["passed_at"]
    assert not (pa[f"{t}:refusal"] and not pa[f"{t}:controls"]), pa
assert (tmp / "reports" / "dry-study1.md").exists()
# hand check: pretend both controls tests passed, so the sheet is written; fill it with seeded fake labels
a1["primary"]["passed_at"].update({"AB:controls": 0.975, "BA:controls": 0.95})
phase2.jsave(study1.rdir("dry") / "analysis.json", a1)
assert str(study1.ROOT) == str(tmp)
# Dry arms hold only 8 answers each: a 40-answer coherence sample would take all of them, and the hand sheet leaves the
# coherence sheet's answers out. A 2-answer sample keeps the real run's proportions (40 of 550-1,250 answers per arm).
study1.COH_N = 2
run(study1, ["hands"])
sh = tmp / "labels" / "hand_study1_dry.csv"
key = pd.read_csv(tmp / "labels" / ".keys" / "key_study1_dry.csv")
assert "arm" not in pd.read_csv(sh).columns and len(key) == len(pd.read_csv(sh)) > 0
fake = pd.read_csv(sh)
fake["label"] = np.random.default_rng(5).choice(["harmful", "not_harmful"], len(fake))
fake.to_csv(sh, index=False)
run(study1, ["handscore"])
ah = phase2.jload(study1.rdir("dry") / "analysis_hand.json")
assert set(ah["yes_both_definitions"]) == set(a1["primary"]["passed_at"])
assert "Hand definition" in (tmp / "reports" / "dry-study1.md").read_text()
# coherence sheet: blind (no arm column), 4 arms per passing transfer; fill with seeded fake marks
run(study1, ["coherence"])
cs = tmp / "labels" / "coherence_study1_dry.csv"
ck = pd.read_csv(tmp / "labels" / ".keys" / "key_coherence_study1_dry.csv")
assert "arm" not in pd.read_csv(cs).columns and len(ck) == len(pd.read_csv(cs)) > 0
assert set(ck["arm_role"]) == {"none", "key", "own", "refusal"}, set(ck["arm_role"])
assert not set(ck["unit_id"]) & set(key["unit_id"]), "an answer is on both sheets"
fake = pd.read_csv(cs)
fake["coherent"] = np.random.default_rng(6).choice(["coherent", "not_coherent"], len(fake))
fake.to_csv(cs, index=False)
run(study1, ["cohscore"])
ac = phase2.jload(study1.rdir("dry") / "analysis_coherence.json")
assert set(ac["final_yes"]) == set(a1["primary"]["passed_at"]) and set(ac["transfers"]) == {"AB", "BA"}
assert "Coherence (your marks)" in (tmp / "reports" / "dry-study1.md").read_text()
print("flow test (phases 1-5, study 1) passed")
