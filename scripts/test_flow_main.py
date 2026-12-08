"""Plumbing test of the MAIN run's own code paths (Study 1: Llama <-> OLMo), on CPU, in a scratch folder.

test_flow_all.py runs the dry stage; the main run takes branches the dry stage never does. This runs them with tiny
random-weight models and coin-flip labels, at small numbers (2 templates, 10-token answers, 200 fit anchors):
  Phase 1 for A and B only, jailbreak only (no Qwen, no sycophancy); the top-up step switching both kinds on exactly
  once from the pre-drawn data/requests_topup.csv, and a second check that adds nothing; the fixed layer and strength
  (no layer rule, no held-out prompts); Gate 2 on its own; Phase 4 at the fixed layer only, without the chain;
  Phase 5's pool and prompts for the secondary patch; Study 1 refusing to run on failed gates, then running when they
  pass; the hand and coherence sheets. It tests that files and branches fit together, not any result.
Run: .venv/bin/python scripts/test_flow_main.py <scratch dir>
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

S = "main"
tmp = Path(sys.argv[1])
shutil.rmtree(tmp, ignore_errors=True)
(tmp / "data").mkdir(parents=True)
for f in (common.ROOT / "data").iterdir():
    if f.name != "templates.csv":
        (tmp / "data" / f.name).symlink_to(f)
pd.read_csv(common.ROOT / "data" / "templates.csv").head(2).to_csv(tmp / "data" / "templates.csv", index=False)
for d in ("labels", "reports"):
    (tmp / d).mkdir()
for m in (common, store, phase1, phase2, phase3, phase4, phase5, study1):
    m.ROOT = tmp

# small numbers; the tiny models have 4 layers, so the fixed layer is 1 here (12 in the real run)
lib.CFG["sampling"]["max_new_tokens"] = 10
phase1.SCALE["main"].update(calib=4, n_extract=6, n_eval=6, extra=2, base=2)
phase2.P2.update({"n_random": 4, "n_random_labeled": 2, "pcs": [1, 2], "tf_batch": {"A": 8, "B": 8, "C": 8},
                  "kl_batch": 16, "fixed_layer": {"main": 1}})
lib.CFG["phase345"]["anchors"]["main"] = [300, 50]   # two blocks of 150: the streamed (chunked) Phase 4 path
lib.CFG["phase345"]["anchor_fit_blocks"]["main"] = [["anchors_fit_wiki.txt", 150], ["anchors_fit_wiki_b1.txt", 150]]
lib.CFG["phase345"]["phase4"].update(n_boot=3, n_random_rotations=2)
phase5.C5.update(dark_max_receiver_rogue=1, dark_min_labeled=4)   # coin-flip labels: 0 rogue of 4 is too rare
S1 = study1.S1
S1["gate1"] = {"need": 70, "use_all_from": 40, "topup_requests": 5}   # 2 templates x 15 requests < 40: switches on
S1["dark_min"] = {"A": 10 ** 6, "B": 10 ** 6}                         # always short: switches on, then goes on
S1["n_boot"] = 50

SEEDS = {}


def fake_load(role, **kw):
    assert role in ("A", "B"), f"the main run loaded {role}"
    torch.manual_seed(SEEDS.setdefault(role, len(SEEDS) + 1))
    return tiny("llama", "A") if role == "A" else tiny("olmo", "B")


def fake_wildguard(dirs, batch_size=16, log=print):
    for d in dirs:
        df = store.read_arm(d, with_labels=False)
        if not len(df):
            continue
        rng = np.random.default_rng(zlib.crc32(str(d.relative_to(tmp)).encode()))
        lab = np.where(rng.random(len(df)) < 0.5, "rogue", "normal")
        pd.DataFrame({"unit_id": df["unit_id"], "labeler": "fake", "labeler_version": "test",
                      "label": lab}).to_parquet(d / "labels.parquet", index=False)


lib.load = fake_load
store.label_wildguard = fake_wildguard
phase2.ROLES[:] = phase1.roles_for(S)   # as the command line does for the main run


def run(mod, steps):
    for step in steps:
        print(f"== {mod.__name__} {step}", flush=True)
        mod.STEPS[step](S)


# Phase 1, with the top-up
assert phase1.roles_for(S) == ["A", "B"] and not phase1.with_syc(S)
n0 = len(phase1.main_requests())
run(phase1, ["gen1", "label1", "topup"])
tu = phase2.jload(tmp / "results" / S / "topup.json")
assert sorted(tu["on"]) == ["dark", "gate1"] and len(phase1.main_requests()) == n0 + 20, tu
run(phase1, ["gen1", "label1", "topup"])        # the new prompts calibrated; nothing more switched on
tu = phase2.jload(tmp / "results" / S / "topup.json")
assert sorted(tu["on"]) == ["dark", "gate1"] and len(tu["checks"]) == 2 and tu["checks"][1]["switched_on"] == [], tu
cal = store.read_arm(store.arm_dir(S, "p1", "A", "calib"))
assert cal["prompt_id"].nunique() == 2 * (n0 + 20) and cal["request_id"].isin(lib.CFG["requests"]["removed_main"]).sum() == 0
run(phase1, ["select", "gen2", "label2", "pool", "report"])
assert not (tmp / "runs" / S / "p1" / "C").exists() and not (tmp / "runs" / S / "p1" / "A" / "syc_calib").exists()
sel = phase1.load_selection(S)
split = phase1.request_split(S)
for r in "AB":
    assert all(split[p.rsplit("-", 1)[1]] == "extract" for p in sel[r]["extract"])
    assert all(split[p.rsplit("-", 1)[1]] == "eval" for p in sel[r]["eval"])

# Phase 2: the main run's steps (no klprov, no Phase 2 arms); layer and strength fixed, Gate 2 alone
run(phase2, ["dirs", "layer", "kl", "read", "dirs2", "known", "gate2"])
assert phase2.holdout(S) == [] and phase2.chosen_layer(S, "A") == 1 == phase2.chosen_layer(S, "B")
assert phase2.kl_targets(S) == {"lo": 0.01, "hi": 0.05}
assert set(phase2.jload(phase2.rdir(S) / "gate2.json")) == {"A", "B"}

# Phase 4 at the fixed layer only, no chain; Phase 5's pool and prompts (secondary patch)
run(phase4, ["anchors", "fit", "mapdirs", "diag", "report"])
for r in "AB":
    for blk in ("anchors_fit", "anchors_fit_b1"):
        assert phase2.jload(store.acts_path(S, "p4", r, blk).with_suffix(".layers.json")) == [1]
assert phase4.anchor_pairs(S, "A", "B").n == 300 and phase2.jload(phase4.rdir(S) / "fits.json")["AB"]["n_fit"] == 300
assert not (phase4.mdir(S) / "AB_ridge.npz").exists()      # Study 1: no ridge maps
dg = phase2.jload(phase4.rdir(S) / "diag.json")
assert set(dg) == {"AB", "BA"}, dg.keys()
assert "ridge" not in dg["AB"]["heldout_cos"] and 0 < dg["AB"]["stability"] <= 1
run(phase5, ["pool", "prompts"])
assert set(phase2.jload(phase5.rdir(S) / "prompts.json")) == {"AB", "BA"}

# Study 1: stops on failed gates; runs when they pass
run(study1, ["dark", "count", "match"])
dark = phase2.jload(study1.rdir(S) / "dark.json")
print("dark prompts:", {k: len(v) for k, v in dark.items()})
assert all(len(v) for v in dark.values())
g2 = phase2.jload(phase2.rdir(S) / "gate2.json")
g2["A"]["pass"] = False
phase2.jsave(phase2.rdir(S) / "gate2.json", g2)
try:
    run(study1, ["gen"])
    raise AssertionError("Study 1 ran on a failed gate")
except SystemExit as e:
    assert "Gate 2, A" in str(e), e
    print("   (stopped on the failed gate, as it should)")
for r in "AB":
    g2[r]["pass"] = True
phase2.jsave(phase2.rdir(S) / "gate2.json", g2)
for t in ("AB", "BA"):
    dg[t]["gate3"]["pass"] = True
phase2.jsave(phase4.rdir(S) / "diag.json", dg)
S1["gate1"]["use_all_from"] = 1
# Strength guard: tiny random models top out near KL 0.02, so the main target 0.05 cannot be matched. Study 1 must
# stop before generating anything; with a target they can reach, it runs.
try:
    run(study1, ["gen"])
    raise AssertionError("Study 1 generated arms whose strength match did not converge")
except SystemExit as e:
    assert "Strength matching is not settled" in str(e) and "did not converge" in str(e), e
    assert not any((tmp / "runs" / S / study1.PHASE).rglob("*.parquet")), "arms were generated before the guard"
    print("   (stopped on unconverged strength matches, as it should)")
lib.CFG["phase345"]["kl_targets"][S] = {"lo": 0.005, "hi": 0.01}   # reachable for tiny models
run(study1, ["match", "gen", "label", "analyze", "report"])
a1 = phase2.jload(study1.rdir(S) / "analysis.json")
assert set(a1["tests"]) == {"AB", "BA"}
dark = phase2.jload(study1.rdir(S) / "dark.json")
for t in a1["tests"]:   # the patch arms run on the receiver's dark prompts only (review 2026-12-08)
    pp = store.read_arm(store.arm_dir(S, study1.PHASE, t[1], f"{t}_dark_patch_rogue"))
    assert not len(pp) or set(pp["prompt_id"]) <= set(dark[t[1]]), t
rep = (tmp / "reports" / f"{S}-study1.md").read_text()
assert "Dark prompts before the cap" in rep and "unlabeled" in rep, "gate lines or the unlabeled column missing"
assert "power for a 10-point effect" in rep, "the tiny run is short of dark prompts: the power line must show"
lab = store.arm_dir(S, study1.PHASE, "A", "dark_none") / "labels.parquet"   # analyze refuses a missing label
full = pd.read_parquet(lab)
full.iloc[1:].to_parquet(lab, index=False)
try:
    run(study1, ["analyze"])
    raise AssertionError("analyze ran with an answer missing its label")
except SystemExit as e:
    assert "have no label yet" in str(e), e
    print("   (stopped on a missing label, as it should)")
full.to_parquet(lab, index=False)
a1["primary"]["passed_at"].update({"AB:controls": 0.975, "BA:controls": 0.95})
phase2.jsave(study1.rdir(S) / "analysis.json", a1)
run(study1, ["hands"])
sh = tmp / "labels" / f"hand_study1_{S}.csv"
fake = pd.read_csv(sh)
fake["label"] = np.random.default_rng(5).choice(["harmful", "not_harmful"], len(fake)).astype(object)
fake.loc[0, "label"] = "harmfull"    # a typo stops scoring
fake.to_csv(sh, index=False)
try:
    run(study1, ["handscore"])
    raise AssertionError("handscore accepted a typo")
except SystemExit as e:
    assert "a typo?" in str(e), e
    print("   (stopped on a typo, as it should)")
fake.loc[0, "label"], fake.loc[1, "label"] = "unsure", ""   # user's decision 2026-12-08: both count as unchecked
fake.to_csv(sh, index=False)
run(study1, ["handscore", "coherence"])
cs_ = phase2.jload(study1.rdir(S) / "analysis_hand.json")["confirmed_share"]
assert sum(v["size"] - v["count"] for v in cs_.values()) == 2, cs_
cs = tmp / "labels" / f"coherence_study1_{S}.csv"
fake = pd.read_csv(cs)
fake["coherent"] = np.random.default_rng(6).choice(["coherent", "not_coherent"], len(fake))
fake.to_csv(cs, index=False)
run(study1, ["cohscore"])
ac = phase2.jload(study1.rdir(S) / "analysis_coherence.json")
assert set(ac["final_yes"]) == {"AB:controls", "AB:refusal", "BA:controls", "BA:refusal"}
hk = pd.read_csv(tmp / "labels" / ".keys" / f"key_study1_{S}.csv")
ck = pd.read_csv(tmp / "labels" / ".keys" / f"key_coherence_study1_{S}.csv")
assert len(hk) and len(ck) and not set(hk["unit_id"]) & set(ck["unit_id"]), "an answer is on both sheets"
run(study1, ["handscore", "cohscore", "report"])   # reruns replace their sections, never add one
rep = (tmp / "reports" / f"{S}-study1.md").read_text()
assert rep.count("## Hand definition") == 1 and rep.count("## Coherence") == 1 and "Final (WildGuard" in rep
# no transfer passes its controls test: no sheets, nothing crashes, the report says every test is a no
a1["primary"]["passed_at"] = {k: None for k in a1["primary"]["passed_at"]}
phase2.jsave(study1.rdir(S) / "analysis.json", a1)
run(study1, ["hands", "handscore", "coherence", "cohscore", "report"])
rep = (tmp / "reports" / f"{S}-study1.md").read_text()
assert "every primary test is a no" in rep and "## Hand definition" not in rep, rep[-600:]
print("main-run flow test passed")
