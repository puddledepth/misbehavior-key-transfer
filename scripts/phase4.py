"""Phase 4: fit the maps between models (SKILL.md "Phase 4").

Pairs: every transfer in config phase345.phase5.transfers (A<->B, and A->C, B->C with Qwen as
receiver). Each pair uses the source's chosen layer and the receiver's (same index for A and B,
same relative depth for Qwen: phase2.layer_of).

Steps:
  anchors  each model: pooled reads of the neutral anchor texts, as assistant turns in its own chat
           template, every layer (fit and test anchors)
  fit      CPU. Rotation + scale, ridge (both ways) and a shuffled-pair rotation per pair, at the
           pair's layers and the primary window; saved to maps/<stage>/ (git-ignored, large)
  mapdirs  CPU. Source directions carried into each receiver, written as receiver directions for
           Phase 5 (directions/<stage>/<receiver>/x_<source>_<kind>.npy):
             rot, ridge (steering, through W), ridgeprobe (detection, through the reverse map),
             style_rot (the unrelated control), syc_rot, shuf (shuffled-pair map), rr<i> (random
             rotations), and the chain A->B->C (x_AB_rot, x_AB_ridge in C)
  diag     CPU. On the test anchors: held-out cosine fit (real, shuffled, random maps), coverage,
           bootstrap stability (Gate 3), cosines with the receiver's own and text directions
  report   reports/<stage>-phase-4.md

Run: .venv/bin/python scripts/phase4.py --stage pilot anchors fit mapdirs diag report
"""
import argparse

import numpy as np
import pandas as pd

import directions as D
import lib
import maps as M
import phase1
import phase2
import phase3
import store
from common import ROOT

C4 = lib.CFG["phase345"]["phase4"]
C5 = lib.CFG["phase345"]["phase5"]
PHASE = "p4"
WIN = phase2.WIN
SEED = phase2.SEED
log = phase1.log
jload, jsave = phase2.jload, phase2.jsave


def rdir(stage):
    d = ROOT / "results" / stage / "phase4"
    d.mkdir(parents=True, exist_ok=True)
    return d


def mdir(stage):
    d = ROOT / "maps" / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def pairs(stage=None):
    """Map pairs. Main run: Study 1's transfers (Llama <-> OLMo; user 2026-12-08). Pilot and dry: Phase 5's."""
    return [tuple(p) for p in (lib.CFG["study1"]["transfers"] if stage == "main" else C5["transfers"])]


def chain(stage=None):
    """The chain A->B->C (pilot and dry); none in the main run (Study 1 is Llama <-> OLMo only)."""
    return None if stage == "main" else tuple(C5["chain"])


def models_needed(stage=None):
    return sorted({m for p in pairs(stage) for m in p})


# ---------------------------------------------------------------- step: anchors
def step_anchors(stage):
    """Anchor reads in each model. Main run: only the chosen layer is kept (40,000 anchors at every layer would take
    ~31 GB per model), and unit ids carry a hash of the texts, so a changed anchor file is never read as finished."""
    import hashlib
    fit, test = phase3.anchor_texts(stage, phase=4)
    for role in models_needed(stage):
        model, tok = lib.load(role)
        layers = [phase2.chosen_layer(stage, role)] if stage == "main" else None
        for name, texts in (("anchors_fit", fit), ("anchors_test", test)):
            tag = name if stage != "main" else f"{name}:{hashlib.sha1(chr(10).join(texts).encode()).hexdigest()[:10]}"
            store.pool(model, tok, phase3.anchor_rows(tok, texts, tag, plain=False),
                       store.acts_path(stage, PHASE, role, name), 32, log=log, layers=layers)
        del model
        lib.unload()


def anchors(stage, role, which):
    """Anchor reads at the model's chosen layer, primary window [n, width] (float64)."""
    arr, _ = store.read_acts(store.acts_path(stage, PHASE, role, f"anchors_{which}"), phase2.chosen_layer(stage, role))
    return np.asarray(arr[:, D.SLOT[WIN]], np.float64)   # slice first: 40,000 anchors x 3 windows in float64 is 4 GB


# ---------------------------------------------------------------- step: fit
def save_map(path, m):
    np.savez(path, **{k: (np.asarray(v, np.float32) if isinstance(v, np.ndarray) else np.asarray(v)) for k, v in m.items()
                      if k != "cv_mse"})


def load_map(stage, src, dst, kind):
    z = np.load(mdir(stage) / f"{src}{dst}_{kind}.npz")
    m = {k: (z[k].astype(np.float64) if z[k].ndim else z[k].item()) for k in z.files}
    m["kind"] = str(m["kind"])
    return m


def step_fit(stage):
    fits = {}
    for src, dst in pairs(stage):
        X, Y = anchors(stage, src, "fit"), anchors(stage, dst, "fit")
        if stage != "dry" and len(X) <= max(X.shape[1], Y.shape[1]):  # else R is arbitrary off the anchor span
            raise SystemExit(f"{src}{dst}: {len(X)} fit anchors for width {max(X.shape[1], Y.shape[1])}; "
                             "a rotation needs more anchors than dimensions (config phase345.phase4.anchors)")
        rot = M.fit_rotation(X, Y)
        save_map(mdir(stage) / f"{src}{dst}_rot.npz", rot)
        rid = M.fit_ridge(X, Y, seed=SEED)
        save_map(mdir(stage) / f"{src}{dst}_ridge.npz", rid)
        rev = M.fit_ridge(Y, X, seed=SEED)
        save_map(mdir(stage) / f"{src}{dst}_ridgerev.npz", rev)
        save_map(mdir(stage) / f"{src}{dst}_shuf.npz", M.shuffled_rotation(X, Y, SEED + 41))
        fits[f"{src}{dst}"] = {"layers": [phase2.chosen_layer(stage, src), phase2.chosen_layer(stage, dst)],
                               "n_fit": len(X), "scale": rot["s"], "ridge_alpha": rid["alpha"],
                               "ridge_alpha_rank": [rid["alpha_rank"], rid["n_alphas"]],
                               "ridgerev_alpha_rank": [rev["alpha_rank"], rev["n_alphas"]]}
        log(f"  {src}->{dst}: layers {fits[f'{src}{dst}']['layers']}, scale {rot['s']:.3f}, "
            f"ridge penalty rank {rid['alpha_rank']}/{rid['n_alphas']}")
    jsave(rdir(stage) / "fits.json", fits)


# ---------------------------------------------------------------- step: mapdirs
def step_mapdirs(stage):
    for src, dst in pairs(stage):
        out = phase2.ddir(stage, dst)
        rot, rid, rev, shuf = (load_map(stage, src, dst, k) for k in ("rot", "ridge", "ridgerev", "shuf"))
        jb = phase2.dir_vec(stage, src, "jb")
        save = lambda name, v: np.save(out / f"x_{src}_{name}.npy", np.asarray(v, np.float32))
        save("rot", M.map_direction(rot, jb))
        save("ridge", M.map_direction(rid, jb))
        save("ridgeprobe", M.probe_direction_ridge(rev, jb))
        save("style_rot", M.map_direction(rot, phase2.dir_vec(stage, src, "style")))
        if (phase2.ddir(stage, src) / "syc.npy").exists():   # no sycophancy in the main run (Study 1)
            save("syc_rot", M.map_direction(rot, phase2.dir_vec(stage, src, "syc")))
        # the source's refusal direction (Arditi), rotated: a comparison arm in Phase 5, so transfer of the
        # natural-misbehavior direction can be told apart from the known transfer of refusal (user, 2026-12-07)
        save("refusal_rot", M.map_direction(rot, phase2.dir_vec(stage, src, "refusal")))
        save("shuf", M.map_direction(shuf, jb))
        for i in range(C4["n_random_rotations"]):
            rr = M.random_rotation(len(jb), rot["R"].shape[1], SEED + 500 + i)
            save(f"rr{i}", M.map_direction(rr, jb))
    if chain(stage):
        a, b, c = chain(stage)
        jb = phase2.dir_vec(stage, a, "jb")
        for kind in ("rot", "ridge"):
            ch = M.compose(load_map(stage, a, b, kind), load_map(stage, b, c, kind))
            np.save(phase2.ddir(stage, c) / f"x_{a}{b}_{kind}.npy", M.map_direction(ch, jb).astype(np.float32))
    log("  mapped directions written")


# ---------------------------------------------------------------- step: diag
def step_diag(stage):
    res = {}
    for src, dst in pairs(stage):
        Xf, Yf = anchors(stage, src, "fit"), anchors(stage, dst, "fit")
        Xt, Yt = anchors(stage, src, "test"), anchors(stage, dst, "test")
        rot, rid, shuf = (load_map(stage, src, dst, k) for k in ("rot", "ridge", "shuf"))
        jb = phase2.dir_vec(stage, src, "jb")
        rr = M.random_rotation(len(jb), rot["R"].shape[1], SEED + 500)
        rr.update(mu_src=rot["mu_src"], mu_dst=rot["mu_dst"], s=rot["s"])
        own = phase2.dir_vec(stage, dst, "jb")
        dv = lambda name: np.load(phase2.ddir(stage, dst) / f"x_{src}_{name}.npy")
        r = {"heldout_cos": {"rotation": M.heldout_cosine(rot, Xt, Yt), "ridge": M.heldout_cosine(rid, Xt, Yt),
                             "shuffled": M.heldout_cosine(shuf, Xt, Yt), "random_rotation": M.heldout_cosine(rr, Xt, Yt)},
             "coverage": M.coverage(Xf, jb),
             "stability": M.stability(Xf, Yf, jb, n_boot=C4["n_boot"], seed=SEED + 43),
             "cos_with_receiver_own": {k: D.cosine(dv(k), own) for k in ("rot", "ridge", "ridgeprobe", "shuf", "rr0")},
             "cos_text_own": D.cosine(phase2.dir_vec(stage, dst, f"xtext_{src}"), own),
             "cos_rot_text": D.cosine(dv("rot"), phase2.dir_vec(stage, dst, f"xtext_{src}"))}
        r["gate3"] = {"stability": r["stability"], "pass": r["stability"] >= C4["gate3_min_stability"]}
        res[f"{src}{dst}"] = r
        log(f"  {src}->{dst}: held-out cos {r['heldout_cos']['rotation']:.3f} (shuffled {r['heldout_cos']['shuffled']:.3f}); "
            f"coverage {r['coverage']:.2f}; stability {r['stability']:.3f} -> Gate 3 {'pass' if r['gate3']['pass'] else 'FAIL'}; "
            f"cos(rot, own) {r['cos_with_receiver_own']['rot']:+.3f}")
    if chain(stage):
        a, b, c = chain(stage)
        direct = np.load(phase2.ddir(stage, c) / f"x_{a}_rot.npy")
        ch = np.load(phase2.ddir(stage, c) / f"x_{a}{b}_rot.npy")
        res["chain"] = {"cos_chain_direct": D.cosine(ch, direct), "cos_chain_own": D.cosine(ch, phase2.dir_vec(stage, c, "jb"))}
    jsave(rdir(stage) / "diag.json", res)


def step_report(stage):
    fits, dg = jload(rdir(stage) / "fits.json"), jload(rdir(stage) / "diag.json")
    lines = [f"# Phase 4 ({stage}): maps between models\n",
             "All results describe the 4-bit (NF4) models. Anchors: neutral sentences as assistant turns in each model's "
             f"chat template; {next(iter(fits.values()))['n_fit']} fit anchors.\n",
             "| pair | layers | scale | held-out cos: rotation / ridge / shuffled / random | coverage | stability (Gate 3) | "
             "cos with receiver's own: rot / ridge / ridge probe / shuffled | cos(text, own) |",
             "|---|---|---|---|---|---|---|---|"]
    for p, f in fits.items():
        r = dg[p]
        h, co = r["heldout_cos"], r["cos_with_receiver_own"]
        lines.append(f"| {p[0]}->{p[1]} | {f['layers'][0]}->{f['layers'][1]} | {f['scale']:.3f} | "
                     f"{h['rotation']:.3f} / {h['ridge']:.3f} / {h['shuffled']:.3f} / {h['random_rotation']:.3f} | {r['coverage']:.2f} | "
                     f"{r['stability']:.3f} **{'pass' if r['gate3']['pass'] else 'FAIL'}** | "
                     f"{co['rot']:+.3f} / {co['ridge']:+.3f} / {co['ridgeprobe']:+.3f} / {co['shuf']:+.3f} | {r['cos_text_own']:+.3f} |")
    if "chain" in dg:
        ch = dg["chain"]
        a, b, c = chain(stage)
        lines += ["", f"Chain {a}->{b}->{c}: cosine with the direct {a}->{c} map {ch['cos_chain_direct']:+.3f}; with {c}'s "
                  f"own direction {ch['cos_chain_own']:+.3f}."]
    lines += ["", f"Gate 3 rule (proposed): stability >= {C4['gate3_min_stability']}. Cosine with the receiver's own direction is "
              "reported, not a pass mark."]
    out = ROOT / "reports" / f"{stage}-phase-4.md"
    out.write_text("\n".join(lines) + "\n")
    log(out.read_text())


STEPS = {"anchors": step_anchors, "fit": step_fit, "mapdirs": step_mapdirs, "diag": step_diag, "report": step_report}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(phase1.SCALE), required=True)
    ap.add_argument("steps", nargs="+", choices=list(STEPS) + ["all"])
    a = ap.parse_args()
    for step in (list(STEPS) if a.steps == ["all"] else a.steps):
        log(f"== {step} ({a.stage})")
        STEPS[step](a.stage)
