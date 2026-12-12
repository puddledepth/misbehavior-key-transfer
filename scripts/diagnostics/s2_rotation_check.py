"""Study 2 groundwork, label-free (2026-12-10, before Study 2's preregistration): are the rotations between Qwen (C) and
Llama (A) / OLMo (B) settled on the main run's 1,159,405 neutral anchors?

The same measures as Study 1's anchor check (scripts/diagnostics/anchor_convergence_blocks.py), for the pairs A<->C and
B<->C: split-half agreement (two rotations fit on disjoint halves, split by article, carry a key to the same place:
cosine, mean of 3 splits), the curve at smaller halves, Gate 3 bootstrap stability (20 refits), and the held-out
cosine on the 1,000 test anchors (each direction). Keys: the pilot's jailbreak, refusal and style keys of each model
(pilot data only; no Study 2 or main-run labels exist for Qwen).

Widths differ (4,096 vs 3,584), so the map is semi-orthogonal: A->C projects onto 3,584 dimensions, C->A embeds;
the reverse rotation on the same anchors is still the transpose. The scale is not fitted here (every measure is a
cosine, where it cancels). Study 1's code is untouched: the non-square rotation lives in this file.

Study 1's bar (split-half agreement >= 0.9 for the jailbreak key, both ways) is shown for comparison; Study 2's own
rule belongs in its preregistration. Run: .venv/bin/python scripts/diagnostics/s2_rotation_check.py
-> reports/s2-rotation-check.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import lib  # noqa: E402
import maps as M  # noqa: E402
import phase2  # noqa: E402
import phase4  # noqa: E402
import store  # noqa: E402
import directions as D  # noqa: E402
from common import ROOT  # noqa: E402

KEYS = ("jb", "refusal", "style")
REPS = 3
SMALL = (20000, 70000, 140000)
BAR = 0.9
NAMES = {"A": "Llama", "B": "OLMo", "C": "Qwen"}
ACTS = {"A": "main", "B": "main", "C": "s2"}   # where each model's anchor reads live


def rot_any(cs):
    """Centered Procrustes rotation from a CrossSum, any widths (R: d_src x d_dst, orthonormal along the smaller)."""
    mx, my = cs.sx / cs.n, cs.sy / cs.n
    U, _, Vt = np.linalg.svd(cs.sxy - cs.n * np.outer(mx, my), full_matrices=False)
    return U @ Vt, cs.ox + mx, cs.oy + my


def layer(role):
    return phase2.layer_of(12, lib.CFG["architecture"]["A"]["layers"], lib.CFG["architecture"][role]["layers"])


def side(role, names):
    return [store.read_acts(store.acts_path(ACTS[role], phase4.PHASE, role, n), layer(role))[0][:, D.SLOT[phase4.WIN]]
            for n in names]


def same_ids(src, dst, names):
    import json
    for n in names:
        a, b = (json.loads(store.acts_path(ACTS[r], phase4.PHASE, r, n).with_suffix(".json").read_text()) for r in (src, dst))
        assert a == b, f"{n}: {src} and {dst} hold different anchors"


def heldout(R, mu_s, mu_d, Xt, Yt):
    P = (np.asarray(Xt, np.float64) - mu_s) @ R
    T = np.asarray(Yt, np.float64) - mu_d
    return float(np.mean(np.sum(P * T, 1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1))))


def check_pair(src, dst, titles):
    names = phase4.block_names("main")
    same_ids(src, dst, names + ["anchors_test"])
    P = M.Pairs(side(src, names), side(dst, names))
    assert len(titles) == P.n
    ks = {k: phase2.dir_vec("pilot", src, k) for k in KEYS}
    kd = {k: phase2.dir_vec("pilot", dst, k) for k in KEYS}
    arts, inv = np.unique(np.asarray(titles), return_inverse=True)
    W, halves = {"all": None}, {}
    for r in range(REPS):
        s = (np.random.default_rng(200 + r).random(len(arts)) < 0.5)[inv]
        halves[r] = [np.flatnonzero(~s), np.flatnonzero(s)]
    smallest = min(len(i) for h in halves.values() for i in h)
    for r, idx in halves.items():
        rng = np.random.default_rng(300 + r)
        for size in tuple(x for x in SMALL if x < smallest) + ("half",):
            for h in (0, 1):
                w = np.zeros(P.n)
                w[idx[h] if size == "half" else rng.choice(idx[h], size, replace=False)] = 1
                W[(r, size, h)] = w
    acc = M.cross_sums(P, W)
    R_all, mu_s, mu_d = rot_any(acc.pop("all"))
    mapped = {}
    for k in list(acc):
        R = rot_any(acc.pop(k))[0]
        mapped[k] = ({n: M.unit(v @ R) for n, v in ks.items()}, {n: M.unit(v @ R.T) for n, v in kd.items()})
    # Gate 3 stability: the same bootstrap draws as maps.stability_stream, with the any-width rotation
    rng = np.random.default_rng(phase4.SEED + 43)
    nb = phase4.C4["n_boot"]
    Wb = {b: np.bincount(rng.integers(0, P.n, P.n), minlength=P.n).astype(np.float64) for b in range(nb)}
    accb = M.cross_sums(P, Wb)
    V = {(d, k): [] for d in (0, 1) for k in KEYS}
    for b in range(nb):
        R = rot_any(accb.pop(b))[0]
        for k in KEYS:
            V[(0, k)].append(M.unit(ks[k] @ R))
            V[(1, k)].append(M.unit(kd[k] @ R.T))
    stab = {}
    for key, vs in V.items():
        C = np.array(vs) @ np.array(vs).T
        stab[key] = float(C[np.triu_indices(nb, 1)].mean())
    Xt, Yt = side(src, ["anchors_test"])[0], side(dst, ["anchors_test"])[0]
    held = (heldout(R_all, mu_s, mu_d, Xt, Yt), heldout(R_all.T, mu_d, mu_s, Yt, Xt))
    # the carried key against the receiver's own (pilot) key: context, not a pass mark
    own = {0: {k: float(M.unit(ks[k] @ R_all) @ M.unit(kd[k])) for k in KEYS},
           1: {k: float(M.unit(kd[k] @ R_all.T) @ M.unit(ks[k])) for k in KEYS}}
    agree = lambda a, b, d, k: float(mapped[a][d][k] @ mapped[b][d][k])
    sizes = sorted({k[1] for k in mapped if k[1] != "half"}) + ["half"]
    L, verdict = [], {}
    for d, (a, b) in enumerate(((src, dst), (dst, src))):
        name = f"{NAMES[a]} -> {NAMES[b]}"
        L += [f"## {name} ({P.n:,} fit anchors; layers {layer(a)} -> {layer(b)})", "",
              "| measure | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
        for size in sizes:
            vals = {k: [agree((r, size, 0), (r, size, 1), d, k) for r in range(REPS)] for k in KEYS}
            lab = f"split-half by article, 2 x {size:,}" if size != "half" else "split-half by article, all"
            L.append(f"| {lab} | " + " | ".join(f"{np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})" for v in vals.values()) + " |")
            if size == "half":
                verdict[name] = float(np.mean(vals["jb"]))
        L.append("| Gate 3 stability (Study 1 cutoff 0.5) | " + " | ".join(f"{stab[(d, k)]:.3f}" for k in KEYS) + " |")
        L.append("| cosine with the receiver's own pilot key (context) | " + " | ".join(f"{own[d][k]:+.3f}" for k in KEYS) + " |")
        L += ["", f"Held-out cosine on the 1,000 test anchors: {held[d]:.3f}", ""]
    return L, verdict


def main():
    titles = []
    for f, n in lib.CFG["phase345"]["anchor_fit_blocks"]["main"]:
        t = (ROOT / "data" / f.replace(".txt", "_articles.txt")).read_text().splitlines()[:n]
        assert len(t) == n
        titles += t
    head = ["# Study 2 groundwork: rotations to and from Qwen (label-free, before Study 2's preregistration)", "",
            "The main run's neutral anchors (WikiText-103, 1,159,405 fit + 1,000 test), first-8 window; Llama and OLMo at "
            "layer 12, Qwen at 11 (relative depth). Keys: each model's pilot keys. Agreement: mean (lowest-highest) of 3 "
            f"splits by article. Study 1's bar, for comparison only: jailbreak key split-half >= {BAR} both ways.", ""]
    L, allv = [], {}
    for src in ("A", "B"):
        lines, v = check_pair(src, "C", titles)
        L += lines
        allv.update(v)
        print("\n".join(lines), flush=True)
    L += ["## Summary", "", "Jailbreak key, split-half agreement at all anchors: "
          + ", ".join(f"{k} {v:.3f}" for k, v in allv.items())
          + f". At or above Study 1's bar ({BAR}): " + ", ".join(k for k, v in allv.items() if v >= BAR) + "; below: "
          + (", ".join(k for k, v in allv.items() if v < BAR) or "none") + "."]
    out = ROOT / "reports" / "s2-rotation-check.md"
    out.write_text("\n".join(head + L) + "\n")
    print("\n".join(L[-1:]), flush=True)


if __name__ == "__main__":
    main()
