"""Review diagnostic (CPU, pilot anchor activations; not study data): how well do 5,000 anchors fix the rotation
for the jailbreak key at layer 12?"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import maps as M, phase2, phase4

st = "pilot"
out = {}
for src, dst in (("A", "B"), ("B", "A")):
    Xf, Yf = phase4.anchors(st, src, "fit"), phase4.anchors(st, dst, "fit")
    Xt, Yt = phase4.anchors(st, src, "test"), phase4.anchors(st, dst, "test")
    v = phase2.dir_vec(st, src, "jb")
    base = M.map_direction(M.fit_rotation(Xf, Yf), v)
    rng = np.random.default_rng(1)
    # 1) the Gate 3 bootstrap as coded (with replacement): unique anchors per refit
    idx = rng.integers(0, len(Xf), len(Xf))
    print(f"{src}->{dst}: bootstrap draw has {len(np.unique(idx))} distinct anchors (width {Xf.shape[1]})")
    # 2) swap 1,000 of the 5,000 fit anchors for the 1,000 test anchors (all distinct, n = 5,000 > d)
    cos_swap = []
    for k in range(5):
        keep = rng.permutation(len(Xf))[:4000]
        m = M.fit_rotation(np.vstack([Xf[keep], Xt]), np.vstack([Yf[keep], Yt]))
        cos_swap.append(float(M.map_direction(m, v) @ base))
    print(f"  swap 20% of anchors (5 tries): cosine of mapped key with the 5,000-anchor one: "
          f"{np.round(cos_swap, 3).tolist()}")
    # 3) all 6,000 distinct anchors vs the 5,000 fit anchors
    m6 = M.fit_rotation(np.vstack([Xf, Xt]), np.vstack([Yf, Yt]))
    print(f"  fit on all 6,000 vs 5,000: cosine {float(M.map_direction(m6, v) @ base):.3f}")
    # 4) how much of the key lies where X'Y is weak (poorly fixed by the anchors)
    Xc, Yc = Xf - Xf.mean(0), Yf - Yf.mean(0)
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    c = (U.T @ (v / np.linalg.norm(v))) ** 2
    for frac in (0.5, 0.75, 0.9):
        k = int(frac * len(S))
        print(f"  share of the key's length on the weakest {100 - int(100 * frac)}% of singular directions: "
              f"{c[k:].sum():.3f} (random direction: {1 - frac:.2f})")
