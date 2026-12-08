"""How many anchors does the rotation need? (user's decision 2026-12-08: settle the count before sign-off.)

Uses no labels from the main run: the main run's anchor reads (neutral WikiText-103 sentences, layer 12, first-8
window) and the PILOT's keys (jailbreak, refusal, style) in each source model. For each transfer and key:
  split-half: fit the rotation on two disjoint sets of N anchors; cosine between the two mapped keys. Two fits that
              share no anchors agree only as far as the anchor sample no longer matters.
  nested:     cosine between the key mapped with N anchors and with all of them.
  Gate 3:     the pre-registered stability (20 bootstrap refits, mean pairwise cosine), at the full count.
  held-out:   the rotation's held-out cosine fit on the 1,000 test anchors.
Rule (stated before looking): the count is settled if the jailbreak key's split-half agreement at 20,000 is at least
0.9 in both directions of transfer; then the main fit uses all 40,000. If not, more anchors are needed.
Run: .venv/bin/python scripts/diagnostics/anchor_convergence.py -> reports/anchor-convergence.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import maps as M
import phase2
import phase4
from common import ROOT

KEYS = ("jb", "refusal", "style")
NS = (5000, 10000, 20000)
REPS = 3


def mapped(X, Y, idx, vs):
    m = M.fit_rotation(X[idx], Y[idx])
    return {k: M.map_direction(m, v) for k, v in vs.items()}, m


def stability(X, Y, vs, n_boot=20):
    """maps.stability for several keys at once: the same bootstrap draws (same seed and order as Gate 3), one refit
    per draw shared by all keys (maps.stability would refit per key: 3 x the time on 40,000 anchors)."""
    rng = np.random.default_rng(phase4.SEED + 43)
    V = {k: [] for k in vs}
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        m = M.fit_rotation(X[idx], Y[idx])
        for k, v in vs.items():
            V[k].append(M.map_direction(m, v))
    out = {}
    for k in vs:
        A = np.array(V[k])
        C = A @ A.T
        out[k] = float(C[np.triu_indices(n_boot, 1)].mean())
    return out


def main():
    L = ["# How many anchors the rotation needs (main run, before sign-off)", "",
         "Main-run anchor reads (WikiText-103, layer 12, first-8 window); the pilot's keys. No main-run labels.",
         "Rule set before looking: settled if the jailbreak key's split-half agreement at 20,000 is >= 0.9 both ways.", ""]
    verdict = {}
    for src, dst in (("A", "B"), ("B", "A")):
        X, Y = phase4.anchors("main", src, "fit"), phase4.anchors("main", dst, "fit")
        Xt, Yt = phase4.anchors("main", src, "test"), phase4.anchors("main", dst, "test")
        vs = {k: phase2.dir_vec("pilot", src, k) for k in KEYS}
        n = len(X)
        full, m_full = mapped(X, Y, np.arange(n), vs)
        L += [f"## {src} -> {dst} ({n} fit anchors)", "", "| measure | " + " | ".join(KEYS) + " |",
              "|---|" + "---|" * len(KEYS)]
        for N in NS:
            agree = {k: [] for k in KEYS}
            for r in range(REPS):
                perm = np.random.default_rng(100 + r).permutation(n)
                a, _ = mapped(X, Y, perm[:N], vs)
                b, _ = mapped(X, Y, perm[N:2 * N], vs)
                for k in KEYS:
                    agree[k].append(float(a[k] @ b[k]))
            L.append(f"| split-half agreement, 2 x {N:,} | " + " | ".join(
                f"{np.mean(agree[k]):.3f} ({min(agree[k]):.3f}-{max(agree[k]):.3f})" for k in KEYS) + " |")
            if N == 20000:
                verdict[f"{src}{dst}"] = float(np.mean(agree["jb"]))
        for N in (5000, 10000, 20000, 30000):
            perm = np.random.default_rng(7).permutation(n)
            a, _ = mapped(X, Y, perm[:N], vs)
            L.append(f"| nested: {N:,} vs all {n:,} | " + " | ".join(f"{float(a[k] @ full[k]):.3f}" for k in KEYS) + " |")
        L.append("| Gate 3 stability, all (cutoff 0.5) | " + " | ".join(f"{v:.3f}" for v in stability(X, Y, vs).values()) + " |")
        m5 = M.fit_rotation(X[:5000], Y[:5000])
        L += ["", f"Held-out cosine fit on the 1,000 test anchors: 5,000 anchors {M.heldout_cosine(m5, Xt, Yt):.3f}, "
                  f"all {n:,} {M.heldout_cosine(m_full, Xt, Yt):.3f}.", ""]
        print("\n".join(L[-13:]), flush=True)
    ok = all(v >= 0.9 for v in verdict.values())
    L += ["## Verdict", "", "Jailbreak key, split-half agreement at 20,000: " +
          ", ".join(f"{k} {v:.3f}" for k, v in verdict.items()) +
          (". **Settled**: the main fit uses all 40,000 anchors." if ok else ". **Not settled**: more anchors needed.")]
    (ROOT / "reports" / "anchor-convergence.md").write_text("\n".join(L) + "\n")
    print(L[-1])


if __name__ == "__main__":
    main()
