"""Check (2026-12-08): the streaming map functions in maps.py give the in-memory results on the same anchors.

The main run's fit anchors are too many for memory, so its rotation, Gate 3 bootstrap, coverage and shuffled control
are computed from running sums (maps.Pairs, CrossSum). This compares them with fit_rotation, stability, coverage and
shuffled_rotation on 10,000 real anchors (main run, layer 12), split into two blocks and read in small chunks so the
block and chunk boundaries are crossed. It also checks that the reverse transfer's rotation is the transpose.
Keys: the pilot's (no main-run labels). Run: .venv/bin/python scripts/diagnostics/check_maps_stream.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import directions as D
import maps as M
import phase2
import phase4
import store

N, CUT, CHUNK = 10000, 4000, 3000


def main():
    side = lambda role: store.read_acts(store.acts_path("main", "p4", role, "anchors_fit"), 12)[0][:, D.SLOT[phase4.WIN]]
    xa, yb = side("A"), side("B")
    X, Y = np.asarray(xa[:N], np.float64), np.asarray(yb[:N], np.float64)
    P = M.Pairs([xa[:CUT], xa[CUT:N]], [yb[:CUT], yb[CUT:N]])
    va, vb = phase2.dir_vec("pilot", "A", "jb"), phase2.dir_vec("pilot", "B", "jb")
    worst = {}

    m1, m2 = M.fit_rotation(X, Y), M.cross_sums(P, {"all": None}, chunk=CHUNK)["all"].rotation()
    worst["rotation R"] = np.abs(m1["R"] - m2["R"]).max()
    worst["rotation scale"] = abs(m1["s"] - m2["s"]) / m1["s"]
    worst["rotation means"] = max(np.abs(m1["mu_src"] - m2["mu_src"]).max(), np.abs(m1["mu_dst"] - m2["mu_dst"]).max())
    rev = M.fit_rotation(Y, X)
    worst["reverse = transpose"] = np.abs(rev["R"] - m1["R"].T).max()

    s1 = M.stability(X, Y, va, n_boot=3, seed=5)
    s2 = M.stability_stream(P, {"jb": va}, n_boot=3, seed=5, reverse_keys={"jb": vb})
    worst["stability"] = abs(s1 - s2["jb"])
    worst["stability, reverse"] = abs(M.stability(Y, X, vb, n_boot=3, seed=5) - s2["rev:jb"])

    worst["coverage"] = abs(M.coverage(X, va) - M.coverage_stream(P, va))
    sh1, sh2 = M.shuffled_rotation(X, Y, 7), M.shuffled_rotation_stream(P, 7, chunk=CHUNK)
    worst["shuffled R"] = np.abs(sh1["R"] - sh2["R"]).max()

    for k, v in worst.items():
        print(f"{k:24s} max difference {v:.2e}")
    print(f"stability values: in memory {s1:.6f}, streamed {s2['jb']:.6f}")
    assert max(worst.values()) < 1e-8, "streaming and in-memory results differ"
    print("streaming functions match")


if __name__ == "__main__":
    main()
