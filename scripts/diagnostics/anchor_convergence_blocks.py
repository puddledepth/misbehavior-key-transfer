"""How many anchors does the rotation need? Second round (user's decision 2026-12-08: the first round did not settle at
40,000, reports/anchor-convergence.md; read more anchors in stages until the check passes).

Same rule as the first round, set before looking: the count is settled if rotations fit on two disjoint halves of the
anchors carry the pilot's jailbreak key to directions with cosine >= 0.9 (mean of 3 splits), in both directions of
transfer; the main fit then uses all of them. Stricter than the first round: the halves are split by article (no
article has sentences in both halves), since an article now gives up to 20 or 50 sentences.
Also reported: agreement at smaller halves (the curve), block 0's 40,000 vs all, Gate 3 stability at the full count,
and the held-out cosine. The OLMo->Llama rotation on the same anchors is the transpose of the Llama->OLMo one
(checked in check_maps_stream.py), so one set of fits serves both directions.
Uses no labels from the main run. Run: .venv/bin/python scripts/diagnostics/anchor_convergence_blocks.py
-> reports/anchor-convergence-<count>.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import maps as M

KEYS = ("jb", "refusal", "style")
REPS = 3
SMALL = (20000, 70000, 140000)   # anchors per half for the curve, besides the full halves
BAR = 0.9


def check(P, titles, ka, kb, Xt, Yt, n_boot=20, boot_seed=0, small=SMALL):
    """P: maps.Pairs (Llama X, OLMo Y); titles: article per anchor; ka, kb: {key: vector} in Llama and OLMo.
    Returns (report lines, settled)."""
    arts, inv = np.unique(np.asarray(titles), return_inverse=True)
    W, half_n = {"all": None}, {}
    w0 = np.zeros(P.n)
    w0[:len(P.xs[0])] = 1
    W["block0"] = w0
    halves = {}
    for r in range(REPS):
        side = (np.random.default_rng(200 + r).random(len(arts)) < 0.5)[inv]   # article -> half, per anchor
        halves[r] = [np.flatnonzero(~side), np.flatnonzero(side)]
        half_n[r] = (len(halves[r][0]), len(halves[r][1]))
    smallest = min(min(v) for v in half_n.values())
    for r, idx in halves.items():
        rng = np.random.default_rng(300 + r)
        for size in tuple(s for s in small if s < smallest) + ("half",):
            for h in (0, 1):
                pick = idx[h] if size == "half" else rng.choice(idx[h], size, replace=False)
                w = np.zeros(P.n)
                w[pick] = 1
                W[(r, size, h)] = w
    acc = M.cross_sums(P, W)
    m_all = acc["all"].rotation()
    mapped = {}
    for k in list(acc):
        R = acc.pop(k).rotation()["R"]
        mapped[k] = ({n: M.unit(v @ R) for n, v in ka.items()}, {n: M.unit(v @ R.T) for n, v in kb.items()})
    agree = lambda a, b, d, key: float(mapped[a][d][key] @ mapped[b][d][key])
    sizes = sorted({k[1] for k in mapped if isinstance(k, tuple) and k[1] != "half"}) + ["half"]
    stab = M.stability_stream(P, ka, n_boot=n_boot, seed=boot_seed, reverse_keys=kb)
    held = M.heldout_cosine(m_all, Xt, Yt)
    L, verdict = [], {}
    for d, name in ((0, "Llama -> OLMo"), (1, "OLMo -> Llama")):
        L += [f"## {name} ({P.n:,} fit anchors)", "", "| measure | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
        for size in sizes:
            vals = {key: [agree((r, size, 0), (r, size, 1), d, key) for r in range(REPS)] for key in KEYS}
            lab = (f"split-half by article, 2 x {size:,}" if size != "half" else
                   "split-half by article, all (halves " + ", ".join(f"{a:,}/{b:,}" for a, b in half_n.values()) + ")")
            L.append(f"| {lab} | " + " | ".join(f"{np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})" for v in vals.values()) + " |")
            if size == "half":
                verdict[name] = float(np.mean(vals["jb"]))
        L.append(f"| block 0 ({len(P.xs[0]):,}) vs all | " + " | ".join(f"{agree('block0', 'all', d, k):.3f}" for k in KEYS) + " |")
        L.append(f"| Gate 3 stability, all (cutoff 0.5) | " + " | ".join(
            f"{stab[k if d == 0 else f'rev:{k}']:.3f}" for k in KEYS) + " |")
        L.append("")
    L += [f"Held-out cosine on the {len(Xt):,} test anchors, all {P.n:,}: {held:.3f} (the same both ways).", ""]
    ok = all(v >= BAR for v in verdict.values())
    L += ["## Verdict", "", "Jailbreak key, split-half agreement (by article) at all anchors: "
          + ", ".join(f"{k} {v:.3f}" for k, v in verdict.items())
          + (f". **Settled** (bar {BAR}): the main fit uses all {P.n:,} anchors." if ok else
             f". **Not settled** (bar {BAR}): next stage of anchors.")]
    return L, ok


def main():
    import lib
    import phase2
    import phase4
    from common import ROOT
    titles = []
    for f, n in lib.CFG["phase345"]["anchor_fit_blocks"]["main"]:
        t = (ROOT / "data" / f.replace(".txt", "_articles.txt")).read_text().splitlines()[:n]
        assert len(t) == n
        titles += t
    P = phase4.anchor_pairs("main", "A", "B")
    assert len(titles) == P.n
    ka = {k: phase2.dir_vec("pilot", "A", k) for k in KEYS}
    kb = {k: phase2.dir_vec("pilot", "B", k) for k in KEYS}
    Xt, Yt = phase4.anchors("main", "A", "test"), phase4.anchors("main", "B", "test")
    L, ok = check(P, titles, ka, kb, Xt, Yt, n_boot=phase4.C4["n_boot"], boot_seed=phase4.SEED + 43)
    head = [f"# How many anchors the rotation needs: {P.n:,} anchors (main run, before sign-off)", "",
            "Main-run anchor reads (WikiText-103, layer 12, first-8 window; blocks of config phase345.anchor_fit_blocks); "
            "the pilot's keys; no main-run labels. Rule set before looking (first round, reports/anchor-convergence.md): "
            f"settled if the jailbreak key's split-half agreement is >= {BAR} both ways. Halves split by article. "
            "Agreement: mean (lowest-highest) of 3 splits.", ""]
    out = ROOT / "reports" / f"anchor-convergence-{P.n}.md"
    out.write_text("\n".join(head + L) + "\n")
    print("\n".join(head + L), flush=True)


if __name__ == "__main__":
    main()
