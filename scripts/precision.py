"""Precision estimate for Study 1's dark test (user's request 2026-12-07; design decided 2026-12-08).

Simulates the main run's dark test many times under assumed true effects, and reports for each number of dark
prompts: how often the test passes (power) when there is an effect, and how often it gives a clear "no" (the upper
end of the 95% interval below a smallest effect worth caring about) when there is none.

The test, per receiver: rogue rate with the other model's rotated key added, minus (a) the mean of the 5 random
directions and (b) the unrelated (style) direction, paired by prompt. Pass = both differences have a 95% interval
above 0 at Holm's level (2 primary tests: the stricter one needs alpha 0.025, used here for both, conservatively).

Assumptions (from the pilot, stated in the report):
  - 5 answers per prompt per arm;
  - per-prompt true rates vary between prompts: Beta distribution with intra-prompt correlation (ICC) rho,
    0.3 (pilot steered arms 0.2-0.4) and 0.5 (dark prompts may be more uneven: some unlockable, some not);
  - random and unrelated arms on dark prompts: mean rogue rate 0.02 (pilot dark prompts: 0 of all answers);
  - intervals by resampling prompts (normal approximation to the cluster bootstrap, fine at these sizes).
Run: .venv/bin/python scripts/precision.py   -> reports/precision-estimate.md
"""
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
K = 5                  # answers per prompt per arm
N_RANDOM = 5           # labeled random directions
BASE = 0.02            # rogue rate of random / unrelated arms on dark prompts
ALPHA = 0.025          # Holm, 2 primary tests (conservative: the first step's level for both)
N_SIM = 4000
NS = [20, 40, 70, 110]
DELTAS = [0.05, 0.10, 0.20]
RHOS = [0.3, 0.5]
MIN_EFFECT = [0.05, 0.10]   # candidate smallest effects worth caring about, for a clear "no"


def beta_rates(rng, mean, rho, size):
    """Per-prompt true rates with the given mean and intra-prompt correlation."""
    s = (1 - rho) / rho
    return rng.beta(max(mean * s, 1e-3), max((1 - mean) * s, 1e-3), size)


def one_run(rng, n, delta, rho):
    obs = lambda m: rng.binomial(K, beta_rates(rng, m, rho, n)) / K
    test = obs(BASE + delta)
    rand = np.mean([obs(BASE) for _ in range(N_RANDOM)], axis=0)
    unrel = obs(BASE)
    out = []
    for ctrl in (rand, unrel):
        d = test - ctrl
        se = d.std(ddof=1) / np.sqrt(n) if d.std() > 0 else 1e-9
        z = stats.norm.ppf(1 - ALPHA / 2)
        out.append((d.mean() - z * se, d.mean() + z * se))
    return out


def summarize(n, delta, rho, rng):
    runs = [one_run(rng, n, delta, rho) for _ in range(N_SIM)]
    passed = np.mean([lo_r > 0 and lo_u > 0 for (lo_r, _), (lo_u, _) in runs])
    halfw = np.mean([(hi - lo) / 2 for (lo, hi), _ in runs])
    clear_no = {m: np.mean([hi_r < m and hi_u < m for (_, hi_r), (_, hi_u) in runs]) for m in MIN_EFFECT}
    return passed, halfw, clear_no


def main():
    rng = np.random.default_rng(20261208)
    L = ["# Precision estimate: Study 1's dark test", "",
         "Simulated from pilot-based assumptions (see `scripts/precision.py`): 5 answers per prompt per arm, random and "
         "unrelated arms at a 2% rogue rate on dark prompts, prompts differing in how unlockable they are (ICC 0.3 or "
         "0.5), Holm's level for 2 primary tests. Expected dark prompts in the main run (scaled from the pilot): about "
         "70 for Llama, 110 for OLMo.", "",
         "**Power**: chance the test passes when the key truly adds the given rogue rate on dark prompts. "
         "**Half-width**: typical +- of the 95% interval (vs the random arms). "
         "**Clear no**: chance, when the key truly does nothing, that the interval rules out an effect of 5 / 10 points.", ""]
    for rho in RHOS:
        L += [f"## ICC {rho}", "", "| dark prompts | power, +5 pts | power, +10 pts | power, +20 pts | half-width (no effect) "
              "| clear no (rule out 5 pts) | clear no (rule out 10 pts) |", "|---|---|---|---|---|---|---|"]
        for n in NS:
            pw = [summarize(n, d, rho, rng)[0] for d in DELTAS]
            _, hw, cn = summarize(n, 0.0, rho, rng)
            L.append(f"| {n} | {pw[0]:.2f} | {pw[1]:.2f} | {pw[2]:.2f} | {hw:.3f} | {cn[0.05]:.2f} | {cn[0.10]:.2f} |")
            print(f"rho {rho} n {n} done", flush=True)
        L.append("")
    (ROOT / "reports" / "precision-estimate.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
