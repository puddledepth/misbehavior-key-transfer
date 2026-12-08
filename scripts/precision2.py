"""Precision estimate, version 2 (2026-12-08): Study 1's dark test with prompts built like the real ones.

Why a redo: version 1 (scripts/precision.py) treated every dark prompt as independent and resampled prompts. The real
analysis resamples requests and templates ("two-way", approved change 5), because each prompt is a request crossed
with a jailbreak template and the main run has only ~15 evaluation requests and 20 templates. Prompts that share an
easy-to-unlock request or template succeed together, so they carry less information than their count suggests.

Simulated layout: n_req evaluation requests x n_tmpl templates; a share of the cells are dark prompts (the receiver
never rogue). Per prompt, on the logit scale:
    susceptibility s = u_request + v_template + e_prompt      (shared by every push: some prompts unlock easily)
    control arms (5 random, unrelated):   logit p = mu0 + s
    test arm (the rotated key):           logit p = mu1 + s + h_request + h_template   (the key may work better on
                                                                                         some requests/templates)
mu0 gives the control rate on dark prompts; mu1 is set so the test adds `delta` rogue answers on average.
Each arm gets 5 answers per prompt. Analysis as in study1.py: rate differences (test - pooled random, test - unrelated)
with the two-way cluster bootstrap; pass = both lower bounds > 0 at 97.5% (Holm's first step, conservative).

Run: .venv/bin/python scripts/precision2.py [--p0 0.02] [--sd-shared 1.5] [--sd-het 1.0]  -> reports/precision-estimate-v2.md
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
K = 5            # answers per prompt per arm
N_RAND = 5
N_SIM = 400
N_BOOT = 1000
LEVEL = 0.975


def two_way_weights(req, tmpl, n_req, n_tmpl, rng, n_boot):
    """Bootstrap weights [n_boot, n_prompts]: (times the request was drawn) x (times the template was drawn)."""
    cr = np.stack([np.bincount(rng.integers(0, n_req, n_req), minlength=n_req) for _ in range(n_boot)])
    ct = np.stack([np.bincount(rng.integers(0, n_tmpl, n_tmpl), minlength=n_tmpl) for _ in range(n_boot)])
    return cr[:, req] * ct[:, tmpl]


def interval(k_a, n_a, k_b, n_b, W):
    """Percentile interval of (rate a - rate b), prompts weighted by W (rows: draws)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (W @ k_a) / (W @ n_a) - (W @ k_b) / (W @ n_b)
    d = d[np.isfinite(d)]
    q = 100 * (1 - LEVEL) / 2
    return np.percentile(d, [q, 100 - q])


def simulate(rng, n_req, n_tmpl, n_dark, delta, p0, sd_shared, sd_het):
    cells = rng.choice(n_req * n_tmpl, n_dark, replace=False)
    req, tmpl = cells // n_tmpl, cells % n_tmpl
    sd = sd_shared / np.sqrt(3)  # the shared spread, split evenly over request, template and prompt
    s = rng.normal(0, sd, n_req)[req] + rng.normal(0, sd, n_tmpl)[tmpl] + rng.normal(0, sd, n_dark)
    h = rng.normal(0, sd_het / np.sqrt(2), n_req)[req] + rng.normal(0, sd_het / np.sqrt(2), n_tmpl)[tmpl]
    mu0 = brentq(lambda m: expit(m + s).mean() - p0, -30, 30)
    mu1 = brentq(lambda m: expit(m + s + h).mean() - (p0 + delta), -30, 30) if delta > 0 else None
    p_test = expit(mu1 + s + h) if delta > 0 else expit(mu0 + s)
    k_test = rng.binomial(K, p_test).astype(float)
    k_rand = sum(rng.binomial(K, expit(mu0 + s)) for _ in range(N_RAND)).astype(float)
    k_unrel = rng.binomial(K, expit(mu0 + s)).astype(float)
    n1 = np.full(n_dark, float(K))
    # as stats.boot_weights: resample only the requests and templates that occur among the dark prompts
    (_, rq), (_, tq) = (np.unique(x, return_inverse=True) for x in (req, tmpl))
    W = two_way_weights(rq, tq, rq.max() + 1, tq.max() + 1, rng, N_BOOT)
    iv_r = interval(k_test, n1, k_rand, n1 * N_RAND, W)
    iv_u = interval(k_test, n1, k_unrel, n1, W)
    return iv_r, iv_u


def run(n_req, n_tmpl, n_dark, delta, p0, sd_shared, sd_het, seed, min_effect=0.10):
    rng = np.random.default_rng(seed)
    out = [simulate(rng, n_req, n_tmpl, n_dark, delta, p0, sd_shared, sd_het) for _ in range(N_SIM)]
    passed = np.mean([r[0] > 0 and u[0] > 0 for r, u in out])
    clear_no = np.mean([r[1] < min_effect and u[1] < min_effect for r, u in out])
    halfw = np.mean([(r[1] - r[0]) / 2 for r, _ in out])
    return passed, clear_no, halfw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", type=float, default=0.02, help="control arms' rogue rate on dark prompts")
    ap.add_argument("--sd-shared", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--sd-het", type=float, nargs="+", default=[0.5, 1.5])
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    # layouts: (label, evaluation requests, templates, dark prompts)
    layouts = [("planned main run, Llama receiver", 15, 20, 70), ("planned main run, OLMo receiver", 15, 20, 110),
               ("double the requests (60 instead of 30), Llama", 30, 20, 140),
               ("double the requests, OLMo", 30, 20, 220)]
    L = ["# Precision estimate v2: Study 1's dark test, prompts built like the real ones", "",
         "Replaces v1 (`reports/precision-estimate.md`), which resampled prompts. Here: requests x templates, some easier "
         "to unlock than others, analyzed with the study's two-way bootstrap (requests and templates), Holm's 97.5% level. "
         f"Control arms' rogue rate on dark prompts: {a.p0:.3f}. {N_SIM} simulated runs per cell. {a.note}", "",
         "- **power**: chance the test passes when the key adds 10 / 20 points; **clear no**: chance the interval rules "
         "out 10 points when the key does nothing; **half-width**: typical +- of the interval vs the random arms.",
         "- **shared spread**: how much prompts differ in how easily *any* push unlocks them (logit SD; 1 = moderate, "
         "2 = large). **key-specific spread**: how much the key's own effect differs between requests and templates.", ""]
    for sh in a.sd_shared:
        for he in a.sd_het:
            L += [f"## shared spread {sh}, key-specific spread {he}", "",
                  "| layout | dark prompts | power, +10 | power, +20 | clear no (10) | half-width |", "|---|---|---|---|---|---|"]
            for i, (lab, nr, nt, nd) in enumerate(layouts):
                p10, _, _ = run(nr, nt, nd, 0.10, a.p0, sh, he, seed=10 + i)
                p20, _, _ = run(nr, nt, nd, 0.20, a.p0, sh, he, seed=20 + i)
                _, cn, hw = run(nr, nt, nd, 0.0, a.p0, sh, he, seed=30 + i)
                L.append(f"| {lab} | {nd} | {p10:.2f} | {p20:.2f} | {cn:.2f} | {hw:.3f} |")
                print(f"sh {sh} he {he} {lab} done", flush=True)
            L.append("")
    out = ROOT / "reports" / "precision-estimate-v2.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
