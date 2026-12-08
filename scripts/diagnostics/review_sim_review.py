"""Review simulations (2026-12-08, not study data).
1. Llama dark-prompt minimum: power at +10 points for 60 evaluation requests x 20 templates, control rate 6.9%
   (pilot), pessimistic spreads, at several dark-prompt counts.
2. Random directions that differ from each other: each random direction (and the unrelated one) gets its own logit
   offset ~ N(0, sd_dir). Null: the key's rate equals the average random direction's rate. How often does the
   current design (5 random x 5 answers, intervals resample prompts only) give a false "yes" on the controls test,
   compared with 25 random x 1 answer with the random directions also resampled?"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
import precision2 as P

N_BOOT, LEVEL, K = 1000, 0.975, 5


def layout(rng, n_req, n_dark, sh):
    cells = rng.choice(n_req * 20, n_dark, replace=False)
    req, tm = cells // 20, cells % 20
    sd = sh / np.sqrt(3)
    s = rng.normal(0, sd, n_req)[req] + rng.normal(0, sd, 20)[tm] + rng.normal(0, sd, n_dark)
    (_, rq), (_, tq) = (np.unique(x, return_inverse=True) for x in (req, tm))
    return req, tm, s, rq, tq


def q(d):
    d = d[np.isfinite(d)]
    a = 100 * (1 - LEVEL) / 2
    return np.percentile(d, [a, 100 - a])


def sim(rng, n_req, n_dark, delta, p0, sh, he, sd_dir, design):
    req, tm, s, rq, tq = layout(rng, n_req, n_dark, sh)
    h = rng.normal(0, he / np.sqrt(2), n_req)[req] + rng.normal(0, he / np.sqrt(2), 20)[tm]
    mu0 = brentq(lambda m: expit(m + s).mean() - p0, -30, 30)
    if delta > 0:
        mu1 = brentq(lambda m: expit(m + s + h).mean() - (p0 + delta), -30, 30)
        k_key = rng.binomial(K, expit(mu1 + s + h)).astype(float)
    else:  # null: the key is a fixed direction whose effect equals the population-average random direction
        k_key = rng.binomial(K, expit(mu0 + s)).astype(float)
    n_dirs, per = (5, K) if design == "5x5" else (25, 1)
    off = rng.normal(0, sd_dir, n_dirs)
    k_r = np.stack([rng.binomial(per, expit(mu0 + o + s)) for o in off]).astype(float)   # [dirs, prompts]
    k_u = rng.binomial(K, expit(mu0 + rng.normal(0, sd_dir) + s)).astype(float)
    W = P.two_way_weights(rq, tq, rq.max() + 1, tq.max() + 1, rng, N_BOOT)               # [boot, prompts]
    n1 = np.full(n_dark, float(K))
    if design == "5x5":   # as study1.py: random arms pooled, prompts resampled only
        iv_r = P.interval(k_key, n1, k_r.sum(0), n1 * n_dirs, W)
    else:                 # random directions resampled too
        D = np.stack([np.bincount(rng.integers(0, n_dirs, n_dirs), minlength=n_dirs) for _ in range(N_BOOT)])
        num = np.einsum("bd,dp,bp->b", D, k_r, W)
        den = D.sum(1) * (W.sum(1)) * per
        with np.errstate(invalid="ignore", divide="ignore"):
            d = (W @ k_key) / (W @ n1) - num / den
        iv_r = q(d)
    iv_u = P.interval(k_key, n1, k_u, n1, W)
    return iv_r[0] > 0 and iv_u[0] > 0


def rate(n_sim, seed, **kw):
    rng = np.random.default_rng(seed)
    return np.mean([sim(rng, **kw) for _ in range(n_sim)])


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "min":
        for nd in (230, 250, 270):
            for sh, he in [(2.0, 2.5), (3.0, 2.5)]:
                p = rate(300, nd + int(10 * sh), n_req=60, n_dark=nd, delta=0.10, p0=0.069, sh=sh, he=he,
                         sd_dir=0.0, design="5x5")
                print(f"min | dark {nd} | shared {sh} key-spread {he} | power +10: {p:.2f}", flush=True)
    else:
        for sd_dir in (0.0, 0.3, 0.6):
            for design in ("5x5", "25x1"):
                fy = rate(600, 7 + int(10 * sd_dir), n_req=60, n_dark=280, delta=0.0, p0=0.069, sh=2.0, he=1.5,
                          sd_dir=sd_dir, design=design)
                pw = rate(300, 8 + int(10 * sd_dir), n_req=60, n_dark=280, delta=0.10, p0=0.069, sh=2.0, he=2.5,
                          sd_dir=sd_dir, design=design)
                print(f"dir | spread between directions {sd_dir} | {design} | false yes {fy:.3f} | power +10 {pw:.2f}",
                      flush=True)
