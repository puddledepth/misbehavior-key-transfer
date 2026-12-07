"""CPU tests for maps.py on synthetic data where the true map is known.

  1. a planted rotation + scale + shift is recovered: directions, points, scale, patch values
  2. different widths (Qwen-like): the semi-orthogonal fit recovers a planted embedding
  3. ridge recovers a planted linear map and picks a sensible penalty; its reverse-map probe
     direction scores receiver activations like the source probe scores the source
  4. controls: random rotations are (semi-)orthogonal; a shuffled fit transfers nothing
  5. diagnostics: held-out cosine, coverage, stability, chain composition, identity distance
Run: .venv/bin/python scripts/test_maps.py
"""
import numpy as np

import maps as M
from testutil import check

rng = np.random.default_rng(0)
n, d = 600, 40
latent = rng.standard_normal((n, d)) * np.linspace(3, 0.5, d)  # anisotropic, like real activations


def haar(a, b, seed):
    return M.random_rotation(a, b, seed)["R"]


print("1. rotation + scale")
R0, s0 = haar(d, d, 1), 2.5
muX, muY = rng.standard_normal(d) * 4, rng.standard_normal(d) * 4
X = latent + muX
Y = muY + s0 * latent @ R0 + 0.05 * rng.standard_normal((n, d))
m = M.fit_rotation(X[:500], Y[:500])
v = M.unit(rng.standard_normal(d))
check(f"scale recovered ({m['s']:.3f} vs {s0})", abs(m["s"] - s0) < 0.02)
check("direction maps as v R0", M.unit(v @ R0) @ M.map_direction(m, v) > 0.999)
check("held-out points mapped (cos > 0.99)", M.heldout_cosine(m, X[500:], Y[500:]) > 0.99)
a = X[510]
t = M.map_value(m, a, v)
t_skill = m["s"] * ((a - m["mu_src"]) @ v) + m["mu_dst"] @ M.map_direction(m, v)
check(f"patch value equals SKILL.md's formula for a square rotation ({t:.4f} vs {t_skill:.4f})", abs(t - t_skill) < 1e-8)
check("patch value near the true receiver value", abs(t - Y[510] @ M.map_direction(m, v)) < 0.5)

print("2. different widths")
# Shared factors Z (28 of them), embedded at width 40 in the source and 28 in the receiver:
# the realistic case for Llama (4,096) -> Qwen (3,584).
dB = 28
Z = rng.standard_normal((n, dB)) * np.linspace(3, 0.5, dB)
Ax = haar(dB, d, 2)          # [28, 40], orthonormal rows
Ay = haar(dB, dB, 3)
Xw = Z @ Ax + 1.0 + 0.05 * rng.standard_normal((n, d))
Yq = 1.7 * Z @ Ay + 0.05 * rng.standard_normal((n, dB))
mq = M.fit_rotation(Xw[:500], Yq[:500])
check("semi-orthogonal shape, orthonormal columns",
      mq["R"].shape == (d, dB) and np.allclose(mq["R"].T @ mq["R"], np.eye(dB), atol=1e-8))
check(f"narrower receiver: held-out cos > 0.99 ({M.heldout_cosine(mq, Xw[500:], Yq[500:]):.4f})",
      M.heldout_cosine(mq, Xw[500:], Yq[500:]) > 0.99)
check(f"scale recovered ({mq['s']:.3f} vs 1.7)", abs(mq["s"] - 1.7) < 0.05)
zv = M.unit(rng.standard_normal(dB))  # a direction in the shared factors
check("direction maps as the planted embedding", M.unit(zv @ Ay) @ M.map_direction(mq, zv @ Ax) > 0.99)
mback = M.fit_rotation(Yq[:500], Xw[:500])
check("wider receiver: R is [28, 40]", mback["R"].shape == (dB, d))
check(f"wider receiver: held-out cos > 0.99 ({M.heldout_cosine(mback, Yq[500:], Xw[500:]):.4f})",
      M.heldout_cosine(mback, Yq[500:], Xw[500:]) > 0.99)

print("3. ridge")
W0 = haar(d, d, 5) * np.linspace(2.0, 0.5, d)  # a general linear map, condition number 4
Yr = latent @ W0 + muY + 0.1 * rng.standard_normal((n, d))
r = M.fit_ridge(X[:500], Yr[:500])
pred = M.map_points(r, X[500:])
r2 = 1 - ((pred - Yr[500:]) ** 2).sum() / ((Yr[500:] - Yr[500:].mean(0)) ** 2).sum()
check(f"ridge predicts held-out anchors (R^2 {r2:.3f})", r2 > 0.98)
check(f"penalty is inside the grid (rank {r['alpha_rank']} of {r['n_alphas']})",
      0 < r["alpha_rank"] < r["n_alphas"] - 1)
rev = M.fit_ridge(Yr[:500], X[:500])
u = M.probe_direction_ridge(rev, v)
src_score = X[500:] @ v
dst_score = Yr[500:] @ u
check("reverse-map probe ranks receiver anchors like the source probe (corr > 0.95)",
      np.corrcoef(src_score, dst_score)[0, 1] > 0.95)

print("4. controls")
Rr = M.random_rotation(d, d, 7)["R"]
check("random rotation is orthogonal", np.allclose(Rr @ Rr.T, np.eye(d), atol=1e-10))
check("random rotations differ by seed", not np.allclose(Rr, M.random_rotation(d, d, 8)["R"]))
sh = M.shuffled_rotation(X[:500], Y[:500], 3)
check(f"shuffled fit transfers little (held-out cos {M.heldout_cosine(sh, X[500:], Y[500:]):.2f})",
      M.heldout_cosine(sh, X[500:], Y[500:]) < 0.3)

print("5. diagnostics")
top = np.eye(d)[0]  # the highest-variance latent axis
check("coverage: high-variance axis > 1 > low-variance axis",
      M.coverage(latent, top) > 1 > M.coverage(latent, np.eye(d)[-1]))
st = M.stability(X[:500], Y[:500], top, n_boot=8)
check(f"stability of a well-covered direction is high ({st:.3f})", st > 0.95)
noisy = Y[:500] + 3 * rng.standard_normal((500, d))
st_low = M.stability(X[:500], noisy, np.eye(d)[-1], n_boot=8)
check(f"stability drops for a poorly covered direction in noise ({st_low:.3f} < {st:.3f})", st_low < st)
R1, R2 = haar(d, d, 11), haar(d, dB, 12)
Z1 = 2.0 * latent @ R1
Z2 = 0.5 * Z1 @ R2
mAB, mBC, mAC = M.fit_rotation(latent, Z1), M.fit_rotation(Z1, Z2), M.fit_rotation(latent, Z2)
ch = M.compose(mAB, mBC)
check("chain A->B->C maps directions like direct A->C", M.map_direction(ch, v) @ M.map_direction(mAC, v) > 0.999)
check("chain scale is the product", abs(ch["s"] - mAC["s"]) < 1e-6)
rAB, rBC = M.fit_ridge(latent, Z1), M.fit_ridge(Z1, Z2)
check("ridge chain composes", M.heldout_cosine(M.compose(rAB, rBC), latent[500:], Z2[500:]) > 0.99)
idm = M.identity_distance(M.fit_rotation(X[:500], X[:500] + 0.01 * rng.standard_normal((500, d))))
check(f"identity distance of a near-identity fit ({idm['mean_diag']:.3f})", idm["mean_diag"] > 0.99)
check("identity distance of a random rotation is large", M.identity_distance({"R": Rr})["mean_diag"] < 0.5)

print("6. fewer anchors than dimensions (the 2026-12-07 bug)")
dw, nn = 120, 30                                    # like 1,000 anchors in 4,096 dims
Xs = rng.standard_normal((nn, dw)) * np.linspace(3, 0.5, dw)
vs = unit_rand = rng.standard_normal(dw); vs /= np.linalg.norm(vs)
plain = M.fit_rotation(Xs, Xs)
check(f"plain Procrustes onto itself is NOT the identity when n < d (mean diag {M.identity_distance(plain)['mean_diag']:.3f})",
      M.identity_distance(plain)["mean_diag"] < 0.5)
pri = M.fit_rotation(Xs, Xs, prior_identity=True)
check("with the identity prior, a model mapped onto itself is the identity", np.abs(pri["R"] - np.eye(dw)).max() < 1e-6)
check("... and a direction maps onto itself", M.map_direction(pri, vs) @ vs > 0.999999)
ids = M.identity_distance(pri, Xs)
check(f"span-restricted mean diagonal is 1 for it ({ids['mean_diag_span']:.4f}, {ids['span_dims']} dims)",
      ids["mean_diag_span"] > 0.9999 and ids["span_dims"] == nn - 1)
Rq = haar(dw, dw, 21)
far = M.fit_rotation(Xs, Xs @ Rq, prior_identity=True)
check(f"a real rotation is still seen on the anchor span ({M.identity_distance(far, Xs)['mean_diag_span']:.3f} < 0.5)",
      M.identity_distance(far, Xs)["mean_diag_span"] < 0.5)
Xsc = Xs - Xs.mean(0)
err = np.linalg.norm(Xsc @ far["R"] - Xsc @ Rq) / np.linalg.norm(Xsc)
check(f"... and maps the anchors as the true rotation does (relative error {err:.1e})", err < 1e-2)
print("all map tests passed")
