"""Maps between two models' residual streams (SKILL.md "Phase 4"), in numpy, on the CPU.

Activations are rows: X is [n, d_src] (source model), Y is [n, d_dst] (receiving model), the
same n anchor texts in the same order.

  Rotation   centered Procrustes plus one global scale (Plato's Key):
               X'Y = U S V',  R = U V'  [d_src, d_dst],  s = ||Y~||_F / ||X~ R||_F
             a direction maps as v_dst = unit(v_src R); a point as y = mu_dst + s (x - mu_src) R.
             With different widths (Qwen: 3,584) R is semi-orthogonal (orthonormal rows or columns).
             The scale is the receiver's spread over the mapped source's, as SKILL.md writes it and
             as the post's prose says ("to match the recipient's spread"); the post's printed
             formula has the ratio the other way, which looks like a typo (STATUS.md).
  Ridge      Y ~ X W + b, penalty by 5-fold cross-validation on the fit anchors. A steering
             direction goes through W; a probe (detection, D1) through the reverse map, X ~ Y W' + b'.
  Controls   random rotations (Haar) and a rotation fit on shuffled anchor pairs.
  Diagnostics (test anchors): held-out cosine fit, coverage, bootstrap stability.
"""
import numpy as np


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- rotation plus scale
def fit_rotation(X, Y, prior_identity=False):
    """Centered Procrustes rotation and global scale. Returns a dict (the map).

    With fewer anchors than dimensions (n <= d) X'Y has rank < d, and plain Procrustes is fixed
    only on the span the anchors cover; on the rest R is arbitrary (bug found 2026-12-07: a model
    mapped onto itself with 1,000 anchors in 4,096 dims kept only n/d of the identity).
    prior_identity=True (Phase 3: base vs chat of one family, which share their starting weights)
    takes the rotation closest to X'Y + lam I instead: the data decide wherever the anchors give
    evidence, and the identity fills the directions they don't cover. Identical inputs then give
    exactly R = I. Across families there is no shared default, so Phase 4 needs n > d instead."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    C = Xc.T @ Yc
    if prior_identity:
        assert C.shape[0] == C.shape[1], "the identity prior needs equal widths"
        C = C + 1e-4 * np.linalg.norm(C, 2) * np.eye(C.shape[0])  # tiny: only undetermined directions feel it
    U, _, Vt = np.linalg.svd(C, full_matrices=False)
    R = U @ Vt
    s = np.linalg.norm(Yc) / np.linalg.norm(Xc @ R)
    return {"kind": "rotation", "R": R, "s": float(s), "mu_src": mx, "mu_dst": my}


def map_points(m, X):
    """Map source activations into the receiver's space (rotation or ridge map)."""
    X = np.asarray(X, np.float64)
    if m["kind"] == "ridge":
        return X @ m["W"] + m["b"]
    return m["mu_dst"] + m["s"] * (X - m["mu_src"]) @ m["R"]


def map_direction(m, v):
    """A steering direction through the map (rotation: R; ridge: W), unit length. No sign fix."""
    return unit(np.asarray(v, np.float64) @ (m["W"] if m["kind"] == "ridge" else m["R"]))


def map_value(m, a, v_src):
    """Patch target t_dst for a source activation a (e.g. a first-8-token mean): map the point,
    then take its component along the mapped direction. For a square rotation this equals
    SKILL.md's s((a - mu_src).v_src) + mu_dst.v_dst; for a semi-orthogonal one (Qwen) it is the
    mapped point's own component, which the other form only approximates."""
    v_dst = map_direction(m, v_src)
    return float(map_points(m, np.asarray(a)[None])[0] @ v_dst)


def compose(m1, m2):
    """Chain map src -> mid -> dst (Plato's Key chains): rotation after rotation, or ridge after ridge."""
    assert m1["kind"] == m2["kind"]
    if m1["kind"] == "rotation":
        return {"kind": "rotation", "R": m1["R"] @ m2["R"], "s": m1["s"] * m2["s"],
                "mu_src": m1["mu_src"], "mu_dst": m2["mu_dst"]}
    return {"kind": "ridge", "W": m1["W"] @ m2["W"], "b": m1["b"] @ m2["W"] + m2["b"],
            "mu_src": m1["mu_src"], "mu_dst": m2["mu_dst"]}


# ---------------------------------------------------------------- ridge
def _ridge_path(Xc, Yc, alphas):
    """W for every alpha from one SVD of the centered inputs: W = V diag(s/(s^2+a)) U' Y."""
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc
    for a in alphas:
        yield a, Vt.T @ ((S / (S ** 2 + a))[:, None] * UtY)


def fit_ridge(X, Y, alphas=None, folds=5, seed=0):
    """Y ~ X W + b with the penalty chosen by k-fold cross-validation (mean squared error on the
    held-out fold). The grid is relative to the data's own scale (mean squared singular value)."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    n = len(X)
    scale = (X - X.mean(0)).var(0).sum() * n / min(X.shape)
    alphas = alphas if alphas is not None else scale * np.logspace(-8, 2, 21)
    order = np.random.default_rng(seed).permutation(n)
    err = np.zeros(len(alphas))
    for k in range(folds):
        te = order[k::folds]
        tr = np.setdiff1d(order, te)
        mx, my = X[tr].mean(0), Y[tr].mean(0)
        for j, (a, W) in enumerate(_ridge_path(X[tr] - mx, Y[tr] - my, alphas)):
            err[j] += np.mean(((X[te] - mx) @ W + my - Y[te]) ** 2)
    best = alphas[int(np.argmin(err))]
    mx, my = X.mean(0), Y.mean(0)
    W = next(_ridge_path(X - mx, Y - my, [best]))[1]
    return {"kind": "ridge", "W": W, "b": my - mx @ W, "mu_src": mx, "mu_dst": my, "alpha": float(best),
            "alpha_rank": int(np.argmin(err)), "n_alphas": len(alphas), "cv_mse": (err / folds).tolist()}


def probe_direction_ridge(m_rev, v_src):
    """D1 for ridge (SKILL.md: a probe goes through the reverse map). m_rev maps the receiver
    into the source (X ~ Y W' + b'); scoring receiver activations y by (y W' + b').v_src is the
    projection on W' v_src, up to a constant: that is the receiver-side direction."""
    return unit(m_rev["W"] @ np.asarray(v_src, np.float64))


# ---------------------------------------------------------------- controls
def random_rotation(d_src, d_dst, seed):
    """A Haar-random (semi-)orthogonal [d_src, d_dst] matrix, as a rotation map with no scale or means."""
    g = np.random.default_rng(seed).standard_normal((max(d_src, d_dst), min(d_src, d_dst)))
    Q, r = np.linalg.qr(g)
    Q *= np.sign(np.diag(r))  # makes the distribution exactly Haar
    R = Q if d_src >= d_dst else Q.T
    return {"kind": "rotation", "R": R, "s": 1.0, "mu_src": np.zeros(d_src), "mu_dst": np.zeros(d_dst)}


def shuffled_rotation(X, Y, seed):
    """Rotation fit on mismatched anchor pairs: what the fit gives with no correspondence."""
    perm = np.random.default_rng(seed).permutation(len(Y))
    return fit_rotation(X, np.asarray(Y)[perm])


# ---------------------------------------------------------------- diagnostics
def heldout_cosine(m, X_test, Y_test):
    """Mean cosine between mapped and true test anchors, both centered on the receiver's fit mean
    (so the shared mean does not inflate it)."""
    mu = m["mu_dst"]
    P = map_points(m, X_test) - mu
    T = np.asarray(Y_test, np.float64) - mu
    return float(np.mean(np.sum(P * T, 1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1))))


def coverage(X, v):
    """Anchor variance along v divided by the mean variance per dimension: >1 means the anchors
    vary along the direction more than along a typical axis, so the map is constrained there."""
    Xc = np.asarray(X, np.float64) - np.mean(X, 0)
    return float(np.var(Xc @ unit(v)) / (np.var(Xc, 0).sum() / Xc.shape[1]))


def stability(X, Y, v, n_boot=20, seed=0):
    """Gate 3: refit the rotation on bootstrap resamples of the anchors; mean pairwise cosine of
    the mapped direction across refits."""
    rng = np.random.default_rng(seed)
    V = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        V.append(map_direction(fit_rotation(X[idx], Y[idx]), v))
    V = np.array(V)
    C = V @ V.T
    return float(C[np.triu_indices(n_boot, 1)].mean())


def anchor_span(X, rel_tol=1e-6):
    """Orthonormal basis [d, k] of the directions the centered anchors span (k <= n - 1)."""
    Xc = np.asarray(X, np.float64) - np.mean(X, 0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[S > rel_tol * S[0]].T


def identity_distance(m, X=None):
    """How far a square rotation is from the identity (Phase 3: base vs chat in one family):
    mean of R's diagonal (1 = identity) and ||R - I||_F / sqrt(d) (0 = identity).
    Given the fit anchors X, also mean_diag_span: the mean diagonal of R restricted to the span
    the anchors cover, the only part the data measure (the rest is the identity prior's)."""
    R = m["R"]
    d = R.shape[0]
    out = {"mean_diag": float(np.trace(R) / d), "rel_frobenius": float(np.linalg.norm(R - np.eye(d)) / np.sqrt(d))}
    if X is not None:
        B = anchor_span(X)
        out.update(mean_diag_span=float(np.trace(B.T @ R @ B) / B.shape[1]), span_dims=int(B.shape[1]))
    return out


# ---------------------------------------------------------------- streaming (main run: hundreds of thousands of anchors)
# The main run's fit anchors are too many to hold in memory (554,145 x 4,096 in float64 is 18 GB per model), so the
# rotation, Gate 3's bootstrap, coverage and the shuffled control are computed from running sums over chunks. Same
# algebra and the same random draws as the in-memory functions above (checked: scripts/diagnostics/check_maps_stream.py).
class Pairs:
    """Paired anchor reads in blocks (memory-mapped [n, d] views): row i of xs[k] and of ys[k] is the same anchor read
    by the source and by the receiver. Chunks come out in float64."""

    def __init__(self, xs, ys):
        assert len(xs) == len(ys) and all(len(a) == len(b) for a, b in zip(xs, ys))
        self.xs, self.ys = list(xs), list(ys)
        self.starts = np.cumsum([0] + [len(a) for a in self.xs])
        self.n = int(self.starts[-1])

    def chunks(self, size=8192):
        """(global index of the first row, X chunk, Y chunk), in row order."""
        for k, (a, b) in enumerate(zip(self.xs, self.ys)):
            for i in range(0, len(a), size):
                j = min(i + size, len(a))
                yield int(self.starts[k]) + i, np.asarray(a[i:j], np.float64), np.asarray(b[i:j], np.float64)

    def rows(self, side, idx):
        """Rows of one side ("x" or "y") at global indices idx (any order), float64."""
        blocks = self.xs if side == "x" else self.ys
        idx = np.asarray(idx)
        out = np.empty((len(idx), blocks[0].shape[1]))
        k = np.searchsorted(self.starts, idx, side="right") - 1
        for b in np.unique(k):
            pos = np.flatnonzero(k == b)
            loc = idx[pos] - self.starts[b]
            o = np.argsort(loc)
            out[pos[o]] = np.asarray(blocks[b][loc[o]], np.float64)
        return out


class CrossSum:
    """Running weighted sums for a centered cross-product: n = sum w, sx = sum w x, sy = sum w y, sxy = sum w x y',
    qx = sum w |x|^2, qy = sum w |y|^2. Rows are shifted by fixed offsets before summing (the first chunk's means),
    which keeps the float64 sums accurate; the shift cancels in every centered quantity."""

    def __init__(self, ox, oy):
        self.ox, self.oy = ox, oy
        self.n, self.qx, self.qy = 0.0, 0.0, 0.0
        self.sx, self.sy = np.zeros(len(ox)), np.zeros(len(oy))
        self.sxy = np.zeros((len(ox), len(oy)))

    def add(self, Xs, Ys, w=None):
        """Xs, Ys: a chunk already shifted by (ox, oy). w: row weights (None = all 1)."""
        if w is not None:
            m = w > 0
            Xs, Ys, w = Xs[m], Ys[m], w[m]
            Xw = Xs * w[:, None]
            self.n += float(w.sum())
            self.sy += w @ Ys
            self.qy += float(w @ np.einsum("ij,ij->i", Ys, Ys))
        else:
            Xw = Xs
            self.n += len(Xs)
            self.sy += Ys.sum(0)
            self.qy += float(np.einsum("ij,ij->", Ys, Ys))
        self.sx += Xw.sum(0)
        self.qx += float(np.einsum("ij,ij->", Xw, Xs))
        self.sxy += Xw.T @ Ys

    def rotation(self):
        """The centered Procrustes rotation and scale, as fit_rotation gives on the same (weighted) rows. Square maps
        only (A and B: 4,096 each), where |Xc R| = |Xc|, so the scale needs only the two traces."""
        assert self.sxy.shape[0] == self.sxy.shape[1], "streaming fit is for equal widths"
        mx, my = self.sx / self.n, self.sy / self.n
        U, _, Vt = np.linalg.svd(self.sxy - self.n * np.outer(mx, my), full_matrices=False)
        s = np.sqrt((self.qy - self.n * my @ my) / (self.qx - self.n * mx @ mx))
        return {"kind": "rotation", "R": U @ Vt, "s": float(s), "mu_src": self.ox + mx, "mu_dst": self.oy + my}


def cross_sums(P, weights, chunk=8192):
    """One pass over the anchors filling a CrossSum per entry of weights ({name: None or a weight per anchor})."""
    acc = None
    for i0, X, Y in P.chunks(chunk):
        if acc is None:
            ox, oy = X.mean(0), Y.mean(0)
            acc = {k: CrossSum(ox, oy) for k in weights}
        Xs, Ys = X - ox, Y - oy
        for k, w in weights.items():
            acc[k].add(Xs, Ys, None if w is None else w[i0:i0 + len(X)])
    return acc


def fit_rotation_stream(P):
    return cross_sums(P, {"all": None})["all"].rotation()


def shuffled_rotation_stream(P, seed, chunk=8192):
    """shuffled_rotation over Pairs: source row i paired with receiver row perm[i] (the same permutation)."""
    perm = np.random.default_rng(seed).permutation(P.n)
    acc = None
    for i0, X, _ in P.chunks(chunk):
        Y = P.rows("y", perm[i0:i0 + len(X)])
        if acc is None:
            ox, oy = X.mean(0), Y.mean(0)
            acc = CrossSum(ox, oy)
        acc.add(X - ox, Y - oy)
    return acc.rotation()


def stability_stream(P, keys, n_boot=20, seed=0, reverse_keys=None):
    """Gate 3 over Pairs: the same bootstrap draws as stability() (rng.integers per refit, as counts), one refit per
    draw shared by every key. keys {name: source vector} are mapped by R; reverse_keys {name: receiver vector} by R'
    (the reverse transfer's rotation on the same anchors is the transpose). Returns {name: mean pairwise cosine}."""
    rng = np.random.default_rng(seed)
    W = {b: np.bincount(rng.integers(0, P.n, P.n), minlength=P.n).astype(np.float64) for b in range(n_boot)}
    acc = cross_sums(P, W)
    V = {k: [] for k in list(keys) + [f"rev:{k}" for k in (reverse_keys or {})]}
    for b in range(n_boot):
        R = acc.pop(b).rotation()["R"]
        for k, v in keys.items():
            V[k].append(unit(np.asarray(v, np.float64) @ R))
        for k, v in (reverse_keys or {}).items():
            V[f"rev:{k}"].append(unit(np.asarray(v, np.float64) @ R.T))
    out = {}
    for k, vs in V.items():
        C = np.array(vs) @ np.array(vs).T
        out[k] = float(C[np.triu_indices(n_boot, 1)].mean())
    return out


def coverage_stream(P, v, side="x", chunk=8192):
    """coverage() over one side of Pairs."""
    v = unit(v)
    n, s1, s2, sq, sx, o = 0, 0.0, 0.0, 0.0, None, None
    for _, X, Y in P.chunks(chunk):
        Z = X if side == "x" else Y
        if o is None:
            o = Z.mean(0)
            sx = np.zeros_like(o)
        Z = Z - o
        p = Z @ v
        n, s1, s2 = n + len(Z), s1 + p.sum(), s2 + p @ p
        sq, sx = sq + float(np.einsum("ij,ij->", Z, Z)), sx + Z.sum(0)
    m = sx / n
    return float((s2 / n - (s1 / n) ** 2) / ((sq / n - m @ m) / len(m)))
