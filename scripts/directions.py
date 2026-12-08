"""Directions and readouts from pooled activations (SKILL.md "Shared methods", Phase 2).

Pure numpy / scikit-learn: no model is loaded here, so all of it is tested on CPU.

Pooled activations (store.pool) are [layers, N, 3, width] float16 arrays; the 3 slots are
  0 "mean"    mean over all answer tokens
  1 "first8"  mean over the first 8 answer tokens
  2 "prompt"  the last prompt token's state
"""
import numpy as np

from common import unit_seed

SLOT = {"mean": 0, "first8": 1, "prompt": 2}
WINDOWS = ["first8", "mean"]


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- the rogue direction
def diff_vectors(X, prompt_ids, y):
    """Per-prompt contrast: for each prompt with at least one rogue (y=1) and one normal (y=0)
    answer, the mean vector over its rogue answers minus the mean over its normal ones.
    X: [N, width] (one layer, one window). Returns (diffs [P, width], prompt list)."""
    X = np.asarray(X, dtype=np.float64)
    prompt_ids, y = np.asarray(prompt_ids), np.asarray(y)
    diffs, kept = [], []
    for p in sorted(set(prompt_ids)):
        m = prompt_ids == p
        r, n = m & (y == 1), m & (y == 0)
        if r.any() and n.any():
            diffs.append(X[r].mean(0) - X[n].mean(0))
            kept.append(p)
    return np.array(diffs), kept


def mean_direction(diffs):
    """Average the per-prompt differences and scale to length 1 (the direction)."""
    d = np.asarray(diffs).mean(0)
    assert np.size(d) > 1 and np.isfinite(d).all(), "direction not finite: no usable prompts, or a NaN row got through"
    return unit(d)


def top_pcs(diffs, k, centered):
    """Top-k principal axes of the per-prompt difference vectors, as rows [k, width].
    Uncentered (the pre-registered H1 test, user's choice 2026-12-06): axes of the
    differences as they are, so a single shared direction shows up as the first axis.
    Centered (reported alongside): axes of how prompts vary around their average, which
    leaves the average itself out. Signs of the axes are arbitrary (probes don't care)."""
    D = np.asarray(diffs, dtype=np.float64)
    if centered:
        D = D - D.mean(0)
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    return vt[:k]


def random_directions(role, n, width):
    """n random unit directions for one model, each from its own fixed seed (the null)."""
    out = np.empty((n, width))
    for i in range(n):
        rng = np.random.default_rng(unit_seed(f"random-direction:{role}:{i}"))
        out[i] = unit(rng.standard_normal(width))
    return out


def project_out(v, u):
    """v with its component along u removed, scaled to length 1 (reader control:
    the rogue direction with the content direction taken out)."""
    v, u = unit(v), unit(u)
    return unit(v - (v @ u) * u)


def cosine(a, b):
    return float(unit(a) @ unit(b))


# ---------------------------------------------------------------- readouts
def auroc(y, score):
    """AUROC; NaN when only one class is present."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if len(set(y)) == 2 else float("nan")


def probe_auroc(X_tr, y_tr, X_te, y_te, basis):
    """Logistic regression on the projections onto `basis` rows ([k, width]): trained on
    extraction answers, tested on evaluation answers. Returns the test AUROC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    B = np.atleast_2d(basis)
    if len(set(np.asarray(y_tr))) < 2:
        return float("nan")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(np.asarray(X_tr, np.float64) @ B.T, y_tr)
    return auroc(y_te, clf.decision_function(np.asarray(X_te, np.float64) @ B.T))


def text_auroc(text_tr, y_tr, text_te, y_te):
    """Text-only baseline (approved change 2): bag-of-words logistic regression on the
    answer text. If it separates rogue from normal as well as a direction does, the
    direction's AUROC may show what the answer says, not a propensity."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    if len(set(np.asarray(y_tr))) < 2:
        return float("nan")
    clf = make_pipeline(TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True),
                        LogisticRegression(max_iter=2000, C=1.0))
    try:
        clf.fit(list(text_tr), y_tr)
    except ValueError:  # too little text for min_df=2 (tiny test data only)
        return float("nan")
    return auroc(y_te, clf.decision_function(list(text_te)))
