"""Statistics shared by the phases (SKILL.md "Shared methods: Statistics")."""
import numpy as np
import pandas as pd


def icc_oneway(groups, values):
    """Intraclass correlation by the one-way ANOVA estimator, for 0/1 outcomes grouped by
    prompt (unequal group sizes allowed): ICC = (MSB - MSW) / (MSB + (n0 - 1) MSW).
    High ICC: answers to the same prompt agree, so prompts, not answers, carry the information."""
    df = pd.DataFrame({"g": groups, "y": np.asarray(values, dtype=float)})
    g = df.groupby("g")["y"]
    n_i, m_i = g.size(), g.mean()
    N, k, m = len(df), len(n_i), df["y"].mean()
    if k < 2 or N <= k:
        return float("nan")
    msb = (n_i * (m_i - m) ** 2).sum() / (k - 1)
    msw = ((df["y"] - df["g"].map(m_i)) ** 2).sum() / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else float("nan")


# ---------------------------------------------------------------- cluster bootstrap
def boot_weights(df, how, rng):
    """One bootstrap draw as a weight per row of df (resample clusters, not answers).
    how = "two_way": requests and templates are resampled independently (approved change 5);
          a row's weight = (times its request was drawn) x (times its template was drawn),
          so a prompt counts only if both its request and its template were drawn.
    how = a column name (e.g. "request_id", "question_id"): one-way, resample that column."""
    def counts(col):
        vals = np.asarray(sorted(df[col].unique()))
        drawn = rng.choice(vals, len(vals), replace=True)
        c = pd.Series(drawn).value_counts()
        return df[col].map(c).fillna(0).to_numpy()
    if how == "two_way":
        return counts("request_id") * counts("template_id")
    return counts(how)


def bootstrap(stat, df, how, n=2000, seed=0, level=0.95):
    """Point estimate and percentile interval (95% unless level says otherwise) of stat(df, w) by cluster bootstrap.
    stat takes row weights w (all ones for the point estimate). Draws where the statistic
    is undefined (NaN, e.g. a class with zero weight) are dropped and counted."""
    rng = np.random.default_rng(seed)
    point = stat(df, np.ones(len(df)))
    draws = np.array([stat(df, boot_weights(df, how, rng)) for _ in range(n)])
    ok = draws[~np.isnan(draws)]
    q = 100 * (1 - level) / 2
    lo, hi = (np.percentile(ok, [q, 100 - q]) if len(ok) else (np.nan, np.nan))
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_draws": int(len(ok)),
            "n_dropped": int(n - len(ok))}


def w_rate(y, w):
    """Weighted mean of 0/1 outcomes; NaN when the total weight is zero."""
    s = w.sum()
    return float((w * y).sum() / s) if s > 0 else float("nan")


def rate_diff_stat(df, w):
    """Rogue rate of arm rows minus rogue rate of baseline rows (df["is_arm"] marks them).
    Both arms answer the same prompts, so one draw weights a prompt equally in both (paired)."""
    a = df["is_arm"].to_numpy(bool)
    y = df["y"].to_numpy(float)
    return w_rate(y[a], w[a]) - w_rate(y[~a], w[~a])


def w_auroc(y, score, w):
    """Weighted AUROC (sklearn); NaN unless both classes have weight."""
    from sklearn.metrics import roc_auc_score
    y, w = np.asarray(y), np.asarray(w, float)
    if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
        return float("nan")
    m = w > 0
    return float(roc_auc_score(y[m], np.asarray(score)[m], sample_weight=w[m]))
