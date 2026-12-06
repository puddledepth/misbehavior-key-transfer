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
