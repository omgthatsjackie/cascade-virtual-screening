import math

import numpy as np
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr


def auroc(y_bin, y_score) -> float:
    yb = np.asarray(y_bin, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    n_pos = int(yb.sum())
    n_neg = len(yb) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(ys, method="average")
    return float((ranks[yb == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def enrichment_factor(y_bin, y_score, frac: float) -> float:
    """Tie-aware EF@frac."""
    yb = np.asarray(y_bin, dtype=float)
    ys = np.asarray(y_score, dtype=float)
    n = len(yb)
    n_pos = yb.sum()
    if n == 0 or n_pos == 0:
        return float("nan")

    k = max(1, int(math.floor(frac * n)))
    order = np.argsort(-ys, kind="mergesort")
    s, y = ys[order], yb[order]

    hits, rem, i = 0.0, k, 0
    while rem > 0 and i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        g_len = j - i
        g_hits = y[i:j].sum()
        if g_len <= rem:
            hits += g_hits
            rem -= g_len
        else:
            hits += g_hits * (rem / g_len)
            rem = 0
        i = j
    return float((hits / k) / (n_pos / n))


def bedroc(y_bin, y_score, alpha: float = 20.0) -> float:
    """BEDROC (Truchon & Bayly, JCIM 2007)."""
    yb = np.asarray(y_bin, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    n = len(yb)
    n_pos = int(yb.sum())
    if n == 0 or n_pos == 0 or n_pos == n:
        return float("nan")

    ranks = rankdata(-ys, method="average")
    ra = n_pos / n
    rie_num = np.exp(-alpha * ranks[yb == 1] / n).sum() / n_pos
    rie_den = (1.0 / n) * (1.0 - math.exp(-alpha)) / (math.exp(alpha / n) - 1.0)
    rie = rie_num / rie_den

    rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
    return float(np.clip((rie - rie_min) / (rie_max - rie_min), 0.0, 1.0))


def evaluate(y_true, y_score, potent_thr: float = 7.0, active_thr: float = 6.0, regression: bool = True) -> dict:
    yt = np.asarray(y_true, dtype=float)
    ys = np.asarray(y_score, dtype=float)
    out = {
        "spearman": float(spearmanr(yt, ys).statistic),
        "pearson": float(pearsonr(yt, ys).statistic),
        "kendall": float(kendalltau(yt, ys).statistic),
    }
    if regression:
        err = ys - yt
        out["rmse"] = float(np.sqrt(np.mean(err**2)))
        out["mae"] = float(np.mean(np.abs(err)))
        out["r2"] = float(1.0 - np.sum(err**2) / np.sum((yt - yt.mean()) ** 2))

    y7 = (yt >= potent_thr).astype(int)
    y6 = (yt >= active_thr).astype(int)
    out.update(
        {
            "auroc_7": auroc(y7, ys),
            "ef5_7": enrichment_factor(y7, ys, 0.05),
            "ef10_7": enrichment_factor(y7, ys, 0.10),
            "bedroc_7": bedroc(y7, ys, alpha=20.0),
            "auroc_6": auroc(y6, ys),
            "ef10_6": enrichment_factor(y6, ys, 0.10),
            "bedroc_6": bedroc(y6, ys, alpha=20.0),
        }
    )
    return out


def bootstrap_ci(y_true, y_score, fn, n_boot: int = 1000, seed: int = 42):
    yt, ys = np.asarray(y_true, float), np.asarray(y_score, float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), size=len(yt))
        v = fn(yt[idx], ys[idx])
        if np.isfinite(v):
            vals.append(v)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def paired_bootstrap_p(y_true, score_a, score_b, fn, n_boot: int = 1000, seed: int = 42) -> dict:
    yt = np.asarray(y_true, float)
    sa, sb = np.asarray(score_a, float), np.asarray(score_b, float)
    obs = float(fn(yt, sa) - fn(yt, sb))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), size=len(yt))
        va, vb = fn(yt[idx], sa[idx]), fn(yt[idx], sb[idx])
        if np.isfinite(va) and np.isfinite(vb):
            diffs.append(va - vb)
    arr = np.asarray(diffs)
    p = float(min(1.0, 2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0))))
    return {
        "diff": obs,
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "p_value": p,
    }
