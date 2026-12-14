import numpy as np
import pandas as pd

from src.metrics import bedroc, bootstrap_ci, enrichment_factor, evaluate, paired_bootstrap_p
from scipy.stats import spearmanr


def zscore(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    sd = np.nanstd(a)
    return (a - np.nanmean(a)) / sd if sd > 1e-12 else np.zeros_like(a)


def boltz_composite(pic50, prob) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), 1e-5, 1.0 - 1e-5)
    return 0.5 * zscore(pic50) + 0.5 * zscore(np.log(p / (1.0 - p)))


def simulate_cascade(
    s1,
    s2,
    budget: float,
    policy: str = "top_k_fusion",
    s1_std=None,
    dist=None,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 0.5,
):
    n = len(s1)
    k = max(1, min(n, int(round(budget * n))))
    z1, z2 = zscore(s1), zscore(s2)

    if policy.startswith("ucb"):
        acq = z1 + beta * zscore(s1_std) + gamma * zscore(dist)
    else:
        acq = z1

    mask = np.zeros(n, dtype=bool)
    mask[np.argsort(-acq, kind="mergesort")[:k]] = True

    if k == n:
        return (alpha * z2 + (1 - alpha) * z1 if "fusion" in policy else z2), mask

    if policy == "top_k_rerank":
        shift = z1[~mask].max() - z2[mask].min() + 1.0
        out = z1.copy()
        out[mask] = z2[mask] + shift
        return out, mask

    if policy == "top_k_fusion":
        fused = alpha * z2[mask] + (1 - alpha) * z1[mask]
        shift = z1[~mask].max() - fused.min() + 1.0
        out = z1.copy()
        out[mask] = fused + shift
        return out, mask

    # UCB routing maps Stage-2 onto Stage-1 z-scale so false positives get demoted
    s2_mapped = z1[mask].mean() + max(0.5, z1[mask].std()) * zscore(s2[mask])
    out = z1.copy()
    out[mask] = alpha * s2_mapped + (1 - alpha) * z1[mask] if "fusion" in policy else s2_mapped
    return out, mask


def pareto_frontier(df: pd.DataFrame, cost_col: str, quality_col: str) -> pd.DataFrame:
    rows, best = [], -float("inf")
    for _, r in df.sort_values([cost_col, quality_col], ascending=[True, False]).iterrows():
        if r[quality_col] > best + 1e-12:
            rows.append(r)
            best = r[quality_col]
    return pd.DataFrame(rows).reset_index(drop=True)


def run_cascade_sweep(
    df: pd.DataFrame,
    s1_col: str,
    s2_col: str,
    t1_sec: float,
    t2_sec: float,
    budgets=(0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00),
    n_boot: int = 1000,
    seed: int = 42,
):
    y = df["pIC50"].to_numpy()
    s1 = df[s1_col].to_numpy()
    s2 = df[s2_col].to_numpy()
    s1_std = df["catboost_2d_std"].to_numpy()
    dist = 1.0 - df["max_train_sim_scaffold"].to_numpy()

    fn_ef10 = lambda yt, ys: enrichment_factor((yt >= 7.0).astype(int), ys, 0.10)
    fn_bedroc = lambda yt, ys: bedroc((yt >= 7.0).astype(int), ys, alpha=20.0)
    fn_rho = lambda yt, ys: float(spearmanr(yt, ys).statistic)

    rows = []
    cached = {}
    for policy in ("top_k_rerank", "top_k_fusion", "ucb_routed_fusion"):
        for b in budgets:
            scores, mask = simulate_cascade(s1, s2, b, policy=policy, s1_std=s1_std, dist=dist)
            cached[(policy, b)] = scores
            frac = mask.sum() / len(y)
            sec_1k = 1000.0 * (t1_sec + frac * t2_sec)
            speedup = t2_sec / (t1_sec + frac * t2_sec)

            m = evaluate(y, scores, regression=False)
            ef_lo, ef_hi = bootstrap_ci(y, scores, fn_ef10, n_boot=n_boot, seed=seed)
            bd_lo, bd_hi = bootstrap_ci(y, scores, fn_bedroc, n_boot=n_boot, seed=seed)
            rows.append(
                {
                    "policy": policy,
                    "budget": b,
                    "n_routed": int(mask.sum()),
                    "sec_per_1k": sec_1k,
                    "speedup": speedup,
                    "ef10_7_lo": ef_lo,
                    "ef10_7_hi": ef_hi,
                    "bedroc_7_lo": bd_lo,
                    "bedroc_7_hi": bd_hi,
                    **m,
                }
            )

    paired = {}
    pairs = [
        ("boltz_vs_catboost", s2, s1),
        ("topk_fusion_20_vs_catboost", cached[("top_k_fusion", 0.20)], s1),
        ("topk_fusion_20_vs_boltz", cached[("top_k_fusion", 0.20)], s2),
        ("ucb_20_vs_topk_20", cached[("ucb_routed_fusion", 0.20)], cached[("top_k_fusion", 0.20)]),
    ]
    for name, a, b_sc in pairs:
        paired[name] = {
            "spearman": paired_bootstrap_p(y, a, b_sc, fn_rho, n_boot=n_boot, seed=seed),
            "ef10_7": paired_bootstrap_p(y, a, b_sc, fn_ef10, n_boot=n_boot, seed=seed),
            "bedroc_7": paired_bootstrap_p(y, a, b_sc, fn_bedroc, n_boot=n_boot, seed=seed),
        }

    return pd.DataFrame(rows), paired


def find_activity_cliffs(df: pd.DataFrame, tanimoto_mat: np.ndarray, model_cols, min_sim=0.65, min_delta=1.5):
    y = df["pIC50"].to_numpy()
    rows = []
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if tanimoto_mat[i, j] < min_sim or abs(y[i] - y[j]) < min_delta:
                continue
            hi, lo = (i, j) if y[i] >= y[j] else (j, i)
            rec = {
                "mol_id_potent": df.iloc[hi]["mol_id"],
                "mol_id_weak": df.iloc[lo]["mol_id"],
                "smiles_potent": df.iloc[hi]["smiles"],
                "smiles_weak": df.iloc[lo]["smiles"],
                "tanimoto": round(float(tanimoto_mat[i, j]), 4),
                "pIC50_potent": round(float(y[hi]), 3),
                "pIC50_weak": round(float(y[lo]), 3),
                "delta_true": round(float(y[hi] - y[lo]), 3),
            }
            for col in model_cols:
                v_hi, v_lo = float(df.iloc[hi][col]), float(df.iloc[lo][col])
                rec[f"{col}_potent"] = round(v_hi, 3)
                rec[f"{col}_weak"] = round(v_lo, 3)
                rec[f"delta_{col}"] = round(v_hi - v_lo, 3)
            rows.append(rec)

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values(["delta_true", "tanimoto"], ascending=False).reset_index(drop=True)
    if "delta_catboost_2d" in out and "delta_boltz_pIC50" in out:
        out["rescue_margin"] = out["delta_boltz_pIC50"] - out["delta_catboost_2d"]
    return out


def diff_contacts(c_pot: dict, c_weak: dict, pocket_map: dict) -> dict:
    pm = {(r["resnum"], r["resname"]): r["min_dist"] for r in c_pot.get("residues", [])}
    wm = {(r["resnum"], r["resname"]): r["min_dist"] for r in c_weak.get("residues", [])}
    gained, lost, shifted = [], [], []
    for k in sorted(set(pm) | set(wm)):
        lbl = pocket_map.get(k[0], f"{k[1]}{k[0]}")
        if k in pm and k not in wm:
            gained.append({"residue": lbl, "dist": pm[k]})
        elif k in wm and k not in pm:
            lost.append({"residue": lbl, "dist": wm[k]})
        elif abs(wm[k] - pm[k]) >= 0.35:
            shifted.append({"residue": lbl, "potent_dist": pm[k], "weak_dist": wm[k]})
    return {"gained": gained, "lost": lost, "shifted": shifted}
