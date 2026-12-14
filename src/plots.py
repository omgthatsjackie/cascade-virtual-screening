from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.cascade import pareto_frontier

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

COLORS = {
    "ridge_2d": "#7F8C8D",
    "catboost_2d": "#0072B2",
    "gine_gnn_2d": "#56B4E9",
    "chemberta_2d": "#CC79A7",
    "boltz_pIC50": "#D55E00",
    "boltz_composite": "#A04000",
    "top_k_rerank": "#E69F00",
    "top_k_fusion": "#009E73",
    "ucb_routed_fusion": "#8E44AD",
}

COVALENT_PATTERNS = (
    "C(=O)CCl",
    "O=C(CCl)",
    "S(=O)(=O)OCC(=O)N",
    "C(=O)COS(=O)(=O)",
    "C#CC(=O)",
    "O=C(C#C)",
    "C=CC(=O)N",
    "O=C(C=C)",
    "C=C(CN",
    "C#N",
    "N#C",
)


def is_covalent_warhead(smiles: str) -> bool:
    return any(p in smiles for p in COVALENT_PATTERNS)


def plot_pareto(baselines: pd.DataFrame, sweep: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1))
    policies = [
        ("top_k_rerank", "Top-k rerank", "o", "-"),
        ("top_k_fusion", "Top-k fusion", "s", "-"),
        ("ucb_routed_fusion", "UCB-routed fusion", "^", "--"),
    ]
    markers = {
        "ridge_2d": ("Ridge 2D", "P"),
        "catboost_2d": ("CatBoost 2D", "D"),
        "gine_gnn_2d": ("GINE-GNN", "v"),
        "chemberta_2d": ("ChemBERTa", "X"),
        "boltz_pIC50": ("Boltz-2 pIC50", "*"),
        "boltz_composite": ("Boltz-2 composite", "*"),
    }

    for ax, metric, ylabel, title in (
        (axes[0], "ef10_7", "EF@10% (pIC50 >= 7.0)", "(a) Hit enrichment"),
        (axes[1], "bedroc_7", "BEDROC (alpha=20, pIC50 >= 7.0)", "(b) Early recognition"),
    ):
        for pol, lbl, mk, ls in policies:
            sub = sweep[sweep["policy"] == pol].sort_values("sec_per_1k")
            x = sub["sec_per_1k"].to_numpy() / 60.0
            y = sub[metric].to_numpy()
            ax.plot(x, y, linestyle=ls, marker=mk, color=COLORS[pol], lw=2, label=lbl)
            ax.fill_between(x, sub[f"{metric}_lo"], sub[f"{metric}_hi"], color=COLORS[pol], alpha=0.11)

            if pol == "ucb_routed_fusion":
                r = sub[np.isclose(sub["budget"], 0.15)]
                if not r.empty:
                    ax.annotate(
                        f"15% ({r['speedup'].iloc[0]:.1f}x)",
                        (r["sec_per_1k"].iloc[0] / 60.0, r[metric].iloc[0]),
                        xytext=(-24, 14),
                        textcoords="offset points",
                        fontsize=8.5,
                        fontweight="bold",
                        color=COLORS[pol],
                        arrowprops={"arrowstyle": "-", "color": COLORS[pol], "lw": 0.9},
                    )
            if pol == "top_k_fusion":
                r = sub[np.isclose(sub["budget"], 0.20)]
                if not r.empty:
                    ax.annotate(
                        f"20% ({r['speedup'].iloc[0]:.1f}x)",
                        (r["sec_per_1k"].iloc[0] / 60.0, r[metric].iloc[0]),
                        xytext=(10, -18),
                        textcoords="offset points",
                        fontsize=8.5,
                        color=COLORS[pol],
                        arrowprops={"arrowstyle": "-", "color": COLORS[pol], "lw": 0.8},
                    )

        for _, r in baselines.iterrows():
            m = r["model"]
            if m not in markers:
                continue
            lbl, mk = markers[m]
            ax.scatter(
                r["sec_per_1k"] / 60.0,
                r[metric],
                marker=mk,
                s=170 if mk == "*" else 75,
                color=COLORS[m],
                edgecolor="black",
                lw=0.7,
                zorder=5,
                label=lbl,
            )

        both = pd.concat([baselines[["sec_per_1k", metric]], sweep[["sec_per_1k", metric]]])
        pf = pareto_frontier(both, "sec_per_1k", metric)
        ax.plot(pf["sec_per_1k"] / 60.0, pf[metric], ":", color="black", lw=1.3, label="Pareto frontier")

        ax.set_xscale("log")
        ax.set_xlabel("Time per 1,000 ligands (min, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", ls="--", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.suptitle("Accuracy-Latency Pareto Frontier (Bemis-Murcko Scaffold Split)", y=0.98)
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_splits(split_df: pd.DataFrame, out_path: Path):
    splits = ["random", "temporal", "scaffold"]
    models = [m for m in ("ridge_2d", "catboost_2d", "gine_gnn_2d", "chemberta_2d") if m in split_df["model"].unique()]
    nice = {"ridge_2d": "Ridge 2D", "catboost_2d": "CatBoost 2D", "gine_gnn_2d": "GINE-GNN", "chemberta_2d": "ChemBERTa"}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
    x = np.arange(len(splits))
    w = 0.75 / len(models)

    for ax, col, ylabel, ylim in (
        (axes[0], "spearman", "Spearman rho", (0.0, 1.02)),
        (axes[1], "rmse", "RMSE (pIC50)", (0.0, 1.15)),
    ):
        for i, m in enumerate(models):
            vals = [split_df.loc[(split_df["model"] == m) & (split_df["split"] == s), col].iloc[0] for s in splits]
            bars = ax.bar(
                x + (i - (len(models) - 1) / 2) * w,
                vals,
                width=w * 0.9,
                color=COLORS[m],
                label=nice[m],
                edgecolor="black",
                lw=0.5,
            )
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Random", "Temporal", "Scaffold"])
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", ls="--", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("2D Model Generalization Across Splits", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_2d_vs_3d(df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7))
    tmp = df.copy()
    tmp["covalent"] = tmp["smiles"].map(is_covalent_warhead)
    y = tmp["pIC50"].to_numpy()

    sc = axes[0].scatter(
        y,
        tmp["catboost_2d"],
        c=tmp["max_train_sim_scaffold"],
        cmap="viridis",
        s=34,
        alpha=0.85,
        edgecolor="k",
        lw=0.3,
    )
    axes[0].plot([3.8, 9.2], [3.8, 9.2], "k--", alpha=0.5)
    axes[0].set(xlabel="Experimental pIC50", ylabel="CatBoost 2D pIC50", title="(a) CatBoost 2D")
    fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.04, label="Max train Tanimoto")

    # Panel (b): separate non-covalent resolved/racemate vs covalent warheads
    nc = tmp[~tmp["covalent"]]
    cov = tmp[tmp["covalent"]]
    for st, col, lbl in (("resolved", "#009E73", "Non-cov resolved"), ("racemate", "#E69F00", "Non-cov racemate")):
        sub = nc[nc["stereo_status"] == st]
        if not sub.empty:
            axes[1].scatter(
                sub["pIC50"],
                sub["boltz_pIC50"],
                color=col,
                s=34,
                alpha=0.85,
                edgecolor="k",
                lw=0.3,
                label=f"{lbl} (n={len(sub)})",
            )
    if not cov.empty:
        axes[1].scatter(
            cov["pIC50"],
            cov["boltz_pIC50"],
            marker="X",
            color="#C0392B",
            s=58,
            alpha=0.95,
            edgecolor="k",
            lw=0.4,
            zorder=5,
            label=f"Covalent warhead (n={len(cov)})",
        )
    axes[1].plot([3.8, 9.2], [3.8, 9.2], "k--", alpha=0.5)
    axes[1].set(xlabel="Experimental pIC50", ylabel="Boltz-2 pIC50", title="(b) Boltz-2 by warhead & chirality")
    axes[1].legend(loc="upper left", fontsize=8)

    # Panel (c): Spearman rho across chemical/chirality strata
    strata = [
        ("All\n(n=191)", np.ones(len(tmp), dtype=bool)),
        ("Non-cov\n(n=167)", ~tmp["covalent"].to_numpy()),
        ("Non-cov\nresolved\n(n=87)", (~tmp["covalent"].to_numpy()) & (tmp["stereo_status"].to_numpy() == "resolved")),
        ("Non-cov\nracemate\n(n=77)", (~tmp["covalent"].to_numpy()) & (tmp["stereo_status"].to_numpy() == "racemate")),
        ("Covalent\n(n=24)", tmp["covalent"].to_numpy()),
    ]
    labels, r2, r3 = [], [], []
    for lbl, mask in strata:
        g = tmp[mask]
        if len(g) < 5:
            continue
        labels.append(lbl)
        r2.append(float(spearmanr(g["pIC50"], g["catboost_2d"]).statistic))
        r3.append(float(spearmanr(g["pIC50"], g["boltz_pIC50"]).statistic))

    xb = np.arange(len(labels))
    b2 = axes[2].bar(xb - 0.18, r2, width=0.35, color=COLORS["catboost_2d"], label="CatBoost 2D", edgecolor="k", lw=0.5)
    b3 = axes[2].bar(xb + 0.18, r3, width=0.35, color=COLORS["boltz_pIC50"], label="Boltz-2 3D", edgecolor="k", lw=0.5)
    axes[2].axhline(0.0, color="black", lw=0.8)
    for bar, v in list(zip(b2, r2)) + list(zip(b3, r3)):
        va = "bottom" if v >= 0 else "top"
        dy = 0.02 if v >= 0 else -0.025
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:.2f}", ha="center", va=va, fontsize=8)
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_ylim(-0.32, 1.0)
    axes[2].set(ylabel="Spearman rho", title="(c) Stratified ranking accuracy")
    axes[2].legend(loc="upper right", fontsize=8.5)

    for ax in axes:
        ax.grid(True, ls="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cliffs(cliffs: pd.DataFrame, model_cols, out_path: Path):
    if cliffs.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))

    accs = [float((cliffs[f"delta_{c}"] > 0).mean() * 100) for c in model_cols]
    yp = np.arange(len(model_cols))
    bars = axes[0].barh(yp, accs, color=[COLORS.get(c, "#4C72B0") for c in model_cols], edgecolor="k", lw=0.5)
    axes[0].axvline(50, color="gray", ls="--", lw=1)
    for b, v in zip(bars, accs):
        axes[0].text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(model_cols)
    axes[0].invert_yaxis()
    axes[0].set(xlim=(0, 108), xlabel="Direction accuracy (%)", title=f"(a) Cliff accuracy (n={len(cliffs)})")

    sc = axes[1].scatter(cliffs["delta_catboost_2d"], cliffs["delta_boltz_pIC50"], c=cliffs["delta_true"], cmap="plasma", s=50, edgecolor="k", lw=0.4)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].axvline(0, color="k", lw=0.8)
    fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04, label="True delta pIC50")
    axes[1].set(xlabel="CatBoost 2D delta pIC50", ylabel="Boltz-2 3D delta pIC50", title="(b) Predicted jumps")

    for ax in axes:
        ax.grid(True, ls="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cliff_structures(cliffs: pd.DataFrame, out_path: Path, top_n: int = 3):
    if cliffs.empty:
        return
    from rdkit import Chem
    from rdkit.Chem import Draw

    sub = cliffs.sort_values("rescue_margin", ascending=False).head(top_n)
    mols, legends = [], []
    for _, r in sub.iterrows():
        mols.extend([Chem.MolFromSmiles(r["smiles_potent"]), Chem.MolFromSmiles(r["smiles_weak"])])
        legends.append(f"{r['mol_id_potent']} (Tan={r['tanimoto']:.2f})\nTrue={r['pIC50_potent']:.2f} | 2D={r['catboost_2d_potent']:.2f} | 3D={r['boltz_pIC50_potent']:.2f}")
        legends.append(f"{r['mol_id_weak']} (dTrue={r['delta_true']:.2f})\nTrue={r['pIC50_weak']:.2f} | 2D={r['catboost_2d_weak']:.2f} | 3D={r['boltz_pIC50_weak']:.2f}")
    Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(420, 290), legends=legends).save(str(out_path))


def plot_ablation(abl_df: pd.DataFrame, fast_sec: float, std_sec: float, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sc = axes[0].scatter(abl_df["std_pIC50"], abl_df["fast_pIC50"], c=abl_df["pIC50"], cmap="viridis", s=48, edgecolor="k", lw=0.4)
    lo = min(abl_df["std_pIC50"].min(), abl_df["fast_pIC50"].min()) - 0.3
    hi = max(abl_df["std_pIC50"].max(), abl_df["fast_pIC50"].max()) + 0.3
    axes[0].plot([lo, hi], [lo, hi], "k--", alpha=0.5)
    rho_agree = float(spearmanr(abl_df["std_pIC50"], abl_df["fast_pIC50"]).statistic)
    mae = float(np.mean(np.abs(abl_df["std_pIC50"] - abl_df["fast_pIC50"])))
    axes[0].set(xlabel="Boltz-2 standard pIC50", ylabel="Boltz-2 fast pIC50", title=f"(a) Agreement (rho={rho_agree:.3f}, MAE={mae:.2f})")
    fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.04, label="True pIC50")

    r_fast = float(spearmanr(abl_df["pIC50"], abl_df["fast_pIC50"]).statistic)
    r_std = float(spearmanr(abl_df["pIC50"], abl_df["std_pIC50"]).statistic)
    bars = axes[1].bar([0, 1], [fast_sec, std_sec], width=0.5, color=[COLORS["top_k_fusion"], COLORS["boltz_pIC50"]], edgecolor="k", lw=0.5)
    for b, sec, rho in zip(bars, [fast_sec, std_sec], [r_fast, r_std]):
        axes[1].text(b.get_x() + b.get_width() / 2, sec * 1.03, f"{sec:.1f}s/mol\n(rho={rho:.3f})", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Fast (50 steps, 1 aff)", "Standard (200 steps, 5 aff)"])
    axes[1].set(ylabel="Latency (s / ligand)", ylim=(0, max(fast_sec, std_sec) * 1.28), title=f"(b) {std_sec / fast_sec:.2f}x speedup")

    for ax in axes:
        ax.grid(True, ls="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
