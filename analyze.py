import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr

from src.cascade import boltz_composite, diff_contacts, find_activity_cliffs, run_cascade_sweep, zscore
from src.data import POCKET_RESIDUES
from src.metrics import evaluate
from src.plots import plot_2d_vs_3d, plot_ablation, plot_cliff_structures, plot_cliffs, plot_pareto, plot_splits


def tanimoto_matrix(smiles_list) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles_list]
    n = len(fps)
    mat = np.eye(n)
    for i in range(n - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        mat[i, i + 1 :] = sims
        mat[i + 1 :, i] = sims
    return mat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    out_dir = args.out_dir
    s1_dir = out_dir / "stage1_2d"
    s2_dir = out_dir / "stage2_boltz"
    an_dir = out_dir / "analysis"
    fig_dir = an_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_2d = pd.read_csv(s1_dir / "test_preds_scaffold.csv")
    split_df = pd.read_csv(s1_dir / "split_comparison.csv")
    t_2d = json.loads((s1_dir / "timings_sec_per_mol.json").read_text())

    df_3d = pd.read_csv(s2_dir / "primary_predictions.csv")
    t_3d = json.loads((s2_dir / "primary_timing.json").read_text())
    contacts = json.loads((s2_dir / "contacts.json").read_text())

    cols_3d = [c for c in df_3d.columns if c not in ("smiles", "pIC50")]
    df = df_2d.merge(df_3d[cols_3d], on="mol_id").dropna(subset=["boltz_pIC50"]).reset_index(drop=True)
    df["boltz_composite"] = boltz_composite(df["boltz_pIC50"], df["boltz_prob"])
    df["fusion_2d_3d"] = 0.5 * zscore(df["catboost_2d"]) + 0.5 * zscore(df["boltz_composite"])
    df.to_csv(an_dir / "merged_predictions.csv", index=False)

    sec_3d = float(t_3d["sec_per_mol"])
    sec_cb = float(t_2d["catboost_2d"])
    y = df["pIC50"].to_numpy()

    specs = [
        ("ridge_2d", t_2d["ridge_2d"], True),
        ("catboost_2d", sec_cb, True),
        ("gine_gnn_2d", t_2d["gine_gnn_2d"], True),
        ("chemberta_2d", t_2d["chemberta_2d"], True),
        ("boltz_pIC50", sec_3d, True),
        ("boltz_prob", sec_3d, False),
        ("boltz_composite", sec_3d, False),
        ("fusion_2d_3d", sec_cb + sec_3d, False),
    ]
    base_rows = []
    for col, sec, reg in specs:
        m = evaluate(y, df[col], regression=reg)
        base_rows.append({"model": col, "sec_per_mol": sec, "sec_per_1k": sec * 1000.0, "speedup": sec_3d / sec, **m})
    baselines = pd.DataFrame(base_rows)
    baselines.to_csv(an_dir / "baselines.csv", index=False)

    sweep, paired = run_cascade_sweep(df, "catboost_2d", "boltz_composite", sec_cb, sec_3d)
    sweep.to_csv(an_dir / "cascade_sweep.csv", index=False)

    # Stratifications: stereochemistry and temporal provenance
    stereo_rows = [
        {
            "stereo": st,
            "n": len(g),
            "catboost_rho": float(spearmanr(g["pIC50"], g["catboost_2d"]).statistic),
            "boltz_rho": float(spearmanr(g["pIC50"], g["boltz_pIC50"]).statistic),
        }
        for st, g in df.groupby("stereo_status")
        if len(g) >= 5
    ]
    prov_rows = [
        {
            "original_set": s,
            "n": len(g),
            "catboost_rho": float(spearmanr(g["pIC50"], g["catboost_2d"]).statistic),
            "boltz_rho": float(spearmanr(g["pIC50"], g["boltz_pIC50"]).statistic),
        }
        for s, g in df.groupby("original_set")
        if len(g) >= 5
    ]

    # Activity cliffs + 3D contact diffs
    cliff_models = ["ridge_2d", "catboost_2d", "gine_gnn_2d", "chemberta_2d", "boltz_pIC50", "boltz_composite", "fusion_2d_3d"]
    cliffs = find_activity_cliffs(df, tanimoto_matrix(df["smiles"]), cliff_models)
    cliffs.to_csv(an_dir / "activity_cliffs.csv", index=False)

    cliff_diffs = []
    if not cliffs.empty:
        for _, r in cliffs.sort_values("rescue_margin", ascending=False).head(10).iterrows():
            mp, mw = str(r["mol_id_potent"]), str(r["mol_id_weak"])
            if mp in contacts and mw in contacts:
                cliff_diffs.append(
                    {
                        "potent": mp,
                        "weak": mw,
                        "tanimoto": float(r["tanimoto"]),
                        "delta_true": float(r["delta_true"]),
                        "delta_2d": float(r["delta_catboost_2d"]),
                        "delta_3d": float(r["delta_boltz_pIC50"]),
                        "contacts": diff_contacts(contacts[mp], contacts[mw], POCKET_RESIDUES),
                    }
                )
    (an_dir / "cliff_contact_diffs.json").write_text(json.dumps(cliff_diffs, indent=2))

    # Plots
    plot_pareto(baselines, sweep, fig_dir / "fig1_pareto.png")
    plot_splits(split_df, fig_dir / "fig2_splits.png")
    plot_2d_vs_3d(df, fig_dir / "fig3_2d_vs_3d.png")
    plot_cliffs(cliffs, cliff_models, fig_dir / "fig4_cliffs.png")
    plot_cliff_structures(cliffs, fig_dir / "fig4b_cliff_mols.png")

    abl_summary = {}
    abl_dir = s2_dir / "ablation"
    if (abl_dir / "fast_preds.csv").exists() and (abl_dir / "standard_preds.csv").exists():
        df_f = pd.read_csv(abl_dir / "fast_preds.csv")[["mol_id", "pIC50", "boltz_pIC50"]].rename(columns={"boltz_pIC50": "fast_pIC50"})
        df_s = pd.read_csv(abl_dir / "standard_preds.csv")[["mol_id", "boltz_pIC50"]].rename(columns={"boltz_pIC50": "std_pIC50"})
        abl = df_f.merge(df_s, on="mol_id").dropna()
        tf = json.loads((abl_dir / "fast_timing.json").read_text())["sec_per_mol"]
        ts = json.loads((abl_dir / "standard_timing.json").read_text())["sec_per_mol"]
        abl.to_csv(an_dir / "ablation.csv", index=False)
        plot_ablation(abl, tf, ts, fig_dir / "fig5_ablation.png")
        abl_summary = {
            "n": len(abl),
            "fast_sec": tf,
            "std_sec": ts,
            "speedup": round(ts / tf, 2),
            "fast_rho": float(spearmanr(abl["pIC50"], abl["fast_pIC50"]).statistic),
            "std_rho": float(spearmanr(abl["pIC50"], abl["std_pIC50"]).statistic),
            "agreement_rho": float(spearmanr(abl["std_pIC50"], abl["fast_pIC50"]).statistic),
        }

    summary = {
        "n_test": len(df),
        "boltz_timing": {k: v for k, v in t_3d.items() if k != "chunks"},
        "timings_2d": t_2d,
        "baselines": base_rows,
        "paired_bootstrap": paired,
        "stereo_stratification": stereo_rows,
        "temporal_provenance": prov_rows,
        "n_activity_cliffs": len(cliffs),
        "ablation": abl_summary,
    }
    (an_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(baselines[["model", "spearman", "ef10_7", "bedroc_7", "auroc_7", "sec_per_1k", "speedup"]].to_string(index=False))


if __name__ == "__main__":
    main()
