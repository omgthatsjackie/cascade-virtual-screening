import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.data import featurize_2d, save_dataset
from src.metrics import evaluate
from src.models_2d import fit_catboost_ensemble, fit_chemberta, fit_gnn, fit_ridge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir
    s1_dir = out_dir / "stage1_2d"
    s1_dir.mkdir(parents=True, exist_ok=True)

    df, audit = save_dataset(out_dir, seed=args.seed)
    print(f"[data] clean={audit['n_clean']} scaffolds={audit['n_scaffolds']} dropped_ambiguous={audit['n_dropped_ambiguous']}")

    split_rows = []
    timings = {}

    for split_name in ("scaffold", "temporal", "random"):
        print(f"\n[2d] split={split_name}")
        tr = df[df[f"split_{split_name}"] == "train"].reset_index(drop=True)
        va = df[df[f"split_{split_name}"] == "val"].reset_index(drop=True)
        te = df[df[f"split_{split_name}"] == "test"].reset_index(drop=True)

        x_tr = featurize_2d(tr["smiles"])
        x_va = featurize_2d(va["smiles"])
        t0 = time.perf_counter()
        x_te = featurize_2d(te["smiles"])
        feat_ms = 1000.0 * (time.perf_counter() - t0) / len(te)

        y_tr, y_va, y_te = tr["pIC50"].to_numpy(), va["pIC50"].to_numpy(), te["pIC50"].to_numpy()

        runs = {
            "ridge_2d": fit_ridge(x_tr, y_tr, x_te, feat_ms),
            "catboost_2d": fit_catboost_ensemble(x_tr, y_tr, x_va, y_va, x_te, feat_ms, seed=args.seed),
            "gine_gnn_2d": fit_gnn(tr["smiles"], y_tr, va["smiles"], y_va, te["smiles"], seed=args.seed),
            "chemberta_2d": fit_chemberta(tr["smiles"], y_tr, va["smiles"], y_va, te["smiles"], seed=args.seed),
        }

        pred_df = te.copy()
        for name, (pred, std, ms_per_mol) in runs.items():
            pred_df[name] = pred
            if std is not None:
                pred_df[f"{name}_std"] = std
            m = evaluate(y_te, pred)
            split_rows.append({"split": split_name, "model": name, "ms_per_mol": round(ms_per_mol, 3), **m})
            print(f"  {name:14s} rho={m['spearman']:.3f} rmse={m['rmse']:.3f} ef10={m['ef10_7']:.2f} bedroc={m['bedroc_7']:.3f} ({ms_per_mol:.2f} ms/mol)")
            if split_name == "scaffold":
                timings[name] = round(ms_per_mol / 1000.0, 6)

        pred_df.to_csv(s1_dir / f"test_preds_{split_name}.csv", index=False)

    pd.DataFrame(split_rows).to_csv(s1_dir / "split_comparison.csv", index=False)
    (s1_dir / "timings_sec_per_mol.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
