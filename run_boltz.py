import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from src.boltz import (
    extract_contacts,
    get_or_fetch_msa,
    patch_t4_precision_if_needed,
    run_boltz_chunks,
)
from src.cascade import find_activity_cliffs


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


def pick_ablation_subset(df: pd.DataFrame, n_mols: int = 36) -> pd.DataFrame:
    cliffs = find_activity_cliffs(df, tanimoto_matrix(df["smiles"]), ["catboost_2d"])
    chosen = []
    for _, r in cliffs.iterrows():
        for mid in (r["mol_id_potent"], r["mol_id_weak"]):
            if mid not in chosen and len(chosen) < n_mols // 2:
                chosen.append(mid)
    rest = df[~df["mol_id"].isin(chosen)].sort_values("pIC50").reset_index(drop=True)
    need = n_mols - len(chosen)
    if need > 0:
        idx = np.linspace(0, len(rest) - 1, num=min(need, len(rest)), dtype=int)
        chosen.extend(rest.iloc[idx]["mol_id"].tolist())
    return df[df["mol_id"].isin(chosen)].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--boltz-cache", type=Path, default=Path.home() / ".boltz")
    parser.add_argument("--profile", choices=["auto", "fast", "standard"], default="auto")
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--max-ligands", type=int, default=None)
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    test_df = pd.read_csv(args.out_dir / "stage1_2d" / "test_preds_scaffold.csv")
    if args.max_ligands:
        test_df = test_df.head(args.max_ligands).reset_index(drop=True)

    no_kernels = patch_t4_precision_if_needed()
    profile = ("fast" if no_kernels else "standard") if args.profile == "auto" else args.profile

    b_dir = args.out_dir / "stage2_boltz"
    msa_path = get_or_fetch_msa(b_dir / "msa", args.boltz_cache, no_kernels)

    primary_df, primary_timing = run_boltz_chunks(
        test_df, b_dir / f"primary_{profile}", args.boltz_cache, msa_path, profile, no_kernels, args.chunk_size
    )
    primary_df.to_csv(b_dir / "primary_predictions.csv", index=False)
    (b_dir / "primary_timing.json").write_text(json.dumps(primary_timing, indent=2))

    # Extract 3D binding-pocket contacts for all predicted complexes
    contacts = {}
    for _, r in primary_df.iterrows():
        cpath = Path(str(r["cif_path"]))
        if cpath.exists():
            contacts[str(r["mol_id"])] = extract_contacts(cpath)
    (b_dir / "contacts.json").write_text(json.dumps(contacts, indent=2))

    # Export mmCIF files for top activity-cliff molecules
    cif_out = b_dir / "cliff_cifs"
    cif_out.mkdir(exist_ok=True)
    merged = test_df.merge(primary_df[["mol_id", "boltz_pIC50", "cif_path"]], on="mol_id")
    cliffs = find_activity_cliffs(merged, tanimoto_matrix(merged["smiles"]), ["catboost_2d", "boltz_pIC50"])
    if not cliffs.empty:
        cif_map = dict(zip(primary_df["mol_id"], primary_df["cif_path"]))
        exported = set()
        for _, r in cliffs.sort_values("rescue_margin", ascending=False).iterrows():
            for mid in (r["mol_id_potent"], r["mol_id_weak"]):
                if len(exported) >= 12 or mid in exported:
                    continue
                src = Path(str(cif_map.get(mid, "")))
                if src.exists():
                    shutil.copy2(src, cif_out / f"{mid}.cif")
                    exported.add(mid)

    # Fast vs standard compute ablation on 36 molecules (reusing primary profile)
    if not args.skip_ablation and len(test_df) >= 10:
        abl_dir = b_dir / "ablation"
        abl_dir.mkdir(exist_ok=True)
        sub_df = pick_ablation_subset(test_df, n_mols=min(36, len(test_df)))
        other = "standard" if profile == "fast" else "fast"

        primary_df[primary_df["mol_id"].isin(sub_df["mol_id"])].to_csv(abl_dir / f"{profile}_preds.csv", index=False)
        (abl_dir / f"{profile}_timing.json").write_text(json.dumps(primary_timing, indent=2))

        other_df, other_timing = run_boltz_chunks(
            sub_df, abl_dir / f"run_{other}", args.boltz_cache, msa_path, other, no_kernels, args.chunk_size
        )
        other_df.to_csv(abl_dir / f"{other}_preds.csv", index=False)
        (abl_dir / f"{other}_timing.json").write_text(json.dumps(other_timing, indent=2))


if __name__ == "__main__":
    main()
