import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

POTENCY_URL = (
    "https://huggingface.co/datasets/openadmet/ASAP_Polaris_OpenADMET_challenge/"
    "resolve/main/Potency.csv"
)
TARGET_COL = "pIC50 (SARS-CoV-2 Mpro)"

# SARS-CoV-2 Mpro (306 aa, PDB 6LU7)
SARS_MPRO_SEQ = (
    "SGFRKMAFPSGKVEGCMVQVTCGTTTLNGLWLDDVVYCPRHVICTSEDMLNPNYEDLLIR"
    "KSNHNFLVQAGNVQLRVIGHSMQNCVLKLKVDTANPKTPKYKFVRIQPGQTFSVLACYNG"
    "SPSGVYQCAMRPNFTIKGSFLNGSCGSVGFNIDYDCVSFCYMHHMELPTGVHAGTDLEGN"
    "FYGPFVDRQTAQAAGTDTTITVNVLAWLYAAVINGDRWFLNRFTTTLNDFNLVAMKYNYE"
    "PLTQDHVDILGPLSAQTGIAVLDMCASLKELLQNGMNGRTILGSALLEDEFTPFDVVRQC"
    "SGVTFQ"
)

POCKET_RESIDUES = {
    41: "His41",
    49: "Met49",
    140: "Phe140",
    142: "Asn142",
    143: "Gly143",
    144: "Ser144",
    145: "Cys145",
    163: "His163",
    165: "Met165",
    166: "Glu166",
    189: "Gln189",
}

ATOM_NUMS = (6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14)


def parse_cxsmiles(cxsmiles: str):
    parts = str(cxsmiles).strip().split(" ", 1)
    smi = parts[0]
    ext = parts[1] if len(parts) > 1 else ""
    if "|o" in ext or ",o" in ext:
        return smi, "unresolved_enantiomer"
    if "|&" in ext or ",&" in ext:
        return smi, "racemate"
    return smi, "resolved"


def load_and_clean_data(data_dir: Path, max_dup_spread: float = 0.5):
    raw_path = data_dir / "Potency.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        urllib.request.urlretrieve(POTENCY_URL, raw_path)

    raw = pd.read_csv(raw_path).dropna(subset=[TARGET_COL])
    rows = []
    for _, r in raw.iterrows():
        base_smi, stereo = parse_cxsmiles(r["CXSMILES"])
        mol = Chem.MolFromSmiles(base_smi)
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False)
        rows.append(
            {
                "mol_id": str(r["Molecule Name"]).strip(),
                "smiles": canon,
                "scaffold": scaf or canon,
                "stereo_status": stereo,
                "original_set": str(r["Set"]).strip(),
                "pIC50": float(r[TARGET_COL]),
            }
        )

    df = pd.DataFrame(rows)
    clean_rows = []
    dropped_ambiguous = 0

    for _, grp in df.groupby("smiles", sort=True):
        if len(grp) == 1:
            clean_rows.append(grp.iloc[0].to_dict())
            continue
        spread = grp["pIC50"].max() - grp["pIC50"].min()
        if spread <= max_dup_spread:
            rec = grp.sort_values("mol_id").iloc[0].to_dict()
            rec["pIC50"] = float(grp["pIC50"].median())
            if (grp["original_set"] == "Test").any():
                rec["original_set"] = "Test"
            clean_rows.append(rec)
        else:
            # Identical drawn SMILES with unresolved |o1| chirality and >0.5 pIC50 spread
            dropped_ambiguous += len(grp)

    clean = pd.DataFrame(clean_rows).sort_values("mol_id").reset_index(drop=True)
    audit = {
        "n_raw_labeled": int(len(raw)),
        "n_dropped_ambiguous": int(dropped_ambiguous),
        "n_clean": int(len(clean)),
        "n_scaffolds": int(clean["scaffold"].nunique()),
        "stereo_counts": clean["stereo_status"].value_counts().to_dict(),
    }
    return clean, audit


def make_scaffold_split(df: pd.DataFrame, test_frac: float = 0.20, val_frac: float = 0.15, seed: int = 42):
    n = len(df)
    n_test = int(round(n * test_frac))
    n_val = int(round((n - n_test) * val_frac))
    max_group = max(10, int(0.40 * n_test))

    groups = df.groupby("scaffold").indices
    scaffolds = sorted(groups.keys())
    rng = np.random.default_rng(seed)

    test_idx, val_idx, train_idx = [], [], []
    for pos in rng.permutation(len(scaffolds)):
        idxs = groups[scaffolds[pos]].tolist()
        if len(test_idx) < n_test and len(idxs) <= max_group and len(test_idx) + len(idxs) <= n_test + 10:
            test_idx.extend(idxs)
        elif len(val_idx) < n_val and len(idxs) <= max_group and len(val_idx) + len(idxs) <= n_val + 10:
            val_idx.extend(idxs)
        else:
            train_idx.extend(idxs)

    split = pd.Series(index=df.index, dtype="object")
    split.iloc[train_idx] = "train"
    split.iloc[val_idx] = "val"
    split.iloc[test_idx] = "test"
    assert not (set(df.loc[split == "train", "scaffold"]) & set(df.loc[split == "test", "scaffold"]))
    return split


def make_splits(df: pd.DataFrame, seed: int = 42):
    df = df.copy()
    df["split_scaffold"] = make_scaffold_split(df, seed=seed)

    # Official ASAP-Polaris temporal split (with scaffold val split inside Train)
    temp = pd.Series("test", index=df.index, dtype="object")
    tr_pool = df[df["original_set"] != "Test"]
    inner = make_scaffold_split(tr_pool, test_frac=0.15, val_frac=0.0, seed=seed)
    temp.loc[tr_pool.index] = inner.map({"test": "val", "train": "train"})
    df["split_temporal"] = temp

    # Random split baseline (to show scaffold-leakage inflation)
    perm = np.random.default_rng(seed).permutation(len(df))
    n_test = int(round(len(df) * 0.20))
    n_val = int(round((len(df) - n_test) * 0.15))
    rand = pd.Series("train", index=df.index, dtype="object")
    rand.iloc[perm[:n_test]] = "test"
    rand.iloc[perm[n_test : n_test + n_val]] = "val"
    df["split_random"] = rand

    # Max train ECFP4 Tanimoto similarity for each split
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df["smiles"]]
    for name in ("scaffold", "temporal", "random"):
        tr_fps = [fps[i] for i in np.where(df[f"split_{name}"] == "train")[0]]
        sims = [max(DataStructs.BulkTanimotoSimilarity(fp, tr_fps)) for fp in fps]
        df[f"max_train_sim_{name}"] = sims
    return df


def save_dataset(out_dir: Path, seed: int = 42):
    df, audit = load_and_clean_data(out_dir / "data")
    df = make_splits(df, seed=seed)
    df.to_csv(out_dir / "data" / "dataset_splits.csv", index=False)
    (out_dir / "data" / "dataset_audit.json").write_text(json.dumps(audit, indent=2))
    return df, audit


def rdkit_descriptors(smiles_list) -> np.ndarray:
    rows = []
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        vals = [
            Descriptors.MolWt(m), Descriptors.MolLogP(m), rdMolDescriptors.CalcTPSA(m),
            rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m),
            rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcFractionCSP3(m),
            rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m),
            rdMolDescriptors.CalcNumAliphaticRings(m), m.GetNumHeavyAtoms(),
            rdMolDescriptors.CalcNumHeteroatoms(m), QED.qed(m), Descriptors.BertzCT(m),
            rdMolDescriptors.CalcLabuteASA(m), Descriptors.MolMR(m), Descriptors.BalabanJ(m),
            Descriptors.HallKierAlpha(m), Descriptors.Kappa1(m), Descriptors.Kappa2(m),
            Descriptors.Kappa3(m), Descriptors.NHOHCount(m), Descriptors.NOCount(m),
            Descriptors.NumValenceElectrons(m), rdMolDescriptors.CalcNumSaturatedRings(m),
        ]
        rows.append(np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0))
    return np.clip(np.asarray(rows, dtype=np.float32), -1e6, 1e6)


def featurize_2d(smiles_list) -> np.ndarray:
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    n = len(smiles_list)
    x4 = np.zeros((n, 2048), dtype=np.float32)
    x6 = np.zeros((n, 1024), dtype=np.float32)
    xm = np.zeros((n, 167), dtype=np.float32)

    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        x4[i] = gen4.GetFingerprintAsNumPy(m)
        x6[i] = gen6.GetFingerprintAsNumPy(m)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), xm[i])

    return np.concatenate([x4, x6, xm, rdkit_descriptors(smiles_list)], axis=1)


def _one_hot(val, choices):
    v = [0.0] * (len(choices) + 1)
    v[choices.index(val) if val in choices else len(choices)] = 1.0
    return v


def smiles_to_graph(smiles: str):
    m = Chem.MolFromSmiles(smiles)
    hybs = (
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    )
    btypes = (
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    )

    nodes = [
        _one_hot(a.GetAtomicNum(), ATOM_NUMS)
        + _one_hot(a.GetTotalDegree(), (0, 1, 2, 3, 4, 5))
        + _one_hot(a.GetHybridization(), hybs)
        + [
            a.GetFormalCharge() / 2.0,
            a.GetTotalNumHs() / 4.0,
            float(a.GetIsAromatic()),
            float(a.IsInRing()),
            a.GetMass() / 100.0,
        ]
        for a in m.GetAtoms()
    ]

    src, dst, edges = [], [], []
    for b in m.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ef = _one_hot(b.GetBondType(), btypes) + [float(b.GetIsConjugated()), float(b.IsInRing())]
        src.extend([u, v])
        dst.extend([v, u])
        edges.extend([ef, ef])

    node_x = np.asarray(nodes, dtype=np.float32)
    edge_index = np.asarray([src, dst], dtype=np.int64) if src else np.zeros((2, 0), dtype=np.int64)
    edge_attr = np.asarray(edges, dtype=np.float32) if edges else np.zeros((0, len(btypes) + 3), dtype=np.float32)
    return node_x, edge_index, edge_attr
