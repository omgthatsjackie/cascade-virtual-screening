import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import SARS_MPRO_SEQ

BOLTZ_BIN = str(Path(sys.executable).parent / "boltz")

PROFILES = {
    "fast": {"recycling_steps": 1, "sampling_steps": 50, "sampling_steps_affinity": 50, "diffusion_samples_affinity": 1},
    "standard": {"recycling_steps": 3, "sampling_steps": 200, "sampling_steps_affinity": 200, "diffusion_samples_affinity": 5},
}


def patch_t4_precision_if_needed() -> bool:
    """Returns True if GPU is pre-Ampere (SM < 8, e.g. T4) and needs --no_kernels + fp32."""
    import torch

    if not torch.cuda.is_available():
        return True
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        return False

    # Boltz-2 hardcodes bf16-mixed, which isn't natively supported on T4
    import boltz.main as boltz_main

    p = Path(inspect.getfile(boltz_main))
    txt = p.read_text()
    old = 'precision=32 if model == "boltz1" else "bf16-mixed"'
    if old in txt:
        p.write_text(txt.replace(old, 'precision=32 if model == "boltz1" else "32-true"'))
    return True


def write_complex_yaml(path: Path, smiles: str, msa_path: Path | None, sequence: str = SARS_MPRO_SEQ):
    protein = {"id": "A", "sequence": sequence, "msa": str(msa_path) if msa_path else "empty"}
    doc = {
        "version": 1,
        "sequences": [{"protein": protein}, {"ligand": {"id": "B", "smiles": smiles}}],
        "properties": [{"affinity": {"binder": "B"}}],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def get_or_fetch_msa(msa_dir: Path, boltz_cache: Path, no_kernels: bool, sequence: str = SARS_MPRO_SEQ) -> Path | None:
    msa_dir.mkdir(parents=True, exist_ok=True)
    cached = msa_dir / "sars_mpro_msa.csv"
    if cached.exists() and cached.stat().st_size > 100:
        return cached

    warmup_yaml = msa_dir / "msa_warmup.yaml"
    warmup_yaml.write_text(
        yaml.safe_dump({"version": 1, "sequences": [{"protein": {"id": "A", "sequence": sequence}}]}, sort_keys=False)
    )
    warmup_out = msa_dir / "warmup_out"
    cmd = [
        BOLTZ_BIN, "predict", str(warmup_yaml),
        "--out_dir", str(warmup_out),
        "--cache", str(boltz_cache),
        "--model", "boltz2",
        "--use_msa_server",
        "--recycling_steps", "1",
        "--sampling_steps", "5",
        "--diffusion_samples", "1",
    ]
    if no_kernels:
        cmd.append("--no_kernels")

    subprocess.run(cmd, check=False, env={**os.environ, "MPLBACKEND": "Agg"})
    found = list(warmup_out.glob("boltz_results_msa_warmup/msa/*.csv")) + list(
        warmup_out.glob("boltz_results_msa_warmup/msa/*.a3m")
    )
    if found:
        shutil.copy2(found[0], cached)
        return cached
    return None


def parse_prediction(pred_root: Path, mol_id: str) -> dict | None:
    mdir = pred_root / mol_id
    aff_path = mdir / f"affinity_{mol_id}.json"
    if not aff_path.exists():
        return None

    aff = json.loads(aff_path.read_text())
    val = float(aff["affinity_pred_value"])
    v1 = float(aff.get("affinity_pred_value1", np.nan))
    v2 = float(aff.get("affinity_pred_value2", np.nan))
    out = {
        "mol_id": mol_id,
        "boltz_log10_uM": val,
        "boltz_pIC50": 6.0 - val,
        "boltz_prob": float(aff["affinity_probability_binary"]),
        "boltz_disagreement": abs(v1 - v2) if np.isfinite(v1) and np.isfinite(v2) else np.nan,
        "cif_path": str(mdir / f"{mol_id}_model_0.cif"),
    }

    conf_path = mdir / f"confidence_{mol_id}_model_0.json"
    if conf_path.exists():
        conf = json.loads(conf_path.read_text())
        for k in ("confidence_score", "iptm", "ligand_iptm", "complex_plddt"):
            out[f"boltz_{k}"] = float(conf.get(k, np.nan))
    return out


def run_boltz_chunks(
    df: pd.DataFrame,
    run_dir: Path,
    boltz_cache: Path,
    msa_path: Path | None,
    profile_name: str,
    no_kernels: bool,
    chunk_size: int = 20,
    seed: int = 42,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = run_dir / "boltz_predictions.csv"
    timing_json = run_dir / "boltz_timing.json"
    prof = PROFILES[profile_name]

    done = {}
    if pred_csv.exists():
        for rec in pd.read_csv(pred_csv).to_dict("records"):
            if np.isfinite(rec.get("boltz_pIC50", np.nan)):
                done[str(rec["mol_id"])] = rec

    chunk_times = json.loads(timing_json.read_text())["chunks"] if timing_json.exists() else []
    pending = [r for r in df.to_dict("records") if str(r["mol_id"]) not in done]
    print(f"[boltz:{profile_name}] total={len(df)} done={len(done)} pending={len(pending)}")

    for c_idx, start in enumerate(range(0, len(pending), chunk_size)):
        batch = pending[start : start + chunk_size]
        yaml_dir = run_dir / "yamls" / f"chunk_{c_idx:03d}_{int(time.time())}"
        for r in batch:
            write_complex_yaml(yaml_dir / f"{r['mol_id']}.yaml", r["smiles"], msa_path)

        raw_out = run_dir / "raw"
        cmd = [
            BOLTZ_BIN, "predict", str(yaml_dir),
            "--out_dir", str(raw_out),
            "--cache", str(boltz_cache),
            "--model", "boltz2",
            "--recycling_steps", str(prof["recycling_steps"]),
            "--sampling_steps", str(prof["sampling_steps"]),
            "--diffusion_samples", "1",
            "--sampling_steps_affinity", str(prof["sampling_steps_affinity"]),
            "--diffusion_samples_affinity", str(prof["diffusion_samples_affinity"]),
            "--output_format", "mmcif",
            "--seed", str(seed),
            "--num_workers", "2",
        ]
        if no_kernels:
            cmd.append("--no_kernels")

        t0 = time.perf_counter()
        res = subprocess.run(cmd, check=False, env={**os.environ, "MPLBACKEND": "Agg"})
        if res.returncode != 0:
            raise RuntimeError(f"boltz exited with code {res.returncode} on {yaml_dir.name}")
        elapsed = time.perf_counter() - t0

        pred_root = raw_out / f"boltz_results_{yaml_dir.name}" / "predictions"
        n_ok = 0
        for r in batch:
            mid = str(r["mol_id"])
            parsed = parse_prediction(pred_root, mid)
            if parsed is not None:
                parsed["smiles"] = r["smiles"]
                parsed["pIC50"] = float(r["pIC50"])
                done[mid] = parsed
                n_ok += 1

        chunk_times.append({"n": len(batch), "ok": n_ok, "sec": round(elapsed, 2)})
        ordered = [done[str(m)] for m in df["mol_id"] if str(m) in done]
        pd.DataFrame(ordered).to_csv(pred_csv, index=False)

        tot_sec = sum(c["sec"] for c in chunk_times)
        tot_ok = max(1, sum(c["ok"] for c in chunk_times))
        summary = {"profile": profile_name, "sec_per_mol": round(tot_sec / tot_ok, 3), "total_sec": round(tot_sec, 1), "chunks": chunk_times}
        timing_json.write_text(json.dumps(summary, indent=2))
        print(f"  chunk {c_idx}: {n_ok}/{len(batch)} ok, {elapsed / max(1, n_ok):.1f}s/mol")

    return pd.read_csv(pred_csv), json.loads(timing_json.read_text())


def extract_contacts(cif_path: Path, cutoff: float = 4.0) -> dict:
    import gemmi

    model = gemmi.read_structure(str(cif_path))[0]
    prot, lig = [], []
    for ch in model:
        for res in ch:
            for a in res:
                if a.element.name == "H":
                    continue
                pos = np.array([a.pos.x, a.pos.y, a.pos.z])
                if ch.name == "A":
                    prot.append((int(res.seqid.num), res.name, a.name, pos))
                elif ch.name == "B":
                    lig.append((a.element.name, pos))

    if not prot or not lig:
        return {"n_contacts": 0, "residues": []}

    p_xyz = np.stack([p[3] for p in prot])
    l_xyz = np.stack([l[1] for l in lig])
    dists = np.linalg.norm(p_xyz[:, None, :] - l_xyz[None, :, :], axis=-1)

    res_min, res_cnt = {}, {}
    pi_arr, li_arr = np.where(dists <= cutoff)
    for pi, li in zip(pi_arr, li_arr):
        key = (prot[pi][0], prot[pi][1])
        d = float(dists[pi, li])
        res_min[key] = min(res_min.get(key, 999.0), d)
        res_cnt[key] = res_cnt.get(key, 0) + 1

    residues = [
        {"resnum": k[0], "resname": k[1], "min_dist": round(res_min[k], 3), "n_atoms": res_cnt[k]}
        for k in sorted(res_min, key=lambda x: res_min[x])
    ]
    return {"n_contacts": int(len(pi_arr)), "min_dist": round(float(dists.min()), 3), "residues": residues}
