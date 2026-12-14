# Cascade Virtual Screening (2D ML -> Boltz-2 3D)

Benchmark of two-stage virtual screening on SARS-CoV-2 $`\text{M}^{\text{pro}}`$ potency data: fast 2D QSAR models filter a ligand library before Boltz-2 3D co-folding and affinity prediction reranks the shortlist.

## Data and Splits

We use `Potency.csv` from the MIT-licensed [ASAP Discovery / OpenADMET antiviral challenge](https://huggingface.co/datasets/openadmet/ASAP_Polaris_OpenADMET_challenge), targeting SARS-CoV-2 $`\text{M}^{\text{pro}}`$ (306 aa, PDB `6LU7`).

Raw data contains 1,105 labeled compounds, including 71 duplicate base-SMILES groups with ChemAxon `|o1:...|` enhanced stereochemistry (separated enantiomers whose absolute R/S configuration was not assigned). Duplicates with potency spread $`\le 0.5`$ are collapsed to their median; pairs with spread $`\gt 0.5`$ under identical SMILES are removed (103 rows dropped), leaving 963 unique compounds across 469 Bemis-Murcko scaffolds (489 resolved, 441 racemates, 33 unresolved single enantiomers).

Main evaluation uses a seeded Bemis-Murcko scaffold split (0% scaffold overlap across train/val/test; 193 test compounds, of which 191 completed in Boltz-2). We also evaluate all 2D models on the official ASAP-Polaris temporal split and a random split.

## Models and Cascade Policies

2D baselines:
- `ridge_2d`: RidgeCV on ECFP4 (2048b), ECFP6 (1024b), MACCS keys (167b), and 25 RDKit 2D descriptors.
- `catboost_2d`: 5-seed CatBoost ensemble on the same features (outputs mean $`\hat{y}_{2D}`$ and ensemble std $`\sigma_{2D}`$).
- `gine_gnn_2d`: 4-layer edge-aware GINE message-passing network with global RDKit descriptors.
- `chemberta_2d`: fine-tuned `DeepChem/ChemBERTa-77M-MTR`.

3D model:
- `boltz2`: zero-shot Boltz-2 structure + affinity prediction ($`\widehat{\text{pIC}}_{50} = 6 - \text{affinity\_pred\_value}`$ and `affinity_probability_binary`), reusing a single cached MMseqs2 MSA for $`\text{M}^{\text{pro}}`$ across all ligands. `boltz_composite` averages z-scored $`\widehat{\text{pIC}}_{50}`$ and logit binary binder probability.

Cascade policies sweep the fraction of test compounds sent to Boltz-2 from 5% to 100%:
- `top_k_rerank`: CatBoost shortlists the top $`b\%`$, Boltz-2 reranks them above the rest.
- `top_k_fusion`: same shortlist, reranked by equal-weight z-score fusion of CatBoost and Boltz-2.
- `ucb_routed_fusion`: shortlists by $`\tilde{y}_{2D} + 0.5\tilde{\sigma}_{2D} + 0.5\tilde{d}_{\text{Tanimoto}}`$ and maps fused scores back onto the Stage-1 scale so false positives can be demoted.

## Main Results (Bemis-Murcko Scaffold Split, n = 191)

The test set has 25 potent hits ($`\text{pIC}_{50} \ge 7.0`$, 13.1%), so the theoretical ceiling for EF@10% is 7.64 (19/19 hits in the top 19).

| Model / Policy | Spearman $\rho$ | RMSE | AUROC ($\ge 7$) | EF@10% ($\ge 7$) | Top-19 hits | BEDROC ($\alpha=20$) | Time / 1k ligands | Speedup vs 3D |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ridge_2d` | 0.649 | 0.749 | 0.957 | 6.43 | 16/19 | 0.904 | 3.2 s | 18,667x |
| `gine_gnn_2d` | 0.665 | 0.782 | 0.939 | 5.63 | 14/19 | 0.764 | 2.9 s | 20,917x |
| `chemberta_2d` | 0.678 | 0.732 | 0.965 | 6.03 | 15/19 | 0.908 | 0.43 s | 139,787x |
| `catboost_2d` | 0.759 | 0.648 | 0.973 | 6.84 | 17/19 | 0.934 | 3.3 s | 18,124x |
| `boltz_pIC50` (100%) | 0.578 | 1.190 | 0.881 | 6.84 | 17/19 | 0.902 | 16.8 h | 1.0x |
| `boltz_composite` (100%) | 0.591 | - | 0.874 | 6.84 | 17/19 | 0.888 | 16.8 h | 1.0x |
| `fusion_2d_3d` (100%) | 0.665 | - | 0.896 | 7.24 | 18/19 | 0.950 | 16.8 h | 1.0x |
| `top_k_fusion` (20%) | 0.760 | - | 0.974 | 7.24 | 18/19 | 0.951 | 3.3 h | 5.0x |
| `ucb_routed_fusion` (15%) | 0.754 | - | 0.978 | 7.64 | 19/19 | 0.955 | 2.5 h | 6.6x |

![](figures/fig1_pareto.png)

On the full test set, zero-shot Boltz-2 ranks worse than supervised CatBoost ($`\Delta\rho = -0.168`$, paired bootstrap $`p = 0.012`$) and has a $`+0.80\text{ pIC}_{50}`$ offset (mean-centering reduces RMSE from 1.19 to 0.88). Routing only 15-20% of the library to Boltz-2 beats both full 100% Boltz-2 ($`\Delta\rho = +0.169`$, $`p = 0.012`$ at 20% `top_k_fusion`) and full 100% 2D+3D fusion (`AUROC 0.978 vs 0.896`), because selective routing keeps Boltz-2 out of the covalent/racemic tail of the library.

With $`n = 191`$ and 25 hits $`\ge 7.0`$, the lift of the 15-20% cascade over CatBoost alone (19/19 vs 17/19 in the top 19) is not statistically significant under 1,000-resample paired bootstrap ($`p = 0.34`$ to $`0.92`$).

## Error Analysis: Covalent Warheads and Chirality

Checking Boltz-2's largest false negatives ($`\text{pIC}_{50} \ge 6.0`$, predicted $`\lt 5.6`$) shows that all 8/8 are covalent Cys145 inhibitors (6 α-sulfonyloxyacetamides, 1 chloroacetamide, 1 α-substituted acrylamide). Without explicit covalent bond constraints in the Boltz-2 YAML, the model scores only weak pre-covalent binding, flipping its bias from $`+0.94`$ on non-covalent ligands to $`-1.14`$ on sulfonyloxyacetamides and $`-1.24`$ on chloroacetamides.

Separating covalent warheads (24 compounds total: sulfonyloxyacetamides, acrylamides, chloroacetamides, propiolamides, nitriles) and stratifying by CXSMILES chirality changes the comparison completely:

| Subset | n | CatBoost 2D $\rho$ | Boltz-2 $\rho$ | Boltz-2 mean bias |
| :--- | :---: | :---: | :---: | :---: |
| All test compounds | 191 | 0.759 | 0.578 | +0.80 |
| Non-covalent only | 167 | 0.759 | 0.761 | +0.94 |
| Non-covalent + resolved chirality | 87 | 0.825 | 0.853 | +0.84 |
| Non-covalent + racemate (`\|&`) | 77 | 0.669 | 0.636 | +1.05 |
| Covalent warheads | 24 | 0.583 | -0.191 | -0.20 |

![](figures/fig3_2d_vs_3d.png)

On non-covalent ligands with resolved stereochemistry, zero-shot Boltz-2 ($\rho = 0.853$) outperforms supervised CatBoost ($\rho = 0.825$). On racemates, docking a single arbitrary enantiomer into a chiral pocket degrades 3D ranking relative to chirality-invariant 2D fingerprints. To check for training-cutoff leakage (Boltz-2 cutoff is June 2023), we also checked the 52 scaffold-test compounds coming from the 2025 ASAP-Polaris prospective blind test set (`original_set == Test`), where Boltz-2 still gets $\rho = 0.826$ (CatBoost $0.845$).

## Boltz-2 Inference Budget Ablation

On a 36-ligand subset (18 activity-cliff molecules + 18 stratified across potency quantiles), we compared Boltz-2 `standard` (3 recycles, 200 diffusion steps, 5 affinity samples) against `fast` (1 recycle, 50 steps, 1 affinity sample):

- Latency drops from 60.4 s/ligand to 20.1 s/ligand (3.00x speedup).
- Predictions match almost identically: Spearman $`\rho = 0.997`$, $`\text{MAE} = 0.04\text{ pIC}_{50}`$, and identical ground-truth correlation ($`\rho = 0.410`$ vs $`0.410`$; lower than full-set $`\rho`$ because half the subset consists of hard cliff/covalent pairs).
- Combining `ucb_routed_fusion` at 15% budget (6.6x) with Boltz-2 `fast` (3.0x) gives ~20x speedup over full standard Boltz-2 (~50 min vs 16.8 h per 1,000 ligands).

![](figures/fig5_ablation.png)

## Split Comparison (2D Models)

| Split | Mean max train Tanimoto | CatBoost $\rho$ / RMSE | GINE-GNN $\rho$ / RMSE | ChemBERTa $\rho$ / RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Random | 0.765 | 0.819 / 0.60 | 0.802 / 0.62 | 0.730 / 0.70 |
| Temporal (ASAP-Polaris) | 0.787 | 0.888 / 0.74 | 0.875 / 0.82 | 0.841 / 1.00 |
| Scaffold (Bemis-Murcko) | 0.707 | 0.762 / 0.65 | 0.668 / 0.78 | 0.681 / 0.73 |

![](figures/fig2_splits.png)

Moving from random to scaffold split hurts the GNN much more than CatBoost ($`R^2`$: $`0.730 \to 0.538`$ vs $`0.752 \to 0.683`$). The temporal split has higher Spearman than random because later optimization rounds contain close analogs of train scaffolds (mean max Tanimoto 0.787) with wider variance, but much worse RMSE because mean test potency shifts upward from 5.27 to 6.42.

## Activity Cliffs

There are 29 test pairs with ECFP4 Tanimoto $`\ge 0.65`$ and $`|\Delta\text{pIC}_{50}| \ge 1.5`$. `fusion_2d_3d` gets the highest direction accuracy at 79.3% (23/29), followed by `catboost_2d` (75.9%), `boltz_composite` (75.9%), `boltz_pIC50` (72.4%), `gine_gnn_2d` (72.4%), `ridge_2d` (69.0%), and `chemberta_2d` (65.5%).

![](figures/fig4_cliffs.png)

The largest 3D rescues are positional halogen regioisomers in the isoquinoline-acetamide series:
- `ASAP-0008428` (3,4,5-F₃, 6.33) vs `ASAP-0000729` (2,4-F₂, 4.60): CatBoost predicts the wrong sign ($\Delta = -0.06$), Boltz-2 predicts $\Delta = +0.90$. Contact analysis of the predicted mmCIF structures shows the potent isomer gains a 3.59 Å contact with Asp187 in the S2 subpocket and sits 0.47 Å closer to His41 (3.46 Å vs 3.93 Å).
- `ASAP-0000731` (3,5-F₂, 6.19) vs `ASAP-0000729` (2,4-F₂, 4.60): 2D $\Delta = +0.09$ vs 3D $\Delta = +0.93$ (gained Asp187 contact at 3.35 Å).
- `ASAP-0000730` (5-Cl, 2-F, 5.97) vs `ASAP-0000712` (2-F, 4.44): 2D $\Delta = +0.26$ vs 3D $\Delta = +0.92$ (gained Asp187 at 3.49 Å and Arg188 at 3.94 Å).

![](figures/fig4b_cliff_mols.png)

Two cliff pairs (`ASAP-0008364`/`ASAP-0008358`, $\Delta = 2.07$; `ASAP-0028899`/`ASAP-0031921`, $\Delta = 1.91$) are pure stereoisomers (achiral Tanimoto = 1.0). All 2D models predict $\Delta = 0.00$, and Boltz-2 also fails to separate them ($\Delta = -0.06$ and $-0.18$).

## Limitations

- SARS-CoV-2 $`\text{M}^{\text{pro}}`$ is modeled as a 306-aa monomer rather than its native homodimer (where the opposite protomer's N-finger helps shape the S1 subsite) to keep co-folding latency practical.
- Covalent inhibitors were run without explicit Cys145 bond constraints; adding covalent constraints or filtering warheads before Stage 2 would remove the main Boltz-2 error mode.
- The scaffold test set has $n = 191$ (25 hits $\ge 7.0$), so small differences in top-10% enrichment between CatBoost and the 15-20% cascade have wide bootstrap CIs.

## Usage

```bash
pip install -r requirements.txt
python run_2d.py --out-dir outputs
python run_boltz.py --out-dir outputs
python analyze.py --out-dir outputs
```

## Layout

```text
src/data.py                Dataset download, CXSMILES dedup, splits, 2D/graph features
src/metrics.py             EF, BEDROC, AUROC, Spearman, bootstrap CIs
src/models_2d.py           Ridge, CatBoost ensemble, GINE-MPNN, ChemBERTa
src/boltz.py               Cached MSA, chunked Boltz-2 runner, gemmi pocket contacts
src/cascade.py             Cascade policies, Pareto frontier, activity cliffs
src/plots.py               Matplotlib figures
run_2d.py                  Stage 1 CLI
run_boltz.py               Stage 2 CLI
analyze.py                 Evaluation and plots
figures/                   Saved result figures
```
