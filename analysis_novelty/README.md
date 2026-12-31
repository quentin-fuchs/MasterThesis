# analysis_novelty — does docking calibration track training-set novelty?

Re-analysis of samples already on disk (no inference re-runs) asking: **as a PoseBusters target
becomes less similar to a model's training data, does accuracy fall, and does posterior
calibration (MIRA) change with it?** Models: DiffDock-L and SigmaDock. Test set: PoseBusters v2
(305 / 308 evaluated complexes). The plan and its adaptation log are in [PLAN.md](PLAN.md).

## Headline results (default configs; full tables in `results/`)

Similarity axes are *similarity*, so ρ > 0 means "higher when the target is more familiar".

| | Axis | ρ vs top-1 success [95% CI] | ρ vs MIRA [95% CI] |
|---|---|---|---|
| **SigmaDock** (ode_25, n=308) | protein identity (PoseBusters) | **+0.17** [0.05, 0.27], p=0.003 | −0.04 [−0.15, 0.07], p=0.49 |
| | pocket identity | **+0.18** [0.06, 0.29], p=0.002 | −0.05 [−0.16, 0.06], p=0.40 |
| | ligand Tanimoto | +0.01 [−0.10, 0.11] | +0.08 [−0.03, 0.19] |
| **DiffDock-L** (sde_20, n=305) | protein identity | −0.04 [−0.15, 0.08], p=0.54 | −0.04 [−0.15, 0.08], p=0.53 |
| | pocket identity | −0.04 [−0.16, 0.07] | −0.09 [−0.20, 0.03] |
| | ligand Tanimoto | **−0.22** [−0.33, −0.11], p<0.001 | +0.12 [0.01, 0.23], p=0.04 (not BH-significant) |

PoseBusters bins on protein identity (`results/c2_bins.csv`, `figures/fig_c2_bins.png`):

| | [0,30] | (30,90] | (90,100] |
|---|---|---|---|
| SigmaDock top-1 / MIRA | 0.716 / 0.656 (n=116) | 0.885 / 0.659 (n=52) | 0.857 / 0.649 (n=140) |
| DiffDock-L top-1 / MIRA | 0.535 / 0.636 (n=114) | 0.588 / 0.641 (n=51) | 0.500 / 0.627 (n=140) |

Binned figures (2×2: top-1 / MIRA × DiffDock-L / SigmaDock; default configs), one per similarity axis in the forest plot:

- `figures/fig_c2_bins.png` — protein identity, PoseBusters bins [0,30] (30,90] (90,100]; `fig_c2_bins_sd95.png` — same axis, SigmaDock bins (30,95] (95,100]
- `figures/fig_c2_bins_pocket_pident.png` / `fig_c2_bins_pocket_pident_sd95.png` — pocket identity, PoseBusters / SigmaDock bins
- `figures/fig_c2_bins_ligand_tanimoto.png` — max ECFP4 Tanimoto, terciles of the per-complex distribution (tick labels give the numeric ranges; no scheme variant)

Error bars in `fig_c2_bins*.png` are **±1 bootstrap SE over complexes** (std of 500 bootstrap means, seed 42), the
same convention as every MIRA error bar in the thesis (`molcalib.mira.bootstrap_mira`) — **not 95% CIs**. The thesis
has no top-1 error bars, so the same estimator is applied to the 0/1 top-1 indicator. `results/c2_bins*.csv` hold
`top1_se`/`mira_se` and `*_lo`/`*_hi` = mean ∓ 1 SE; the earlier 95% intervals (Wilson for top-1, percentile
bootstrap for MIRA) remain as `top1_ci95_wilson_lo/_hi` and `mira_ci95_boot_lo/_hi` (≈ 1.9–2.0× wider).

**Reading.**
1. *SigmaDock:* accuracy rises with similarity (72% → 86–89% top-1) while MIRA does not move — the
   "less accurate without becoming less confident" pattern. The accuracy trend survives BH correction
   (p_bh = 0.04 / 0.03); the MIRA null is *controlled*: the 95% CI excludes |ρ| > ~0.15, and the
   minimum detectable |ρ| at 80% power is ≈ 0.16 (`mde_rho_80pct_power`).
2. *DiffDock-L:* no accuracy trend with protein/pocket novelty, so its flat MIRA says nothing about the
   hypothesis on those axes (the C1 gate fails for DiffDock). Accuracy *falls* as ligand similarity
   rises (0.65 → 0.54 → 0.40 across ligand-similarity terciles); this is **not** explained by ligand
   size or flexibility (partial ρ = −0.21 after controlling heavy-atom count and rotatable bonds).
   Unexplained — do not interpret yet.
3. Non-default sampler configs are exploratory. One survives BH across all 27 MIRA rows:
   DiffDock `sde_10` (a deliberately under-stepped sampler, 21% top-1), MIRA ρ = +0.23 with protein
   identity — calibration is *worse* on novel targets there.
4. With ~300 complexes a single test only excludes |ρ| ≳ 0.16. Effects smaller than that are not
   ruled out. Pocket identity is a noisier-than-it-looks axis (25% of complexes have no detectable
   homologue and get 0), which attenuates trends toward zero.

## What "similarity" means here (and where it differs from the papers)

All three axes compare a PoseBusters test complex with the **PDBbind General Set v2020** (the shared
baseline, key `v2020`; 19,408 IDs vs the real 19,443 — see caveats). A second reference
(`diffdock_train`, DiffDock-L's PDBbind train+val, 17,347 IDs) is computed for sensitivity and
appears as `*_dd` columns.

| Axis | Definition | Script |
|---|---|---|
| **`pb_identity`** (primary protein axis) | PoseBusters' own: Smith–Waterman (Biopython, BLOSUM62, gap −11/−1), exact matches ÷ *query length*, max over **all** chains of the test protein vs all reference chains (Buttenschoen 2024, Sect. 2.4 / Fig. 4). Candidates are nominated by an MMseqs2 search (E ≤ 10) and then re-aligned exactly (top 200 per chain). A query with no candidate gets 0 (`pb_has_hit=0`) | `pb_identity.py` |
| `pocket_pident`, `pocket_cov` | Pocket = receptor residues with any heavy atom ≤ 5 Å from a ligand heavy atom. Identity over *only* the aligned pocket residues, walked through the MMseqs2 `qaln/taln` backtrace; hit counts if ≥ 50% of the pocket is aligned; max over hits and contacting chains. No structural alignment | `pocket_identity.py` |
| `ligand_tanimoto` | Max ECFP4 (Morgan r=2, 2048 bit) Tanimoto between the docked ligand (`<ID>_ligand.sdf`) and every non-additive nonpolymer (≥ 6 heavy atoms; 43 crystallisation additives removed) in the reference entries, SMILES from RCSB | `ligand_novelty.py` |
| `global_pident_mmseqs` | Earlier measure (MMseqs2 `pident`, `qcov ≥ 0.5`); kept for comparison only | `pocket_identity.py` |

**Why PDBbind v2020 for both models** (read from the papers, not assumed): PoseBusters stratifies
against it; SigmaDock trained on all of it ("PDBBind(v2020) … 19,443 … as our training set", Sect. 3.1);
DiffDock-L trained on a subset of it plus BindingMOAD and synthetic van-der-Mers complexes, so v2020
slightly *over*states DiffDock-L's familiarity and omits MOAD ligands (its ligand novelty is an upper
bound). Neither model's data reaches 2021, so PoseBusters (2021+) is held out for both — the axis is
about similarity, not leakage.

## Layout

```
analysis_novelty/
  PLAN.md  README.md
  scripts/   stage_data.py  build_per_complex_table.py  build_reference_sets.py
             extract_test_receptors.py  fetch_train_sequences.py  run_mmseqs.py
             pb_identity.py  pocket_identity.py  ligand_novelty.py
             build_novelty_table.py  run_direction3.py
  data/      per_complex_table.csv   reference_sets.json   novelty_table.csv(.parquet)
             test_receptors*.fasta   test_pocket_positions.json   train_fastas/   novelty/
  results/   c1_*.csv  c2_bins.csv  c3_*.csv  run_direction3.log
  figures/   fig_c2_bins.png  fig_c3_forest.png
  tests/     test_regression_gate.py  test_novelty_axes.py
```

## Reproduce

Environment (once, from the repo root; MMseqs2 is the only non-conda dependency):
```bash
conda env create -f envs/analysis.yml
conda run -n analysis pip install -e .
python -m ipykernel install --user --name analysis --display-name "Docking (analysis)"
```
MMseqs2 has no Windows build; on Windows install the static binary in WSL
(`mmseqs-linux-avx2.tar.gz`, sha256 `36ce14bd…a860c9`, `mmseqs version` = `7a7ac874432c0cfead8e46ed43b76ce36347c3a5`)
and link it to `~/.local/bin/mmseqs`. On Linux use `conda install -c bioconda mmseqs2` and edit
`run_mmseqs.py`'s `wsl()` helper. Work in a plain local folder — the Project root is on OneDrive and
`Data_raw` is ~294k files. All commands use `python -I` (inputs are untrusted).

```bash
PY="python -I"; W=C:/work/docking                      # local, non-OneDrive working dir
$PY scripts/stage_data.py --src ../.. --dst $W         # metrics trees + PoseBusters set + splits (355 MB, no poses)
$PY scripts/build_per_complex_table.py --raw-root $W/Data_raw --out data/per_complex_table.csv

# reference sets — needs INDEX_general_PL.2020R1.lst from PDBbind (free account, "index" package)
$PY scripts/build_reference_sets.py --splits-dir ../diffdock/data/splits \
    --pdbbind-general <INDEX_general_PL.2020R1.lst> --restore-dropped-from-timesplit --out data/reference_sets.json

# test side
$PY scripts/extract_test_receptors.py --root $W/Data_raw/posebusters_benchmark_set \
    --out-fasta data/test_receptors.fasta --out-pockets data/test_pocket_positions.json \
    --out-all-chains-fasta data/test_receptors_allchains.fasta

# training side: wwPDB pdb_seqres snapshot (pulled 2026-12-30T12:51Z, sha256 1f89f105…ae87d6)
curl -fsSL -o $W/downloads/pdb_seqres/pdb_seqres.txt.gz https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz
$PY scripts/fetch_train_sequences.py --seqres $W/downloads/pdb_seqres/pdb_seqres.txt.gz \
    --reference-sets data/reference_sets.json --out-dir data/train_fastas --pulled-at 2026-12-30T12:51Z

# sequence search (WSL) — pocket search E<=1e-3 on contacting chains; PB-identity candidates E<=10 on all chains
$PY scripts/run_mmseqs.py --query data/test_receptors.fasta --train-dir data/train_fastas --work $W/mmseqs
$PY scripts/run_mmseqs.py --query data/test_receptors_allchains.fasta --train-dir data/train_fastas \
    --work $W/mmseqs --evalue 10 --tag _allchains
$PY scripts/run_mmseqs.py --positive-control --models v2020 --train-dir data/train_fastas --work $W/mmseqs

# axes
for r in v2020 diffdock_train; do
  $PY scripts/pb_identity.py --hits $W/mmseqs/hits_${r}_allchains.m8 --queries data/test_receptors_allchains.fasta \
      --targets data/train_fastas/train_receptors_$r.fasta --out data/novelty/pb_identity_$r.csv
  $PY scripts/pocket_identity.py --hits $W/mmseqs/hits_$r.m8 --pockets data/test_pocket_positions.json \
      --model $r --reference-sets data/reference_sets.json --out data/novelty/global_pocket_identity_$r.csv
done
$PY scripts/ligand_novelty.py fetch --reference-sets data/reference_sets.json --cache $W/downloads/train_ligands_ccd.json
$PY scripts/ligand_novelty.py score --reference-sets data/reference_sets.json --cache $W/downloads/train_ligands_ccd.json \
    --test-root $W/Data_raw/posebusters_benchmark_set --out-dir data/novelty

# DiffDock-L's actual training pool (PDBbind + BindingMOAD [+ van-der-Mers]); no pocket axis
$PY -I scripts/build_diffdock_full_reference.py fetch --work $W/dd_pool          # MOAD index (range request) + vdM list.csv, ~3 min
$PY -I scripts/build_diffdock_full_reference.py build --work $W/dd_pool --splits-dir $W/SigmaDock-DiffDock-Eval/diffdock/data/splits \
    --reference-sets data/reference_sets.json --seqres $W/downloads/pdb_seqres/pdb_seqres.txt.gz \
    --out-json data/dd_pool_reference.json --out-dir $W/dd_pool/fastas
$PY -I scripts/run_mmseqs.py --query data/test_receptors_allchains.fasta --train-dir $W/dd_pool/fastas --work $W/dd_pool/mmseqs \
    --models diffdock_pm diffdock_full --evalue 10 --tag _allchains
for r in diffdock_pm diffdock_full; do
  $PY -I scripts/pb_identity.py --hits $W/dd_pool/mmseqs/hits_${r}_allchains.m8 --queries data/test_receptors_allchains.fasta \
      --targets $W/dd_pool/fastas/train_receptors_$r.fasta --out data/novelty/pb_identity_$r.csv
done
$PY -I scripts/ligand_novelty.py fetch --reference-sets data/reference_sets.json --cache $W/downloads/train_ligands_ccd.json
$PY -I scripts/ligand_novelty.py score --reference-sets data/reference_sets.json --cache $W/downloads/train_ligands_ccd.json \
    --test-root $W/Data_raw/posebusters_benchmark_set --out-dir data/novelty
$PY -I scripts/run_dd_pool_analysis.py                                           # -> results/dd_pool_*.csv, figures/fig_dd_pool_bins.png

# join, analyse, test
$PY scripts/build_novelty_table.py --table data/per_complex_table.csv --novelty-dir data/novelty --out data/novelty_table.csv
$PY scripts/run_direction3.py
pytest analysis_novelty/tests -q          # from the repo root; 18 tests
```
Network steps (`pdb_seqres`, RCSB GraphQL) use `curl` — the conda Python lacks the local CA bundle.

## Tests (the gates that must stay green)
- `test_regression_gate.py` — the joined table reproduces the thesis: DiffDock sde_20 MIRA 0.633 / top-1 52.8%;
  SigmaDock ode_25 / sde_25 / sde_10 MIRA 0.653 / 0.661 / 0.675; group MIRA 0.6315 / 0.6485 / 0.6423;
  row counts 322 / 305×5 / 308×4; `7XPO_UPG` is the only SigmaDock omission. **If this fails the join broke.**
- `test_novelty_axes.py` — PoseBusters identity (self = 100, normalised by query length, `X` = mismatch),
  pocket backtrace with gaps/offsets, no PoseBusters ID inside any reference set, identity distribution is
  broad (no spike at 100). The MMseqs2 positive control (a training chain must return itself at 100% / full
  coverage) runs via `run_mmseqs.py --positive-control`.

## Caveats and open items — read before writing this up
1. **SigmaDock/PoseBusters bin counts are not reproduced.** Ours: 116 / 57 / 135 (bins 30/95) vs SigmaDock
   Table 4's 109 / 76 / 123. SigmaDock does not define its measure. A plausible cause is that the papers
   align against PDBbind *structure-file* sequences (resolved residues only) while we use full SEQRES; no
   PDBbind structures were available to test this. Do not claim to reproduce their stratification.
2. **The v2020 reference is reconstructed**: the free v2020R1 index (19,037) + 371 timesplit IDs that
   v2024 dropped = 19,408 vs 19,443 (35 missing). Core set not removed (the SigmaDock paper trains on all
   19,443). `reference_sets.json` marks it `exact=false`. Which release SigmaDock's cluster `data_dir`
   actually held is not recoverable from the repo.
3. **DiffDock-L's real training data is larger**: it also saw BindingMOAD (restricted to PDBbind's protein
   domains — verified against `MOAD_generalisation_splits.pkl`, which holds ECOD domains) and van-der-Mers
   synthetic complexes (not enumerable). Ligand novelty for DiffDock-L is an upper bound.
4. **Test sequences are ATOM-derived, training sequences are SEQRES.** Unresolved training residues count as
   matches only if present in the query, so this can only lower, not raise, identity slightly.
5. **Ligand reference is a superset** of the PDBbind ligand (all non-additive nonpolymers in the entry), so
   ligand novelty is conservative for the PDBbind-only baseline.
6. **No candidate => identity 0 (a floor).** ~12% of complexes (PB identity) / 25% (pocket) have no detectable
   homologue (flags: `pb_has_hit`, `pocket_has_hit`). An exhaustive audit
   (`scripts/audit_pb_identity_exhaustive.py`: every test chain vs all 42,862 v2020 chains, no MMseqs2 step)
   on all 53 no-hit complexes plus 25 random others found: the candidate search is exact above 30% (23/25
   random complexes agree within 0.5 pt; the 2 that differ are 21.3->24.4 and 11.3->24.7), **no complex
   changes bin** (0/78), and the true identity of the 53 "no-hit" complexes is 3-25%, not 0. Substituting the
   exhaustive values moves the key Spearman rhos by <= 0.03 (SigmaDock top-1 +0.168 -> +0.177, MIRA -0.040 ->
   -0.059; DiffDock -0.035 -> -0.047 and -0.036 -> -0.064). Bin analyses are unaffected; for the continuous
   analyses treat identity < 30 as "unranked" or re-run the exhaustive step on all complexes with identity < 30.
7. **Multiplicity.** Raw p-values are in the tables; `p_bh` is BH over *all* rows of a table, which is
   conservative (configs of one model are not independent). Treat the two default configs as the primary
   analysis.
8. **Not done:** C4 (written-up controlled null), Direction 1 (precision–recall framing), Workstream E
   (PoseBusters-validity 27% reconciliation; correcting thesis §5.3).

## Provenance
`pdb_seqres.txt.gz` pulled 2026-12-30T12:51Z (sha256 `1f89f105110f955091ed583022d20611df2e510f41cbf17527ca202257ae87d6`);
PDBbind `INDEX_general_PL.2020R1.lst` (README dated 2025-08-04); RCSB GraphQL ligand cache pulled 2026-12-30;
RDKit 2025.09.6, Biopython 1.89, SciPy 1.15.3; bootstrap seed 20261230 (4000 BCa resamples; partial ρ: 1500
percentile resamples; C2 bin error bars: ±1 bootstrap SE, 500 resamples, seed 42, thesis convention; the 95% CI
columns use 2000 percentile resamples).
