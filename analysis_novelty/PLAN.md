# ADAPTATIONS TO THE PLAN — 2026-12-30 (supersede the sections they name)

These follow from reading the two source papers instead of assuming
(SigmaDock, arXiv:2511.04854; PoseBusters, arXiv:2308.05777v3). They override the
"user decisions locked" table and Workstreams B1/B4/B5 below; everything else stands.

| # | Was | Now | Evidence |
|---|---|---|---|
| A1 | Per-model reference sets; SigmaDock = PDBbind general ∪ refined **minus core** | **One shared baseline: PDBbind General v2020** (key `v2020`) for both models. DiffDock-L's train+val (17,347 IDs, key `diffdock_train`) is kept as a sensitivity reference only | PoseBusters Fig. 4: "all chains in the PDBBind General Set v2020". SigmaDock Sect. 3.1: "PDBBind(v2020) … 19,443 … as our training set" (all of it; the core-subtraction came from a config default the paper does not mention). PoseBusters Table 2 lists a 17,347-complex training set, matching our DiffDock count |
| A2 | Global axis = MMseqs2 max `pident` at `qcov>=0.5` | **PoseBusters-exact identity** (primary): Smith–Waterman, BLOSUM62, gap −11/−1, identity = exact matches / **query length**, max over **all** chains of the test protein vs all reference chains. MMseqs2 `pident` is kept as `global_pident_mmseqs` and is used only to nominate candidates | PoseBusters Sect. 2.4 (verbatim definition in `scripts/pb_identity.py`) |
| A3 | Bins "[0,30], (30,90], (90,100]" | Same bins, now also applied to pocket identity (quantile terciles collapse: ~25% of pocket values are 0 and >33% are 100). Terciles kept for ligand Tanimoto | PoseBusters Fig. 4 |
| A4 | v2020 index "INDEX_general_PL.2020" + refined + core required from the user | Only the free **v2020R1** index (19,037 IDs, all released ≤2019) was available. The 371 DiffDock-timesplit IDs absent from it (complexes dropped by PDBbind v2024, but certainly in v2020) are restored → **19,408 IDs vs 19,443**. Core is not removed | `build_reference_sets.py --restore-dropped-from-timesplit`; flagged `exact=false` in `reference_sets.json` |
| A5 | Env overlay `envs/analysis-novelty.yml` | Merged into `envs/analysis.yml` (pins unchanged); one `conda env create` | user request |
| A6 | Stale-contradiction note: "PoseBusters train–test split sentence is from an old draft" | **Retracted.** SigmaDock's paper itself says "intended PoseBusters train-test split" (= PDBbind v2020 train, PoseBusters test). The thesis wording is defensible; the *fair-comparison-with-DiffDock* claim is not (SigmaDock footnote 9 excludes DiffDock-L precisely because it trained on more) | SigmaDock Sect. 3.2 fn. 9, App. J.1 |

## Known mismatch (must go in the methods)
Our PoseBusters-exact identity on the 308 SigmaDock-evaluated complexes gives bins
**116 / 57 / 135** (SigmaDock bins 30/95) and 116 / 52 / 140 (PoseBusters bins 30/90).
SigmaDock's Table 4 reports **109 / 76 / 123** for (0,30], (30,95], (95,100]. SigmaDock does not
define its similarity measure (and uses 95, not 90, as the upper cut — it likely follows AF3's
Extended Data Fig. 4c), so the gap cannot be closed from the papers. One plausible cause is that
PoseBusters/SigmaDock compare against sequences of the PDBbind *structure files* (resolved residues
only) whereas we use full SEQRES; we have no PDBbind structure files to test that. State the
discrepancy; do not claim to reproduce SigmaDock's stratification.

## Status
- [x] A (env, MMseqs2 in WSL, staging)   [x] B (all three axes, joined table)
- [x] C1 gate, C2 bins, C3 continuous    [ ] C4 controlled-null write-up
- [ ] D (Direction 1)   [ ] E (PoseBusters-validity 27% reconciliation; §5.3 correction)

## Result of the C1 gate (decides the story) — see README.md for the numbers
Accuracy trends with protein/pocket similarity for **SigmaDock only**; MIRA is flat for both.
DiffDock-L shows no protein-novelty accuracy trend (so its flat MIRA is *uninformative* on
this axis) but a significant, unexpected accuracy *decrease* with ligand similarity.

---

# Calibration vs. Training-Set Novelty — Workshop Paper Analysis Plan

## Context

The completed MPhil thesis (`report/report.pdf`) establishes three independent axes of docking
model quality — point accuracy, physical validity, posterior calibration — and shows RMSD
leaderboards report only the first. Two gaps block it from being a standalone 8-page workshop
paper (deadline **2027-02-01**):

1. **MIRA is not connected to any quantity the docking field already uses.** A docking reviewer
   has no handle on a metric motivated from simulation-based inference.
2. **"Miscalibration is structural, not a benchmark artefact" is argued categorically** (across
   datasets, families, samplers) rather than against a continuous axis.

This plan closes both. **Direction 1** reframes coverage as the *recall* half of a
precision–recall decomposition and argues recall is not estimable in docking because the
reference is a single crystal pose. **Direction 3** replaces the categorical robustness axis with
a continuous training-set-novelty axis, targeting:

> *Accuracy degrades on unfamiliar targets while posterior coverage does not widen — the model
> becomes less accurate without becoming less confident.*

Both are re-analysis of samples already on disk. No inference re-runs. Direction 2 (co-folding /
Boltz-2 on GPU) is **out of scope** — confirmed with the user.

Constraints: CPU-only Windows laptop, WSL Ubuntu available, no CSD3, data under OneDrive.
Target: **8-page workshop**, both directions get full treatment.

---

## Findings this session (verified, not assumed)

These supersede §8 and §10 of `Workshop_Analysis_Plan.md`.

### SigmaDock's training set — resolved

`sigmadock/src/sigmadock/config.py:221-223` and the config actually used by `slurm/train.sh`
(`sigmadock/conf/training/slurm.yaml`) both set:

```
train_exps: [pdbbind-general, pdbbind-refined]
val_exps:   [pdbbind-core]
test_exps:  [posebusters, astex]
```

`sigmadock/conf/datasets.yaml` resolves these to **plain directory globs** over
`pdbbind/general-set/` and `pdbbind/refined-set/`. There is **no split file, no time split, and
no blacklist** at training time — `blacklist` exists only in `scripts/sample.py` /
`conf/sampling/base.yaml` (sampling only). The `torch.utils.data.random_split` branch at
`sigmadock/src/sigmadock/data.py:665` is dead code here because `val_datafront` is set.

⇒ SigmaDock's training set is **all of PDBBind general ∪ refined, minus core**, bounded by the
PDBBind release date (v2020 ⇒ ≤2020).

**Correction needed in the paper.** `report/report.pdf` §5.3 states SigmaDock was trained on
"the PDBBind train–test split (19k complexes) *for a fair comparison with the original
DiffDock*". The repo config does **not** reproduce DiffDock's 16,379-ID timesplit train — it
globs the whole general+refined tree. The comparability was an *intent*; whether the training
cluster's `data_dir` held a pre-filtered PDBBind cannot be determined from the repo. The paper
must say what the config does, and flag the rest as unverifiable.
(The "PoseBusters train–test split" sentence flagged in `Workshop_Analysis_Plan.md` §8 does
**not** appear in `report/report.pdf` — it is from an older draft. No contradiction to resolve.)

### DiffDock-L's training set — resolved

`diffdock/default_inference_args.yaml` → `model_dir: ./workdir/v1.1/score_model` = DiffDock-L.
From the paper (`Papers/2402.18396v1.pdf`):

- PDBBind timesplit train (16,379) + val (968).
- **BindingMOAD**, restricted to complexes "from the same binding protein domains as those seen
  in PDBBind training and validation sets and released before 2019" (p.7); ~+52% data points.
- **van der Mers synthetic augmentation** (App. B.2): sidechains from unliganded proteins used as
  surrogate ligands, drawn from the `pdb_2021aug02` snapshot. **No date filter stated in B.2**,
  though Table 2's footnote (p.19) claims a **December 2018 training cutoff**.

**Key enabling fact:** `diffdock/data/splits/MOAD_generalisation_splits.pkl` contains **ECOD
domain names, not PDB IDs** — `{'PDBBind': 346, 'val': 89, 'test': 90}`. Combined with the p.7
restriction, this means **MOAD added no new protein domains to DiffDock-L**; it densified domains
already in PDBBind train/val. So PDBBind train+val is a defensible *protein*-novelty reference
for DiffDock. MOAD *does* add new **ligands**, so the ligand axis is the asymmetric one.

### Consequence

Neither model's training data reaches 2021. The **PoseBusters benchmark (2021+) is cleanly held
out for both**, independent of which PDBBind version SigmaDock used. The novelty axis is
therefore about *similarity*, not leakage.

### Environment / data state

- Repo is `SigmaDock-DiffDock-Eval/`; branch **`analysis/novelty-vs-calibration` already exists
  and is checked out**, working tree clean. No `.git` at `Project/` root.
- `conda` present; **no `analysis` env yet**. WSL Ubuntu 2 present (stopped) — the only viable
  route for MMseqs2, which has no Windows conda build.
- `analysis_calib_similarity/` sits at `Project/` root, **outside the repo and untracked**.
  `per_complex_table.csv` = 3,079 data rows across the 10 (model, dataset, config) cells.
- PoseBusters layout confirmed: `Data_raw/posebusters_benchmark_set/<ID>/<ID>_protein.pdb`
  + `<ID>_ligand.sdf`, 430 dirs.
- Both models store `poses/` per config (SigmaDock: `sigmadock_pb_sde/results/posebusters/<cfg>/poses`).
- **No raw symRMSD `distances_*` arrays exist** — only `tarp_fractions_symrmsd_K10.npy` (N×10)
  and `mira_scores_symrmsd.npy`. `group_eval/distances_{translation,rotation,torsion}.npy` are
  (N, 40) and exist for all four SigmaDock configs but only DiffDock's default. This constrains
  Direction 1 (see Workstream D).
- `pdftotext` is on PATH (used to read the thesis); no `pypdf`.

### User decisions locked

| Decision | Choice |
|---|---|
| Scope | Directions **1 + 3 only**; no GPU |
| Venue | **8-page** workshop |
| Reference sets | **Per-model, with the true PDBBind v2020 index** |
| Similarity axes | Global seq. identity + pocket-restricted identity + ligand ECFP4 Tanimoto |
| van der Mers | Methods caveat only, no extra computation |
| MOAD ligands | PDBBind-only ligand reference, asymmetry documented |

---

## Workstream A — Environment and data staging

**A1. Create the analysis env exactly as the README specifies** (reproducibility is the point):

```bash
conda env create -f envs/analysis.yml
conda run -n analysis pip install -e .
conda run -n analysis python -m ipykernel install --user --name analysis \
  --display-name "Docking (analysis)"
```

`envs/analysis.yml` pins rdkit 2025.09.6 / spyrmsd 0.9.0 / posebusters 0.6.5 and already has
prody and biopython. **Do not edit it** — the thesis figures depend on those pins.

**A2. Add the novelty-only extras in a separate, tracked file** `envs/analysis-novelty.yml`
(a pip-requirements overlay installed into the same `analysis` env), so the thesis env stays
byte-identical:

- `scikit-learn`, `statsmodels` (partial correlation, bootstrap regression)
- `pingouin` *or* a hand-rolled partial-Spearman — prefer hand-rolled to avoid a heavy dep
- `pyarrow` (parquet for the joined table)

**A3. MMseqs2 in WSL.** Install into a WSL conda env (`conda install -c bioconda mmseqs2`) or use
the static binary. Record the exact version in `envs/analysis-novelty.yml` as a comment, and have
the driver script shell out via `wsl mmseqs ...` with Windows→WSL path translation in one helper.

**A4. Stage data off OneDrive.** `Data_raw/DiffDock/` is 294k files and already timed the sandbox
out. Copy only what is needed into a plain local folder (`%LOCALAPPDATA%` or `C:\work\docking`):
all `metrics/` trees (a few MB), the splits directory, and the PoseBusters structures. Leave
`poses/` on OneDrive until Workstream D actually needs it. Script this as
`analysis_novelty/scripts/stage_data.py` with the source root as an argument.

**A5. Move the existing analysis into the repo.** Relocate
`Project/analysis_calib_similarity/{build_per_complex_table.py,per_complex_table.csv}` to
`SigmaDock-DiffDock-Eval/analysis_novelty/` so the whole pipeline is version-controlled on the
branch. Keep the CSV out of git if it regenerates deterministically; commit the script and a
checksum.

---

## Workstream B — Reference sets and the similarity axes

New package: `analysis_novelty/`, mirroring the style of `eval_diffdock/`.

### B1. Build the two reference ID sets — `build_reference_sets.py`

| Model | Reference set | Source |
|---|---|---|
| **DiffDock-L** | `timesplit_no_lig_overlap_train` (16,379) ∪ `timesplit_no_lig_overlap_val` (968) = **17,347** | `diffdock/data/splits/` — local |
| **SigmaDock** | PDBBind v2020 **general ∪ refined, minus core** | **`INDEX_general_PL.2020` — NOT local** |

**Blocking dependency.** The user chose the true PDBBind index. `INDEX_general_PL.2020` (and
`INDEX_refined_data.2020`, `INDEX_core_data.2016`/`CoreSet.dat`) must be supplied — PDBBind-plus
registration is gated. The script takes `--pdbbind-index <path>` and:

- If supplied: parse to the exact ID set; assert |general| ≈ 19,443 and log the real count.
- If absent: **fail loudly** with the fallback printed, and only proceed with
  `--allow-timesplit-fallback`, which uses `timesplit train ∪ val ∪ test` (17,710) as a
  documented approximation of "PDBBind minus core minus preprocessing failures". The fallback
  differs from DiffDock's set by only the 363 test IDs, so it must be labelled as such in any
  figure caption.

Emit `reference_sets.json` recording, per model: the ID list, its provenance, the count, and a
`caveats` field (vdM non-enumerability for DiffDock; PDBBind-version uncertainty for SigmaDock).
This file is the audit trail the methods section cites.

### B2. Test-side sequences and pockets — `extract_test_receptors.py`

For each of the 430 `Data_raw/posebusters_benchmark_set/<ID>/` dirs (and the 322 PDBBind test
complexes from `Data/PDBBind_processed.tar.gz` for the DiffDock-PDBBind cell):

1. Parse `<ID>_protein.pdb` with Biopython. Extract the sequence **from ATOM records**, not
   SEQRES — this makes the residue↔sequence-position mapping exact and avoids needing SIFTS.
2. Load `<ID>_ligand.sdf`; mark every receptor residue with a heavy atom within **5 Å** of any
   ligand heavy atom as a pocket residue. Record 0-based positions into the extracted sequence.
3. Keep the **ligand-contacting chain(s)** only. Where the pocket spans chains, emit one FASTA
   record per contacting chain and take the max over chains downstream.
4. Write `test_receptors.fasta` + `test_pocket_positions.json`.

Reuse `molcalib/io.py` for SDF loading so the RDKit handling matches the rest of the repo.

### B3. Training-side sequences — `fetch_train_sequences.py`

Download `pdb_seqres.txt.gz` from wwPDB **once, on the laptop** (RCSB is outside the sandbox's
egress allowlist). Filter to the reference ID sets, keep protein entities only, write
`train_receptors_{diffdock,sigmadock}.fasta`. Cache the raw download and record its date —
`pdb_seqres` is a moving file and the paper must state when it was pulled.

### B4. Sequence search — `run_mmseqs.py`

```
mmseqs easy-search test_receptors.fasta train_receptors_<model>.fasta hits.m8 tmp \
  --min-seq-id 0 -s 7.5 -a --max-seqs 2000 \
  --format-output "query,target,pident,qcov,tcov,alnlen,evalue,qstart,qend,tstart,tend,qaln,taln"
```

- `-a` and the `qaln`/`taln` columns are required for B5 — do not drop them.
- **Global identity** = max `pident` per query, filtered at **`qcov >= 0.5`**. Without the
  coverage filter a 100% hit over 15 residues wins the max and poisons the axis.
- Self-hits: a PoseBusters ID can share a PDB entry prefix with nothing in PDBBind (different
  era), but assert no query ID appears in the reference set and log if it does.
- Runtime: minutes on CPU for ~430 × 17k.

### B5. Pocket-restricted identity — `pocket_identity.py`

For each query's best hits, walk the `qaln`/`taln` backtrace, map each aligned query column to its
sequence position via `qstart` plus the running gap count, and compute identity **over only the
pocket positions from B2**. Define:

- `pocket_pident` = identity over aligned pocket positions
- `pocket_cov` = fraction of pocket positions that are aligned at all

Take the max `pocket_pident` over targets subject to `pocket_cov >= 0.5`. Report both; an
unaligned pocket is a *more* novel pocket, and silently dropping those biases the axis.

This is the cheap answer to the DockGen objection (Corso et al. 2024, Fig. 2A: near-identical
pockets at 22% global identity) without any structural alignment.

### B6. Ligand novelty — `ligand_novelty.py`

PoseBusters IDs are `<PDBID>_<CCD>` (e.g. `5S8I_2LY`), so test ligands are already identified by
chemical component. For the training side, fetch the nonpolymer component IDs for the reference
PDB entries via the RCSB batch/GraphQL API (on the laptop), resolve SMILES from the CCD
dictionary (`Components-smiles-stereo-oe.smi`), and compute **max ECFP4 (r=2, 2048-bit) Tanimoto**
per test ligand with RDKit.

Filter out crystallisation additives and buffers using the PoseBusters/PDBBind common-artefact
list, otherwise glycerol and sulfate dominate the reference set.

**Documented asymmetry:** DiffDock-L also saw MOAD ligands, which are excluded here, so
DiffDock's ligand-novelty values are an **upper bound**. Protein novelty is the primary axis;
ligand novelty is secondary. State this in the methods, not a footnote.

### B7. Join — `build_novelty_table.py`

Left-join the three axes onto the relocated `per_complex_table.csv` on `(model, complex)`, since
the reference set is per model. Preserve the existing hard-won join discipline: **join on complex
name, never array index** (lengths differ within a config — DiffDock torsion 294/305, PDBBind K10
321/322, SigmaDock rmsds 307 vs names 308). Normalise SigmaDock names
(`5SAK_ZRY::5SAK_ZRY_ligands` → `5SAK_ZRY`) exactly as `build_per_complex_table.py` already does.

Assert: every row gets a novelty value or is explicitly logged as missing; no silent NaN.

---

## Workstream C — Direction 3: coverage vs novelty

`analysis_novelty/notebooks/novelty_vs_calibration.ipynb` + a scripted
`run_direction3.py` that writes the numbers the notebook plots (so figures are reproducible
headlessly).

**C1. Run the accuracy check FIRST.** Regress `top1_success` on each novelty axis. The
accuracy–novelty trend is not universally reproduced; if the accuracy curve is flat here, "MIRA is
flat too" says nothing and the framing must change before any MIRA plot is made. This gate
decides the paper's story — do not skip it.

**C2. Binning.** `[0,30]`, `(30,90]`, `(90,100]` to overlay PoseBusters Fig. 4. **Check counts
before committing** — the 0–30% bin is routinely too thin; widen and say so if it is.

**C3. Continuous statistics.**
- Bootstrapped Spearman of per-complex `mira_symrmsd` against each axis (BCa intervals).
- Partial Spearman controlling `n_rot_bonds` and ligand heavy-atom count — both already in the
  table or trivially derivable.
- Per-manifold breakdown using `mira_{translation,rotation,torsion}`: available for **all four
  SigmaDock configs** but only DiffDock's default. Present the SigmaDock sweep as the main result
  and DiffDock's default as corroboration; do not imply DiffDock coverage it does not have.

**C4. The control that makes a null interpretable.** Compute top-1 accuracy on the *identical*
bins and complexes. If accuracy trends significantly and MIRA does not, the null is *controlled*
rather than underpowered. **Report the minimum MIRA slope the bootstrap could have detected** —
without this the null is not publishable.

**C5. Directional honesty about axis noise.** A noisy novelty axis attenuates a true trend toward
flat. So sequence identity suffices to support "calibration degrades with novelty" (signal
surviving noise is real) but **not** "calibration is independent of novelty". The pocket axis
(B5) is what lets the null be claimed; run the global axis first and let the result's direction
decide how hard to lean on the pocket axis.

---

## Workstream D — Direction 1: coverage as recall

`analysis_novelty/notebooks/precision_recall_frame.ipynb`.

**D1. Three argument layers** (mostly prose, backed by existing arrays):
- (a) `recall@k` curves from `rmsds.npy`; correlate the oracle gap against MIRA across configs.
- (b) **The estimability argument** — Sajjadi (2018) / Kynkäänniemi (2019) estimate recall against
  a *reference sample set*; docking has one crystal pose, so manifold-recall is not estimable
  while precision is (`frac_poses_sub2`, already computed). This asymmetry is the paper's framing
  contribution.
- (c) Calibration–sharpness (Gneiting, Balabdaoui & Raftery 2007): maximise sharpness subject to
  calibration. Tuning on top-1 optimises sharpness with no calibration constraint.

**D2. The per-complex test — the real result, and currently missing.** The cross-config table
already orders monotonically for SigmaDock (MIRA 0.653→0.675 as precision 58.3%→46.4%, top-1
barely moving). The within-config, per-complex version is the actual test and is immediately
runnable from the joined table.

**D3. The precision–recall curve figure needs new computation.** Plotting coverage against median
credible-ball radius requires the per-sample distances `d(c, y_j)`, and **those are not stored for
symRMSD** — only the collapsed `tarp_fractions_symrmsd_K10.npy`. Two tiers:

- **Tier A (free, do first):** use `group_eval/distances_{translation,rotation,torsion}.npy`
  (N, 40), which exist for all four SigmaDock configs and DiffDock's default. Gives a genuine
  precision–recall curve *per manifold*.
- **Tier B (bounded CPU job, only if Tier A is not enough):** patch `molcalib/tarp.py` to
  optionally return the raw `d(c, y_j)` alongside the fractions, and re-run over `poses/` for the
  default configs only. ~305+308 complexes × K=10 centres × 40 samples of symRMSD. Parallelise
  over complexes with `N_WORKERS`; the 4 s spyrmsd timeout in `molcalib/distances.py` bounds the
  worst case. Validate by checking the recomputed fractions reproduce the stored
  `tarp_fractions_symrmsd_K10.npy` before trusting the distances.

**D4. Framing nuance to preserve.** SigmaDock dominates DiffDock on *both* axes simultaneously
(MIRA 0.653 vs 0.633 **and** precision 58.3% vs 40.8%). The trade-off is **within**-architecture;
a better architecture shifts the whole frontier outward. That is the thesis claim — architecture
sets the envelope, the sampler moves within it — given a geometry.

---

## Workstream E — Loose ends that block the write-up

**E1. Reconcile the PoseBusters validity definition.** `valid_ranks` in the JSON means *all*
checks pass → DiffDock default 36.4% top-1 valid, 20.7% valid-and-accurate, against the thesis's
27%. Dominant failures are the organic-cofactor checks
(`minimum_distance_to_organic_cofactors` 29, `volume_overlap_with_organic_cofactors` 16 per 40
poses), which the thesis figure likely excludes. The JSON holds only aggregate per-check counts,
so 27% cannot be recomputed from it — **re-derive from `poses/` with an explicit check subset**
and state which subset the paper uses. SigmaDock is unaffected (77.9% reproduces exactly).

**E2. Correct the training-data sentence** in §5.3 for the paper version, per the findings above.

**E3. Re-run DiffDock's `run_group_eval.py`** from `poses/` if the per-manifold × novelty
breakdown is wanted across DiffDock's sampler grid rather than just its default. CPU-feasible,
but only do this if C3 shows the manifold split carries the result.

---

## Critical files

| Path | Role |
|---|---|
| `SigmaDock-DiffDock-Eval/analysis_novelty/` | **new** — all work lands here |
| `envs/analysis.yml` | create env from this, **unmodified** |
| `envs/analysis-novelty.yml` | **new** — extras overlay |
| `molcalib/tarp.py`, `molcalib/distances.py` | patched only for Tier B (D3) |
| `molcalib/io.py`, `molcalib/prior.py` | reused as-is |
| `eval_diffdock/scripts/run_group_eval.py` | template for E3 |
| `diffdock/data/splits/timesplit_no_lig_overlap_{train,val}` | DiffDock reference set |
| `Project/analysis_calib_similarity/build_per_complex_table.py` | move into repo, extend |

---

## Verification

1. **Env:** `conda run -n analysis python -c "import molcalib, rdkit, posebusters, spyrmsd"` and
   assert `rdkit.__version__ == '2025.09.6'`.
2. **Regression gate — the whole plan rests on it.** Re-derive from the joined table and assert
   against the thesis: DiffDock sde_20 MIRA 0.633 / top-1 52.8%; SigmaDock ode_25 MIRA 0.653 /
   sde_25 0.661 / sde_10 0.675; group MIRA translation 0.6315 / rotation 0.6485 / torsion 0.6423.
   Any drift means the join broke. Make this a `pytest` file, not a notebook cell.
3. **Join integrity:** assert row counts per cell match the known 322/305×5/308×4, and that
   `7XPO_UPG` is the single SigmaDock omission in the 307-row RMSD block.
4. **MMseqs2 sanity:** inject a positive control — take one PDBBind training receptor, run it as a
   query, and assert it returns `pident == 100` at `qcov == 1.0` against itself.
5. **Pocket mapping sanity:** for a handful of complexes, assert the pocket residues recovered
   from the alignment backtrace match the residues identified geometrically in B2.
6. **Novelty axis sanity:** PoseBusters targets are 2021+, so the global-identity distribution
   should be broad, *not* concentrated at 100%. A spike at 100% means the coverage filter or the
   reference set is wrong.
7. **Direction 3 gate:** C1 must show a real accuracy–novelty trend before any MIRA null is
   written up.
8. **Figures regenerate headlessly:** `python analysis_novelty/run_direction3.py` and
   `run_direction1.py` reproduce every number in the notebooks.

---

## Open items

- **Blocking:** `INDEX_general_PL.2020` (+ refined/core index) must be supplied for the chosen
  per-model reference sets. The `--allow-timesplit-fallback` path exists but changes what the
  methods section can claim.
- Which PDBBind **version** SigmaDock's training `data_dir` actually held is unknowable from the
  repo; the paper states the config and bounds the uncertainty.
- van der Mers protein exposure for DiffDock-L is not enumerable — methods caveat, with the bias
  direction stated (unmeasured exposure makes targets look *more* novel, attenuating toward flat,
  i.e. against the hypothesis, which is the safe direction).
- Workshop venue still unnamed; 8 pages assumed.
