# Status — what is done, what is left (written 2026-12-30)

Workshop paper deadline: **2027-02-01** (≈ 5 weeks). Scope: Directions 1 (coverage as recall) and 3 (calibration vs
training-set novelty), CPU only. Branch `analysis/novelty-vs-calibration` in `SigmaDock-DiffDock-Eval/`.
Initial commit made 2026-12-31 (scripts, tests, docs, `data/` incl. `train_fastas/`, `results/`, `figures/`).
Not pushed.

Companion files: [RESULTS.md](RESULTS.md) (numbers + interpretation), [README.md](README.md) (definitions, reproduce
commands, caveats), [PLAN.md](PLAN.md) (approved plan + adaptation log).

## Done

**Research (read, not assumed)**
- SigmaDock trained on all of PDBbind v2020 (19,443); DiffDock-L on PDBbind train+val (17,347) + BindingMOAD + synthetic
  van-der-Mers data. PoseBusters stratifies by identity to PDBbind v2020. Neither model's data reaches 2021.
- PoseBusters' exact identity definition and bins; SigmaDock's bins and how they differ; literature context
  (Runs N' Poses, PoseX).
- Thesis §5.3 "fair comparison with DiffDock" is contradicted by SigmaDock's own paper (fn. 9, App. J.1).

**Environment and data**
- `analysis` conda env from `envs/analysis.yml` (extras merged in, pins unchanged), kernel registered, MMseqs2 in WSL
  (versions/checksums in `envs/analysis.yml` and README). Data staged to `C:\work\docking` (not in the repo).
- Reference sets: shared **v2020** (19,408 reconstructed IDs) + `diffdock_train` (17,347) for sensitivity.

**Pipeline (all scripts in `scripts/`, 18 pytest tests passing)**
- Per-complex table (thesis numbers reproduced), receptor/pocket extraction, training sequences, MMseqs2 search with
  positive control, PoseBusters-exact identity, pocket identity, ligand ECFP4 novelty, joined `data/novelty_table.csv`.
- C1 (accuracy gate), C2 (bins; PoseBusters and SigmaDock schemes, all three axes), C3 (BCa Spearman, partial ρ,
  per-manifold, detection limits). Figures in `figures/` (bin figures use ±1 bootstrap SE, thesis convention).

**Validation**
- Exhaustive identity audit (no MMseqs2 step) — exact above 30%, no bin changes, floor effect for the 53 no-hit
  complexes (ρ shifts ≤ 0.03). Fisher/permutation tests on the middle-vs-top bin dip (noise). DiffDock-L re-measured
  against its own train+val subset (no change).

**Main findings**
- SigmaDock: accuracy rises with protein/pocket similarity (ρ ≈ +0.17), MIRA flat (ρ ≈ −0.04), in all four sampler
  configs for MIRA, in two of four for accuracy.
- DiffDock-L: no accuracy trend on protein/pocket similarity (gate fails); accuracy *falls* with ligand similarity;
  its true training set (MOAD + synthetic) is not measured, so its novelty axis is unreliable.

## Open questions raised today (not resolved)
1. **Is DiffDock-L's flat curve "robust" or "unmeasured exposure"?** (MOAD sequences/pockets within the PDBbind
   domains and the vdM apo-homologue pool are not enumerable here.)
2. **Why does DiffDock-L do worse on test ligands that are identical to a training ligand (0.38 vs 0.60)?** Hypothesis:
   blind-docking site-selection errors. Untested.
3. **Why do our SigmaDock bin counts (116 / 57 / 135) not match the paper's (109 / 76 / 123)?** SEQRES vs structure
   sequences? Unresolved.

## Left for tomorrow (suggested order)

1. **Decide the paper's framing** (5 min, user): SigmaDock-led (clean reference), DiffDock-L as "reference set not fully
   known" — see RESULTS.md §5.5.
2. **Test the blind-docking hypothesis** (~1 h): for DiffDock-L (and SigmaDock) compute centroid distance between the
   rank-1 pose and the crystal ligand from `poses/` (on OneDrive: `Data_raw/DiffDock/...`, `Data_raw/SigmaDock/.../poses`,
   copy only what is needed), split failures into "wrong site" (> ~4 Å) vs "right site, wrong pose", and recompute
   the ligand-similarity result.
3. **Joint model for the correlated axes** (~1 h): `top-1 ~ protein identity + ligand Tanimoto (+ size, flexibility)`
   (logistic) and partial ρ of each axis controlling the other (protein–ligand ρ = −0.30). Needed before saying
   anything about the ligand axis.
4. **C4 write-up** (~1 h): the controlled-null paragraph for SigmaDock (effect-size bound, minimum detectable ρ ≈ 0.16),
   plus decide how to present sampler configs.
5. **Finish the identity axis** (~25 min compute): run `scripts/audit_pb_identity_exhaustive.py` generalised to all
   complexes with identity < 30 (or use its CSV for the 53 no-hit + 2 corrected), merge into `pb_identity`, re-run
   `build_novelty_table.py` and `run_direction3.py` (×2 bin schemes, ~5 min each). While at it: shrink the x-label
   font on the bin figures (labels nearly touch).
6. **Direction 1** (coverage as recall; plan Workstream D): per-complex within-config test of MIRA vs precision,
   `recall@k` curves, Tier A precision–recall curves from `group_eval/distances_*.npy` (exist for all four SigmaDock
   configs and DiffDock's default), the estimability argument (single crystal pose ⇒ recall not estimable), framing
   nuance that SigmaDock dominates DiffDock on both axes.
7. **Workstream E loose ends**: reconcile the PoseBusters-validity 27% (thesis) vs 36.4% / 20.7% valid-and-accurate
   (JSON `valid_ranks` = all checks pass; thesis probably excludes organic-cofactor checks) — re-derive from `poses/`
   with an explicit check subset; correct thesis §5.3; optionally re-run DiffDock's `run_group_eval.py` for the
   sampler grid if the per-manifold split matters.
8. **Housekeeping**: ~~commit the branch~~ (done 2026-12-31; `data/` tracked incl. the 24 MB `train_fastas/`, because the
   `pdb_seqres` snapshot they came from cannot be re-downloaded; large raw downloads stay in `C:\work\docking`); write the methods
   caveats (reconstructed v2020, DiffDock-L's unmeasured data, SEQRES vs structure sequences, error-bar convention).

## Optional / only if time
- Pose-aware similarity (SuCOS-pocket as in Runs N' Poses): needs PDBbind structure files we do not have.
- A clean DiffDock (PDBbind-only) comparison: needs a GPU re-run, out of scope — quote the SigmaDock paper's numbers
  (16 / 42 / 51% top-1 by bin) as an external reference line instead.
- Obtain BindingMOAD entries (public listing) + ECOD domain map to measure DiffDock-L's MOAD exposure.
- Try SEQRES-query and structure-sequence variants to see whether the SigmaDock bin counts can be reproduced.

## How to resume
```bash
cd SigmaDock-DiffDock-Eval/analysis_novelty
PY=C:/Users/quent/anaconda3/envs/analysis/python.exe
$PY -m pytest ../analysis_novelty/tests -q        # from the repo root: must be 18 passed
$PY -I scripts/run_direction3.py                  # regenerates results/ and figures/ (~5 min); add --bin-scheme sd95 --tag _sd95
```
Working data lives in `C:\work\docking` (staged metrics, PoseBusters set, `pdb_seqres` snapshot, MMseqs2 hits,
RCSB ligand cache). If it is gone, README "Reproduce" rebuilds it. The scratchpad in `%TEMP%` is not durable.

---

## Addendum (2026-12-30, evening): DiffDock-L's real training set — verified from the shipped weights

Source: `score_model/model_parameters.yml` inside the official `diffdock_models.zip`
(GitHub release v1.1, 129.8 MB; read directly, no code executed). Key flags of the released DiffDock-L:

| flag | value | meaning |
|---|---|---|
| `split_train` / `split_val` | `timesplit_no_lig_overlap_{train,val}` | PDBbind part = the 17,347 IDs we already use (exact) |
| `combined_training` + `triple_training` | true / true | PDBbind + BindingMOAD + van-der-Mers sidechain data are all in |
| `enforce_timesplit` | **true** | MOAD ligands whose PDB ID is in `data/splits/pdbids_2019` (RCSB result set, 56,272 entries released from 2019 on; contains e.g. 5S8I) are dropped |
| `moad_dir` | `BindingMOAD_2020_ab_processed_biounit` | MOAD pool = Zenodo `BindingMOAD_2020_processed` |
| `pdbsidechain_dir` | `pdb_2021aug02` | vdM pool = full pdb_2021aug02 snapshot; **no date filter in the loader** (`datasets/pdb.py` reads `list.csv` only) |
| `vandermers_*` | max_dist 5, min_contacts 5, buffer 10 | sidechain-pair surrogate ligands |

Consequences:
- MOAD is restricted to pre-2019 entries **and** to the 346 ECOD groups present in PDBbind → proteins are (nearly) a
  re-sampling of PDBbind protein families; it mostly adds ligands and more complexes per family.
- The vdM part is the only component that can reach beyond 2019 (snapshot Aug 2021). It is unfiltered by date in code,
  so PoseBusters-era proteins may appear as *unliganded-protein side-chain surrogates*. Not enumerable per training
  step (random sampling), but the pool (18 GB tar.gz, `list.csv` has chain IDs/sequences) is public.
- The exact DiffDock-L training set therefore can be recovered as: 17,347 PDBbind IDs (have) + MOAD subset (Zenodo
  7.1 GB zip / 28.5 GB tar, `new_cluster_to_ligands.pkl` → minus `pdbids_2019`) + vdM pool (upper bound).
- Not done yet (needs large downloads, awaiting user go-ahead): MOAD-inclusive and vdM-inclusive recomputation of
  DiffDock-L's protein/pocket/ligand novelty axes.
