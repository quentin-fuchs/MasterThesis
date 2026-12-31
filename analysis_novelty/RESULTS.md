# Results and interpretation — accuracy and calibration vs. training-set similarity

Status: 2026-12-30. Everything here is re-analysis of samples already on disk (PoseBusters v2: 305 DiffDock-L
and 308 SigmaDock complexes). Definitions, provenance and reproduce commands are in [README.md](README.md); the
plan and its adaptation log are in [PLAN.md](PLAN.md). Tables below are generated from `results/*.csv`.

## 1. Question

Does posterior calibration (MIRA, null ≈ 0.683) change as a test target becomes less similar to a model's
training data, and is that different from what happens to accuracy? Hypothesis from the plan: *accuracy degrades
on unfamiliar targets while posterior coverage does not widen — less accurate without becoming less confident.*

## 2. Setup in one paragraph

Similarity is measured against **PDBbind General v2020** for both models (PoseBusters' own reference; SigmaDock
trained on all of it). Three axes: **protein identity** (PoseBusters-exact: Smith–Waterman, BLOSUM62, gaps −11/−1,
matches ÷ query length, max over all chains), **pocket identity** (identity over the aligned ≤5 Å pocket residues),
and **ligand ECFP4 Tanimoto** to the training ligands. The v2020 reference is *reconstructed* (19,408 IDs vs
19,443). Primary analysis = the two default sampler configs (DiffDock-L `sde_20`, SigmaDock `ode_25`); the other
configs are robustness. ρ is Spearman, CIs are BCa bootstrap (4000 resamples), "partial ρ" controls for rotatable
bonds and ligand heavy atoms. All three axes are *similarities*: ρ > 0 means "higher when more familiar".

Overall accuracy for orientation: SigmaDock 80.8% top-1 (RMSD < 2 Å), 77.9% with PB-validity (paper: 79.9%);
DiffDock-L 52.8% / 20.7%. MIRA: SigmaDock 0.653, DiffDock-L 0.633 (both below the calibrated 0.683).

## 3. Results

### 3.1 The accuracy gate (C1) and MIRA (C3) — default configs

| Model | Axis | n | ρ vs top-1 [95% CI] | p | ρ vs MIRA [95% CI] | p | partial ρ MIRA* | min. detectable abs(ρ), 80% power |
|---|---|---|---|---|---|---|---|---|
| SigmaDock (ode_25) | Protein identity | 308 | +0.17 [0.05, 0.27] | 0.003 | -0.04 [-0.15, 0.07] | 0.489 | -0.03 | 0.16 |
| SigmaDock (ode_25) | Pocket identity | 308 | +0.18 [0.06, 0.29] | 0.002 | -0.05 [-0.16, 0.06] | 0.399 | -0.05 | 0.16 |
| SigmaDock (ode_25) | Ligand Tanimoto | 308 | +0.01 [-0.10, 0.11] | 0.924 | +0.08 [-0.03, 0.19] | 0.168 | +0.07 | 0.16 |
| DiffDock-L (sde_20) | Protein identity | 305 | -0.04 [-0.15, 0.08] | 0.538 | -0.04 [-0.15, 0.08] | 0.533 | -0.04 | 0.17 |
| DiffDock-L (sde_20) | Pocket identity | 305 | -0.04 [-0.16, 0.07] | 0.449 | -0.09 [-0.20, 0.03] | 0.116 | -0.09 | 0.17 |
| DiffDock-L (sde_20) | Ligand Tanimoto | 305 | -0.22 [-0.33, -0.11] | <0.001 | +0.12 [0.01, 0.23] | 0.038 | +0.12 | 0.16 |

\*partial ρ = Spearman of MIRA with the axis after removing rotatable-bond count and ligand heavy-atom count.

![forest](figures/fig_c3_forest.png)

* **SigmaDock:** top-1 accuracy rises with protein and pocket similarity (ρ ≈ +0.17/+0.18, both survive BH
  correction over all 54 accuracy rows, p_bh ≈ 0.04/0.03). MIRA does **not** move (ρ ≈ −0.04/−0.05).
* **DiffDock-L:** no accuracy trend with protein or pocket similarity, so a flat MIRA is uninformative on those axes
  (the gate fails). Accuracy *falls* with ligand similarity (ρ = −0.22); its MIRA rises slightly with ligand
  similarity (ρ = +0.12, p = 0.04, not significant after BH).
* **Detection limit:** with ~300 complexes a single test can only exclude abs(ρ) above ~0.16. The SigmaDock MIRA null is
  *controlled* (accuracy trends, MIRA does not, same data) but does not rule out smaller effects.

### 3.2 Binned view (C2), error bars = ±1 bootstrap SE over complexes (thesis convention)

SigmaDock's bins (0–30, 30–95, 95–100) — `figures/fig_c2_bins_sd95.png`:

| Model | Bin | n | Top-1 ± SE | MIRA ± SE |
|---|---|---|---|---|
| SigmaDock (ode_25) | [0,30] | 116 | 0.716 ± 0.043 | 0.6556 ± 0.0047 |
| SigmaDock (ode_25) | (30,95] | 57 | 0.895 ± 0.043 | 0.6589 ± 0.0061 |
| SigmaDock (ode_25) | (95,100] | 135 | 0.852 ± 0.031 | 0.6485 ± 0.0042 |
| DiffDock-L (sde_20) | [0,30] | 114 | 0.535 ± 0.046 | 0.6357 ± 0.0054 |
| DiffDock-L (sde_20) | (30,95] | 56 | 0.571 ± 0.063 | 0.6434 ± 0.0060 |
| DiffDock-L (sde_20) | (95,100] | 135 | 0.504 ± 0.043 | 0.6255 ± 0.0054 |

PoseBusters' bins (0–30, 30–90, 90–100) — `figures/fig_c2_bins.png`:

| Model | Bin | n | Top-1 ± SE | MIRA ± SE |
|---|---|---|---|---|
| SigmaDock (ode_25) | [0,30] | 116 | 0.716 ± 0.043 | 0.6556 ± 0.0047 |
| SigmaDock (ode_25) | (30,90] | 52 | 0.885 ± 0.044 | 0.6594 ± 0.0068 |
| SigmaDock (ode_25) | (90,100] | 140 | 0.857 ± 0.029 | 0.6487 ± 0.0040 |
| DiffDock-L (sde_20) | [0,30] | 114 | 0.535 ± 0.046 | 0.6357 ± 0.0054 |
| DiffDock-L (sde_20) | (30,90] | 51 | 0.588 ± 0.071 | 0.6413 ± 0.0063 |
| DiffDock-L (sde_20) | (90,100] | 140 | 0.500 ± 0.043 | 0.6269 ± 0.0047 |

Pocket identity, PoseBusters bins — `figures/fig_c2_bins_pocket_pident.png`
(complexes with no detectable homologue sit at 0, i.e. in the first bin; ≈28% of the evaluated complexes):

| Model | Bin | n | Top-1 ± SE | MIRA ± SE |
|---|---|---|---|---|
| SigmaDock (ode_25) | [0,30] | 93 | 0.710 ± 0.047 | 0.6550 ± 0.0051 |
| SigmaDock (ode_25) | (30,90] | 57 | 0.807 ± 0.051 | 0.6575 ± 0.0063 |
| SigmaDock (ode_25) | (90,100] | 158 | 0.867 ± 0.027 | 0.6504 ± 0.0038 |
| DiffDock-L (sde_20) | [0,30] | 92 | 0.511 ± 0.053 | 0.6366 ± 0.0067 |
| DiffDock-L (sde_20) | (30,90] | 55 | 0.655 ± 0.068 | 0.6361 ± 0.0063 |
| DiffDock-L (sde_20) | (90,100] | 158 | 0.494 ± 0.041 | 0.6290 ± 0.0044 |

Ligand Tanimoto terciles — `figures/fig_c2_bins_ligand_tanimoto.png`
(the top tercile is degenerate: ≈32% of all complexes have Tanimoto exactly 1.0):

| Model | Bin | n | Top-1 ± SE | MIRA ± SE |
|---|---|---|---|---|
| SigmaDock (ode_25) | T1 [0.23, 0.48] | 103 | 0.835 ± 0.035 | 0.6438 ± 0.0051 |
| SigmaDock (ode_25) | T2 (0.48, 0.85] | 102 | 0.755 ± 0.043 | 0.6601 ± 0.0050 |
| SigmaDock (ode_25) | T3 (0.85, 1.00] | 103 | 0.835 ± 0.037 | 0.6554 ± 0.0047 |
| DiffDock-L (sde_20) | T1 [0.23, 0.48] | 102 | 0.647 ± 0.048 | 0.6209 ± 0.0057 |
| DiffDock-L (sde_20) | T2 (0.48, 0.85] | 101 | 0.535 ± 0.050 | 0.6357 ± 0.0058 |
| DiffDock-L (sde_20) | T3 (0.85, 1.00] | 102 | 0.402 ± 0.051 | 0.6412 ± 0.0049 |

![bins](figures/fig_c2_bins_sd95.png)

* The **middle bin is not special.** SigmaDock goes 0.72 → 0.90 → 0.85. The step from the middle to the top bin is
  within noise (Fisher p = 0.50; DiffDock-L p = 0.43; a permutation test says noise alone gives a drop this large
  ~25–29% of the time). In finer bins SigmaDock is 0.67 (0–10%, n=64), 0.77 (10–30, n=52), 0.84 (30–60, n=37),
  1.00 (60–95, n=20), 0.80 (95–<100, n=41), 0.87 (100, n=94): a steady rise to ~95%, then a plateau. The "1.00" is
  20 complexes.
* **Do not compare our middle bin with the SigmaDock paper's.** Ours has n = 57, theirs n = 76 (see §4).

### 3.3 Sampler sweep (robustness) — protein identity

| Model | Config | ρ(top-1, protein id.) | p | ρ(MIRA, protein id.) | p | p (BH) |
|---|---|---|---|---|---|---|
| sigmadock | ode_25_default (default) | +0.17 [0.05, 0.27] | 0.003 | -0.04 [-0.15, 0.07] | 0.489 | 0.688 |
| sigmadock | sde_10 | +0.15 [0.04, 0.26] | 0.008 | -0.00 [-0.11, 0.10] | 0.977 | 0.977 |
| sigmadock | sde_25 | +0.10 [-0.01, 0.21] | 0.084 | -0.04 [-0.15, 0.07] | 0.535 | 0.688 |
| sigmadock | sde_50 | +0.09 [-0.02, 0.19] | 0.124 | -0.04 [-0.15, 0.06] | 0.437 | 0.688 |
| diffdock | ode_20 | -0.00 [-0.11, 0.11] | 0.994 | +0.05 [-0.06, 0.17] | 0.351 | 0.688 |
| diffdock | sde_10 | -0.10 [-0.20, 0.01] | 0.096 | +0.23 [0.12, 0.33] | <0.001 | 0.002 |
| diffdock | sde_20_default (default) | -0.04 [-0.15, 0.08] | 0.538 | -0.04 [-0.15, 0.08] | 0.533 | 0.688 |
| diffdock | sde_20_t1 | +0.05 [-0.06, 0.16] | 0.414 | -0.01 [-0.12, 0.11] | 0.911 | 0.946 |
| diffdock | sde_50 | +0.02 [-0.09, 0.14] | 0.672 | +0.06 [-0.06, 0.18] | 0.292 | 0.688 |

SigmaDock: MIRA is flat in all four configs (abs(ρ) ≤ 0.05), but the accuracy trend is only **significant in two** of them (`ode_25` +0.17, `sde_10` +0.15; `sde_25` +0.10 and `sde_50` +0.09 have CIs that include 0). So the accuracy gate is passed convincingly for the default sampler and weakly for the others; the direction is positive in all four. The only MIRA effect that survives
BH over all 27 MIRA rows is DiffDock-L `sde_10` (ρ = +0.23): calibration is *worse* on novel targets for that
deliberately under-stepped sampler (21% top-1). It is exploratory and not the default configuration.

### 3.4 Per-manifold MIRA — default configs (raw p-values; none is significant after BH)

| Model | Axis | Translation | Rotation | Torsion |
|---|---|---|---|---|
| SigmaDock (ode_25) | Protein identity | -0.05 [-0.16, 0.06] (p=0.406) | -0.08 [-0.20, 0.03] (p=0.145) | +0.14 [0.02, 0.24] (p=0.018) |
| SigmaDock (ode_25) | Pocket identity | -0.07 [-0.18, 0.04] (p=0.220) | -0.08 [-0.19, 0.03] (p=0.158) | +0.11 [-0.00, 0.23] (p=0.048) |
| SigmaDock (ode_25) | Ligand Tanimoto | +0.08 [-0.03, 0.18] (p=0.185) | +0.03 [-0.09, 0.14] (p=0.611) | +0.09 [-0.02, 0.21] (p=0.118) |
| DiffDock-L (sde_20) | Protein identity | -0.06 [-0.18, 0.05] (p=0.259) | -0.02 [-0.13, 0.10] (p=0.769) | +0.06 [-0.06, 0.17] (p=0.334) |
| DiffDock-L (sde_20) | Pocket identity | -0.10 [-0.21, 0.02] (p=0.090) | -0.03 [-0.14, 0.09] (p=0.637) | +0.07 [-0.04, 0.19] (p=0.200) |
| DiffDock-L (sde_20) | Ligand Tanimoto | +0.16 [0.05, 0.26] (p=0.005) | +0.04 [-0.07, 0.15] (p=0.476) | -0.03 [-0.15, 0.08] (p=0.582) |

## 4. Checks that the numbers are right

* **Thesis reproduction** (pytest gate): DiffDock sde_20 MIRA 0.633 / top-1 52.8%; SigmaDock ode_25 / sde_25 /
  sde_10 MIRA 0.653 / 0.661 / 0.675; group MIRA 0.6315 / 0.6485 / 0.6423; row counts 322 / 305×5 / 308×4.
* **Exhaustive identity audit** (every test chain vs all 42,862 v2020 chains, no MMseqs2 step; 78 complexes):
  the candidate search is exact above 30% identity, **no complex changes bin**, but the 53 complexes with no
  candidate are stored as 0 while their true identity is 3–25%. Substituting the exhaustive values changes the
  key ρ by ≤ 0.03 (SigmaDock top-1 +0.168 → +0.177, MIRA −0.040 → −0.059).
* **No leakage:** no PoseBusters PDB ID appears in either reference set; PoseBusters is 2021+ and neither model's
  data reaches 2021.
* **Does not reproduce SigmaDock's published bin counts.** On the 308 evaluated complexes we get 116 / 57 / 135
  (bins 30/95) against the paper's 109 / 76 / 123 (Table 4). The paper does not define its similarity measure, and
  our exact PoseBusters definition did *not* close the gap (the earlier MMseqs2 measure gave 117 / 71 / 120).
  Overall accuracy agrees (77.9% vs 79.9% with PB-validity), so the model is scored correctly; the mismatch is
  which complexes fall in which bin, concentrated in the middle bin. A plausible cause — the papers aligning
  against PDBbind *structure-file* sequences (resolved residues only) rather than full SEQRES — could not be tested
  (no PDBbind structures here).
* **Error bars:** ±1 bootstrap SE (as in the thesis, `molcalib.bootstrap_mira`) are ≈ half the width of 95% CIs.
  Runs N' Poses uses 95% bootstrap bands. State the convention in every caption.

## 5. Interpretation

1. **SigmaDock supports the hypothesis, with the right controls.** Accuracy falls on dissimilar targets (72% top-1 at
   0–30% identity vs 85–90% above), MIRA stays at 0.65–0.66 across all bins. The model becomes less accurate without
   its posterior becoming any less confident relative to the error. MIRA is flat in all four sampler configs; the accuracy trend is positive in all four but significant in two (see §3.3).
2. **The pocket axis is not independent evidence.** Protein and pocket identity correlate at ρ = 0.92; agreement
   between them is one result, not two. The ligand axis is a different thing (below).
3. **The non-monotone shape is noise, not structure.** Sequence identity is only a proxy for familiarity (a protein
   at 100% identity can carry a chemically new ligand), and the bins are small.
4. **The ligand axis behaves oddly and should not be over-read.** ≈32% of complexes have a test ligand whose
   fingerprint exactly matches a training ligand, and those complexes have *lower* protein identity (47% vs 63%
   mean; ρ(protein, ligand) = −0.30 over the benchmark). DiffDock-L's top-1 is 0.38 on this group vs 0.60 on the
   rest, the opposite of memorisation; SigmaDock shows no such drop (0.84 vs 0.79). Ligand size and flexibility do
   not explain it (partial ρ −0.21). A hypothesis, **untested**: DiffDock-L is a blind-docking model and may pick
   the wrong site for small, common ligands, while SigmaDock is given the pocket centre. The check is the distance
   between each rank-1 pose and the crystal ligand (needs the pose files).
5. **The DiffDock-L arm is not interpretable the same way as the SigmaDock arm — and this may be why they differ.**
   This is the point raised after the results: *is the "similarity to the training set" for DiffDock-L actually
   similarity to its training set?* Largely no, and we can say why:
   * SigmaDock trained on exactly PDBbind v2020, so v2020 similarity *is* similarity to its training set (up to the
     35 missing IDs).
   * DiffDock-L trained on PDBbind **plus BindingMOAD plus synthetic van-der-Mers complexes** (Corso et al. 2024).
     MOAD was restricted to protein domains already in PDBbind (checked via `MOAD_generalisation_splits.pkl`, which holds
     ECOD domain names), but it adds new *sequences and pockets within those domains* and new ligands; the synthetic
     data drew on a `pdb_2021aug02` snapshot with no date filter stated, which could include apo homologues of
     PoseBusters targets. Neither is enumerable here.
   * Consequence: for DiffDock-L our v2020 similarity **overstates novelty** for some targets, which attenuates any
     true trend towards zero. A flat curve is then what you would expect to see whether or not DiffDock-L is
     genuinely robust. Our data cannot separate "robust" from "unmeasured exposure".
   * What we *could* test: re-measuring DiffDock-L against its own PDBbind train+val subset (17,347 IDs) instead of
     v2020 changes essentially nothing (ρ(top-1, protein identity) −0.035 → −0.028; ρ(MIRA) −0.036 → −0.028; 6 of 305
     complexes cross the 30% line). So the *PDBbind part* of its training set is not the issue; only the unmeasured
     MOAD/synthetic part could be.
   * External evidence is consistent with the extra data mattering: in SigmaDock's own Fig. 4 the *original*
     DiffDock (PDBbind only) climbs steeply with similarity (16 → 42 → 51% top-1 in the 0–30 / 30–95 / 95–100 bins),
     while DiffDock-L is flat in our data (54 → 57 → 50%). The same model family, a larger training corpus, a flat curve.
     That is suggestive, not proof: the two use different test-time settings and we do not have DiffDock's samples.
   * Practical conclusion: build the paper's argument on **SigmaDock** (clean reference) and present DiffDock-L as
     "reference set not fully known; no accuracy trend, so no test of the hypothesis is possible", not as a null
     result for the hypothesis.
6. **Relation to the literature** (read, not recalled): PoseBusters and SigmaDock stratify by protein sequence identity
   to PDBbind v2020; Runs N' Poses argues sequence-identity thresholds (e.g. 40%) are insufficient and uses pocket
   coverage × ligand-pose overlap (SuCOS) with 95% bootstrap bands, finding success rises with similarity and that
   87% of PoseBusters complexes already have SuCOS-pocket similarity > 50; PoseX reports Pearson r ≈ −0.28 between
   pocket similarity (TM-score) and RMSD for DiffDock and DiffDock-L, ≈ 0 for physics-based tools. Our SigmaDock
   result agrees with the first; our flat DiffDock-L curve differs from PoseX (different benchmark and metric, not
   reconciled).

## 6. What we can and cannot claim

* **Can:** SigmaDock's top-1 accuracy rises with protein/pocket similarity to its (known) training set while its MIRA
  is flat in all four sampler configs (the accuracy trend itself is significant for two of the four), with an effect-size bound (abs(ρ) < ~0.15 for MIRA).
* **Cannot:** that calibration is *independent* of novelty (power limit; axis noise attenuates); anything about
  DiffDock-L's calibration vs novelty on the protein/pocket axes (unknown true reference, no accuracy trend); that
  our stratification reproduces SigmaDock's published bins.
* **Should not claim:** monotonic accuracy; anything from the middle bin; a mechanism for the ligand effect.

## 7. Sources

* Buttenschoen, Morris, Deane — PoseBusters, [arXiv:2308.05777](https://arxiv.org/abs/2308.05777) (identity definition §2.4; Fig. 4; Table 2).
* Prat et al. — SigmaDock, [arXiv:2511.04854](https://arxiv.org/abs/2511.04854) (Sect. 3.1, Fig. 4, Table 4/5, App. J, fn. 9).
* Corso et al. — DiffDock-L / DockGen, [arXiv:2402.18396](https://arxiv.org/abs/2402.18396) (training data p. 7, App. B.2).
* Škrinjar et al. — Runs N' Poses, [Nature Struct. Mol. Biol.](https://www.nature.com/articles/s41594-026-01797-5) (open preprint on Research Square).
* PoseX, [arXiv:2505.01700](https://arxiv.org/abs/2505.01700) (Sect. 4.3).
