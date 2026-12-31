#!/usr/bin/env python3
"""Build the per-model training reference sets for the novelty axis.

The two models were trained on different data, so "similarity to the training set" is
computed against a different reference set per model. Both were resolved from source,
not assumed -- see analysis_novelty/README.md for the evidence.

DiffDock-L
    PDBBind timesplit train (16,379) + val (968) = 17,347 PDB IDs, from
    diffdock/data/splits/. DiffDock-L additionally saw BindingMOAD complexes and
    van der Mers synthetic complexes (Corso et al. 2024, arXiv:2402.18396):
      * MOAD was restricted to binding protein domains already present in the PDBBind
        train/val sets and released before 2019 (paper p.7). We verified this against
        diffdock/data/splits/MOAD_generalisation_splits.pkl, which holds ECOD *domain
        names* -- {'PDBBind': 346, 'val': 89, 'test': 90} -- not PDB IDs. So MOAD
        densified domains already in PDBBind rather than adding new ones, and PDBBind
        train+val is a sound reference for *protein* novelty. MOAD does add new
        ligands, so the ligand axis is an upper bound on DiffDock's ligand novelty.
      * van der Mers drew unliganded proteins from the pdb_2021aug02 snapshot. App. B.2
        states no date filter, though Table 2's footnote claims a Dec-2018 cutoff. These
        proteins are not enumerable, so DiffDock's protein exposure here is a lower
        bound. Bias direction: unmeasured exposure makes targets look *more* novel,
        which attenuates any trend toward flat -- i.e. against the hypothesis.

SigmaDock
    PDBBind general-set + refined-set, minus core-set (used for validation). This is
    what the training config actually does: sigmadock/src/sigmadock/config.py:221-223
    and conf/training/slurm.yaml set train_exps=[pdbbind-general, pdbbind-refined],
    val_exps=[pdbbind-core], and conf/datasets.yaml resolves those to plain directory
    globs. There is no split file, no time split and no blacklist at training time
    (`blacklist` exists only in scripts/sample.py).

    Note this does NOT reproduce DiffDock's 16,379-ID timesplit train, despite
    report.pdf Sect. 5.3 describing the training set as chosen "for a fair comparison
    with the original DiffDock". Which PDBBind release the training data_dir held
    cannot be determined from the repo.

Usage:
    python scripts/build_reference_sets.py \
        --splits-dir C:/work/docking/SigmaDock-DiffDock-Eval/diffdock/data/splits \
        --pdbbind-general <INDEX_general_PL.2020> \
        --pdbbind-refined <INDEX_refined_data.2020> \
        --pdbbind-core    <INDEX_core_data.2016 | CoreSet.dat> \
        --out data/reference_sets.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

PDB_ID = re.compile(r"^[0-9][a-z0-9]{3}$")

# Expected size of the PDBBind v2020 general set, for a loud warning on mismatch.
PDBBIND_2020_GENERAL = 19443


def read_id_list(path: Path) -> list[str]:
    """One lowercase PDB ID per line (the DiffDock timesplit format)."""
    ids = [ln.strip().lower() for ln in path.read_text().splitlines() if ln.strip()]
    bad = [i for i in ids if not PDB_ID.match(i)]
    if bad:
        raise ValueError(f"{path}: {len(bad)} malformed IDs, e.g. {bad[:5]}")
    return ids


def read_pdbbind_index(path: Path) -> list[str]:
    """Parse a PDBBind INDEX_* / CoreSet.dat file: first token of each non-comment line."""
    ids = []
    for ln in path.read_text(errors="replace").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        tok = ln.split()[0].lower()
        if PDB_ID.match(tok):
            ids.append(tok)
    if not ids:
        raise ValueError(f"{path}: no PDB IDs parsed -- is this a PDBBind index file?")
    return ids


def dedup(ids: list[str]) -> list[str]:
    return sorted(set(ids))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits-dir", required=True, type=Path)
    ap.add_argument("--pdbbind-general", type=Path)
    ap.add_argument("--pdbbind-refined", type=Path)
    ap.add_argument("--pdbbind-core", type=Path)
    ap.add_argument("--restore-dropped-from-timesplit", action="store_true",
                    help="add DiffDock timesplit IDs (train|val|test, all drawn from PDBBind v2020) "
                         "that a later-release index (e.g. v2020R1) no longer lists")
    ap.add_argument("--allow-timesplit-fallback", action="store_true",
                    help="approximate SigmaDock's reference set from the local timesplit "
                         "lists when the PDBBind index is unavailable")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    sd = args.splits_dir
    train = read_id_list(sd / "timesplit_no_lig_overlap_train")
    val = read_id_list(sd / "timesplit_no_lig_overlap_val")
    test = read_id_list(sd / "timesplit_test")
    print(f"timesplit: train={len(train)} val={len(val)} test={len(test)}")

    diffdock_ids = dedup(train + val)
    assert len(diffdock_ids) == len(train) + len(val), "train/val overlap -- unexpected"

    out = {
        "generated": date.today().isoformat(),
        "models": {
            "diffdock": {
                "ids": diffdock_ids,
                "n": len(diffdock_ids),
                "provenance": "timesplit_no_lig_overlap_train + timesplit_no_lig_overlap_val",
                "source_files": [str(sd / "timesplit_no_lig_overlap_train"),
                                 str(sd / "timesplit_no_lig_overlap_val")],
                "exact": False,
                "caveats": [
                    "BindingMOAD complexes are excluded. Per Corso et al. 2024 p.7 these came "
                    "only from binding protein domains already in PDBBind train/val and were "
                    "released before 2019, confirmed by MOAD_generalisation_splits.pkl holding "
                    "346 ECOD domain names shared with PDBBind. MOAD therefore adds no new "
                    "protein domains, but does add ligands: the ligand-novelty axis is an "
                    "UPPER bound on DiffDock's true ligand novelty.",
                    "van der Mers synthetic complexes are not enumerable (pdb_2021aug02 "
                    "snapshot; App. B.2 states no date filter, Table 2 footnote claims a "
                    "Dec-2018 cutoff). Protein exposure is therefore a LOWER bound. Bias "
                    "direction: unmeasured exposure inflates apparent novelty, attenuating "
                    "trends toward flat, i.e. against the hypothesis.",
                ],
            },
        },
    }

    # ---- SigmaDock -------------------------------------------------------------
    have_index = bool(args.pdbbind_general)
    if have_index:
        general = read_pdbbind_index(args.pdbbind_general)
        refined = read_pdbbind_index(args.pdbbind_refined) if args.pdbbind_refined else []
        core = read_pdbbind_index(args.pdbbind_core) if args.pdbbind_core else []
        print(f"PDBBind index: general={len(general)} refined={len(refined)} core={len(core)}")
        if abs(len(general) - PDBBIND_2020_GENERAL) > 200:
            print(f"WARNING: general set has {len(general)} entries, expected "
                  f"~{PDBBIND_2020_GENERAL} for v2020 -- check the release.", file=sys.stderr)
        sigma_ids = sorted(set(general) | set(refined))
        restored = []
        if args.restore_dropped_from_timesplit:
            restored = sorted(set(train + val + test) - set(sigma_ids))
            sigma_ids = sorted(set(sigma_ids) | set(restored))
            print(f"restored {len(restored)} timesplit IDs absent from the supplied index")
        n_before = len(sigma_ids)
        sigma_ids = sorted(set(sigma_ids) - set(core))
        print(f"SigmaDock: {n_before} general|refined, minus {n_before - len(sigma_ids)} core "
              f"-> {len(sigma_ids)}")
        entry = {
            "ids": sigma_ids,
            "n": len(sigma_ids),
            "provenance": ("PDBBind general | refined index" +
                           (" + timesplit IDs the index no longer lists" if restored else "") +
                           (", minus core-set" if core else ", core-set not removed (list unavailable; the SigmaDock paper says all 19,443 v2020 complexes were used)")),
            "n_restored_from_timesplit": len(restored),
            "source_files": [str(p) for p in
                             (args.pdbbind_general, args.pdbbind_refined, args.pdbbind_core) if p],
            "exact": bool(core) and not restored and args.pdbbind_refined is not None,
            "caveats": [
                *(["Index is the free PDBbind v2020R1 subset (complexes of v2020 that remain in "
                   "v2024). Complexes dropped by v2024 are missing; "
                   f"{len(restored)} were restored from the DiffDock timesplit, which is drawn "
                   "from v2020."] if restored or "R1" in str(args.pdbbind_general) else []),
                *([] if core else ["Core set not removed: SigmaDock validated on pdbbind-core, so these "
                                   "complexes were NOT trained on. Reference is slightly too large "
                                   "(~285 IDs, ~1.5%)."]),
                "Which PDBBind release the training data_dir held cannot be determined from "
                "the repo; the index supplied here defines the set.",
                "Training was a plain directory glob, so any complex whose files failed to "
                "parse was silently skipped. The index is therefore an upper bound on what "
                "was actually trained on.",
            ],
        }
    elif args.allow_timesplit_fallback:
        sigma_ids = dedup(train + val + test)
        print(f"SigmaDock (FALLBACK): {len(sigma_ids)} = timesplit train|val|test")
        entry = {
            "ids": sigma_ids,
            "n": len(sigma_ids),
            "provenance": "APPROXIMATION: timesplit train|val|test",
            "source_files": [str(sd / f) for f in ("timesplit_no_lig_overlap_train",
                                                   "timesplit_no_lig_overlap_val",
                                                   "timesplit_test")],
            "exact": False,
            "caveats": [
                "NOT the real PDBBind general|refined set. This approximates 'PDBBind v2020 "
                "minus core minus the ~1.7k complexes DiffDock's preprocessing dropped'. It "
                "differs from the DiffDock reference set by only the 363 timesplit_test IDs, "
                "so the two models' axes are more similar than they should be. Any figure "
                "using this must say so in its caption.",
            ],
        }
    else:
        print(
            "\nERROR: SigmaDock's reference set needs the PDBBind v2020 index.\n"
            "  Supply --pdbbind-general INDEX_general_PL.2020 and\n"
            "         --pdbbind-refined INDEX_refined_data.2020\n"
            "         (--pdbbind-core INDEX_core_data.2016 or CoreSet.dat, optional)\n"
            "  from a PDBBind v2020 download (registration-gated at pdbbind-plus.org.cn).\n\n"
            "  To proceed without it, re-run with --allow-timesplit-fallback. That uses\n"
            "  timesplit train|val|test (17,710 IDs) as a documented approximation and\n"
            "  weakens what the methods section can claim.\n", file=sys.stderr)
        return 2

    # Reference sets are keyed by WHAT THEY ARE, not by model. Primary baseline = PDBbind General
    # v2020 (PoseBusters' reference, Buttenschoen 2024 Fig. 4; SigmaDock trained on all of it,
    # Prat 2026 Sect. 3.1). `diffdock_train` is the sensitivity reference.
    entry["role"] = "primary shared baseline (both models)"
    out["models"]["diffdock"]["role"] = "sensitivity: DiffDock-L's PDBbind train+val only"
    out["models"] = {"v2020": entry, "diffdock_train": out["models"]["diffdock"]}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")
    for m, e in out["models"].items():
        print(f"  {m:15s} n={e['n']:6d}  exact={e['exact']}  {e['provenance']}")

    overlap = set(out["models"]["diffdock_train"]["ids"]) & set(out["models"]["v2020"]["ids"])
    print(f"  shared IDs: {len(overlap)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
