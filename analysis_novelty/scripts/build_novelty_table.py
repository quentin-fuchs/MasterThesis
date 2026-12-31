#!/usr/bin/env python3
"""Join the novelty axes onto per_complex_table.csv.

Primary baseline = PDBbind General v2020 (reference key `v2020`), shared by both models:
PoseBusters' own reference (Buttenschoen 2024 Fig. 4) and what SigmaDock trained on (Prat 2026
Sect. 3.1). Sensitivity = `diffdock_train` (DiffDock-L's PDBbind train+val); its columns carry
the suffix `_dd` and are meaningful for the DiffDock rows.

Axes (primary):  pb_identity (PoseBusters-exact, max over all chains), pocket_pident / pocket_cov,
                 ligand_tanimoto (ECFP4). Also kept: global_pident_mmseqs (the earlier MMseqs2
                 measure, normalised by aligned length with qcov>=0.5) for comparison.
Joins on complex NAME only (array lengths differ within configs). DiffDock/PDBBind rows (in-
distribution time-split test) are kept with NaN novelty and counted. Any PoseBusters row without
a value is reported and the script exits non-zero -- no silent NaN.
"""
import argparse, os, sys
import pandas as pd

def load(d, ref):
    pb = pd.read_csv(os.path.join(d, f"pb_identity_{ref}.csv"))
    gp = pd.read_csv(os.path.join(d, f"global_pocket_identity_{ref}.csv"))
    lg = pd.read_csv(os.path.join(d, f"ligand_novelty_{ref}.csv"))
    gp = gp.rename(columns={"global_pident": "global_pident_mmseqs", "global_has_hit": "global_has_hit_mmseqs"})
    gp = gp[["complex", "global_pident_mmseqs", "global_has_hit_mmseqs", "pocket_pident", "pocket_cov", "pocket_has_hit"]]
    return pb.merge(gp, on="complex", validate="1:1").merge(lg, on="complex", validate="1:1")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True); ap.add_argument("--novelty-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tab = pd.read_csv(a.table)
    prim = load(a.novelty_dir, "v2020")
    sens = load(a.novelty_dir, "diffdock_train")
    keep = ["pb_identity", "pocket_pident", "pocket_cov", "ligand_tanimoto", "global_pident_mmseqs"]
    sens = sens[["complex"] + keep].rename(columns={c: c + "_dd" for c in keep})
    nov = prim.merge(sens, on="complex", validate="1:1")
    out = tab.merge(nov, on="complex", how="left", validate="m:1")

    pb = out[out.dataset == "posebusters"]
    axes = ["pb_identity", "pocket_pident", "ligand_tanimoto"]
    miss = pb[pb[axes].isna().any(axis=1)]
    print(f"rows {len(out)}; posebusters rows {len(pb)}; with all primary axes {len(pb) - len(miss)}")
    print(f"pdbbind rows without novelty (by design): {int((out.dataset == 'pdbbind').sum())}")
    out.loc[out.dataset == "pdbbind", [c for c in nov.columns if c != "complex"]] = float("nan")
    out.to_csv(a.out, index=False); out.to_parquet(os.path.splitext(a.out)[0] + ".parquet", index=False)
    if len(miss):
        print("MISSING novelty for:", sorted(set(miss.complex))[:20], file=sys.stderr); sys.exit(1)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
