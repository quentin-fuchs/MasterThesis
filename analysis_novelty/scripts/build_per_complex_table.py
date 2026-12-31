#!/usr/bin/env python3
"""Merge DiffDock + SigmaDock per-complex calibration/accuracy metrics into one tidy table.

Output: per_complex_table.csv -- one row per (model, dataset, config, complex).

Joins on complex name, never array index: array lengths differ between files within the
same config (SigmaDock rmsds are 307 while every name array is 308; DiffDock torsion is
294/305). Where an array has no name array of matching length, names are reconstructed
explicitly and the reconstruction is asserted, not assumed.
"""
import argparse, os, json, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_ap.add_argument("--raw-root", default="C:/work/docking/Data_raw",
                 help="staged Data_raw root (see stage_data.py); must contain DiffDock/ and SigmaDock/")
_ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "per_complex_table.csv"))
_args = _ap.parse_args()
RAW  = _args.raw_root
DD   = os.path.join(RAW, "DiffDock", "DiffDock")
SD   = os.path.join(RAW, "SigmaDock", "sigmadock_pb_sde", "results", "posebusters")

# (model, dataset, config) -> metrics dir
SOURCES = {
    ("diffdock",  "posebusters", "sde_20_default"): f"{DD}/pb_evaluate_v2_merged/metrics",
    ("diffdock",  "posebusters", "ode_20"):         f"{DD}/sensitivity_ode_nsteps_v3/ode_20/metrics",
    ("diffdock",  "posebusters", "sde_10"):         f"{DD}/sensitivity_ode_nsteps_v3/sde_10/metrics",
    ("diffdock",  "posebusters", "sde_20_t1"):      f"{DD}/sensitivity_ode_nsteps_v3/sde_20_t1/metrics",
    ("diffdock",  "posebusters", "sde_50"):         f"{DD}/sensitivity_ode_nsteps_v3/sde_50/metrics",
    ("diffdock",  "pdbbind",     "sde_20_default"): f"{DD}/pdbbind_testset/metrics",
    ("sigmadock", "posebusters", "ode_25_default"): f"{SD}/ode_25/metrics",
    ("sigmadock", "posebusters", "sde_10"):         f"{SD}/steps10/metrics",
    ("sigmadock", "posebusters", "sde_25"):         f"{SD}/steps25/metrics",
    ("sigmadock", "posebusters", "sde_50"):         f"{SD}/steps50/metrics",
}

norm = lambda n: str(n).split("::")[0]          # '5SAK_ZRY::5SAK_ZRY_ligands' -> '5SAK_ZRY'

def ld(d, name):
    p = os.path.join(d, name)
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None

def ser(names, vals):
    if names is None or vals is None: return pd.Series(dtype=float)
    s = pd.Series(np.asarray(vals, float), index=[norm(n) for n in np.asarray(names)])
    return s[~s.index.duplicated(keep="first")]

def mira_names(d):
    """Name array for the MIRA/TARP arrays (DiffDock and SigmaDock store it differently)."""
    for f in ("mira_names_symrmsd.npy", "complex_names.npy"):
        a = ld(d, f)
        if a is not None: return np.asarray(a)
    z = os.path.join(d, "mira_tarp.npz")
    if os.path.exists(z): return np.load(z, allow_pickle=True)["mira_names"]
    g = os.path.join(d, "group_eval", "complex_names.npy")
    if os.path.exists(g): return np.load(g, allow_pickle=True)
    return None

def rmsd_names(d, n_rows, mnames):
    """Names for the (n_rows, 40) rmsd block.

    SigmaDock: rmsds has one fewer row than every name array. The PoseBusters JSON holds
    exactly those rows' names, verified to be an order-preserving subset of mnames, so it
    is used as the index. Anything else is refused rather than silently misaligned.
    """
    if mnames is not None and len(mnames) == n_rows:
        return [norm(x) for x in mnames]
    j = os.path.join(d, "posebusters_results_pb.json")
    if os.path.exists(j):
        keys = list(json.load(open(j)).keys())
        if len(keys) == n_rows and mnames is not None:
            kset, sub = set(keys), [str(x) for x in mnames if str(x) in set(keys)]
            assert sub == keys, f"JSON key order != name-array order in {d}"
            return [norm(k) for k in keys]
    for f in ("rmsd_names.npy", "complex_names.npy"):
        a = ld(d, f)
        if a is not None and len(a) == n_rows: return [norm(x) for x in a]
    raise RuntimeError(f"cannot resolve {n_rows} rmsd names in {d}")

def pb_valid(d):
    j = os.path.join(d, "posebusters_results_pb.json")
    if not os.path.exists(j): return pd.Series(dtype=float), pd.Series(dtype=float)
    try: raw = json.load(open(j))
    except Exception: return pd.Series(dtype=float), pd.Series(dtype=float)
    if not isinstance(raw, dict): return pd.Series(dtype=float), pd.Series(dtype=float)
    out, nval = {}, {}
    for k, v in raw.items():
        if isinstance(v, dict) and "valid_ranks" in v:
            # DiffDock writes 'rank1.sdf', SigmaDock writes 'rank1'
            ranks = {str(x).replace(".sdf", "") for x in v["valid_ranks"]}
            out[norm(k)]  = float("rank1" in ranks)
            nval[norm(k)] = float(len(ranks))
    return pd.Series(out, dtype=float), pd.Series(nval, dtype=float)

rows = []
for (model, dataset, config), d in SOURCES.items():
    if not os.path.isdir(d):
        print(f"  skip (missing): {model}/{dataset}/{config}"); continue

    mn = mira_names(d)
    df = pd.DataFrame({"complex": [norm(x) for x in mn]})
    df.insert(0, "model", model); df.insert(1, "dataset", dataset); df.insert(2, "config", config)

    # calibration -------------------------------------------------------------
    sc = ld(d, "mira_scores_symrmsd.npy")
    if sc is None and os.path.exists(os.path.join(d, "mira_tarp.npz")):
        sc = np.load(os.path.join(d, "mira_tarp.npz"), allow_pickle=True)["mira_scores"]
    df["mira_symrmsd"] = df["complex"].map(ser(mn, sc))

    f = ld(d, "tarp_fractions_symrmsd_K10.npy")
    if f is not None and len(f) == len(mn):
        df["mean_f_K10"] = np.nanmean(f, 1); df["n_f_valid"] = (~np.isnan(f)).sum(1)
    else:
        df["mean_f_K10"], df["n_f_valid"] = np.nan, 0

    # accuracy + ensemble precision -------------------------------------------
    r, t = ld(d, "rmsds.npy"), ld(d, "top1_rmsd.npy")
    if r is not None:
        rn = rmsd_names(d, len(r), mn)
        with np.errstate(invalid="ignore"):
            df["min_rmsd"]        = df["complex"].map(ser(rn, np.nanmin(r, 1)))
            df["median_rmsd"]     = df["complex"].map(ser(rn, np.nanmedian(r, 1)))
            df["frac_poses_sub2"] = df["complex"].map(ser(rn, np.nanmean(r < 2.0, 1)))
        df["oracle_success"] = (df["min_rmsd"] < 2.0).astype(float)
    if t is not None:
        tn = rmsd_names(d, len(t), mn)
        df["top1_rmsd"] = df["complex"].map(ser(tn, t))
        df["top1_success"] = (df["top1_rmsd"] < 2.0).astype(float)

    # physical validity --------------------------------------------------------
    _v, _nv = pb_valid(d)
    df["pb_valid_top1"]  = df["complex"].map(_v) if not _v.empty else np.nan
    df["pb_n_valid_40"]  = df["complex"].map(_nv) if not _nv.empty else np.nan
    df["valid_and_accurate_top1"] = df["pb_valid_top1"] * df["top1_success"]

    # per-group MIRA -----------------------------------------------------------
    g = os.path.join(d, "group_eval")
    for grp in ("translation", "rotation", "torsion"):
        s = ser(ld(g, f"mira_names_{grp}.npy") if os.path.isdir(g) else None,
                ld(g, f"mira_scores_{grp}.npy") if os.path.isdir(g) else None)
        if s.empty and os.path.isdir(g):                 # some configs omit mira_names_*
            s = ser(ld(g, "complex_names.npy"), ld(g, f"mira_scores_{grp}.npy"))
        df[f"mira_{grp}"] = df["complex"].map(s) if not s.empty else np.nan
    if os.path.isdir(g):
        df["n_rot_bonds"] = df["complex"].map(ser(ld(g, "complex_names.npy"), ld(g, "n_rot_bonds.npy")))

    rows.append(df)

tab = pd.concat(rows, ignore_index=True)
out = os.path.abspath(_args.out)
tab.to_csv(out, index=False)
print(f"\nwrote {out}  ({len(tab)} rows, {tab.complex.nunique()} unique complexes)\n")

agg = tab.groupby(["model", "dataset", "config"]).agg(
    n=("complex", "size"), MIRA=("mira_symrmsd", "mean"),
    top1=("top1_success", "mean"), oracle=("oracle_success", "mean"),
    prec=("frac_poses_sub2", "mean"), pb_valid=("pb_valid_top1", "mean"),
    valid_acc=("valid_and_accurate_top1", "mean")).round(4)
print(agg.to_string())
