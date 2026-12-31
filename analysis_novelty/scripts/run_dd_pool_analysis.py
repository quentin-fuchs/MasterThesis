#!/usr/bin/env python3
"""DiffDock-L accuracy / MIRA vs similarity to its ACTUAL training pool (PDBbind + BindingMOAD [+ vdM]).

Reference variants (all PoseBusters-exact identity, max over chains; ligand ECFP4):
  v2020            PDBbind General v2020 (what the main analysis uses)
  diffdock_pm      PDBbind train+val (17,347) + BindingMOAD subset  (real protein-ligand data)
  diffdock_full    diffdock_pm + every chain of the van-der-Mers pool (pdb_2021aug02; upper bound, no ligands)
No pocket identity (needs structures of the pools). Same statistics as run_direction3.py (imported).
Writes results/dd_pool_*.csv and figures/fig_dd_pool_bins.png. Only DiffDock-L rows; SigmaDock's reference is v2020.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_direction3 as r3

REFS = {"v2020": "PDBbind v2020", "diffdock_pm": "PDBbind+MOAD", "diffdock_full": "PDBbind+MOAD+vdM"}
AXES = [("pb_identity", "v2020"), ("pb_identity", "diffdock_pm"), ("pb_identity", "diffdock_full"),
        ("ligand_tanimoto", "v2020"), ("ligand_tanimoto", "diffdock_pm")]
ND = "data/novelty"

def main(table="data/per_complex_table.csv", out="results", figs="figures"):
    os.makedirs(out, exist_ok=True); os.makedirs(figs, exist_ok=True)
    T = pd.read_csv(table); T = T[(T.dataset == "posebusters") & (T.model == "diffdock")].copy()
    T["ligand_heavy_atoms"] = T.complex.map(T.groupby("complex").ligand_heavy_atoms.first()) if "ligand_heavy_atoms" in T else np.nan
    names = {}
    for kind, ref in AXES:
        f = f"{ND}/{'pb_identity' if kind == 'pb_identity' else 'ligand_novelty'}_{ref}.csv"
        d = pd.read_csv(f).set_index("complex")
        col = "pb_identity" if kind == "pb_identity" else "ligand_tanimoto"
        T[f"{kind}@{ref}"] = T.complex.map(d[col]); names[(kind, ref)] = f"{kind}@{ref}"
        if kind == "pb_identity": T[f"best@{ref}"] = T.complex.map(d["pb_best_target"])
    # need ligand heavy atoms for partial correlations
    lig = pd.read_csv(f"{ND}/ligand_novelty_v2020.csv").set_index("complex").ligand_heavy_atoms
    T["ligand_heavy_atoms"] = T.complex.map(lig)

    # --- exposure summary (one row per complex) -------------------------------------------------------------
    U = T.drop_duplicates("complex")
    rows = []
    for ref in REFS:
        v = U[f"pb_identity@{ref}"]
        same = U[f"best@{ref}"].fillna("").str[:4].str.lower() == U.complex.str[:4].str.lower()
        rows.append(dict(reference=REFS[ref], n=len(U), mean_identity=v.mean(), frac_lt30=(v < 30).mean(),
                         frac_ge95=(v >= 95).mean(), frac_100=(v >= 99.99).mean(), n_same_pdb_entry=int(((v >= 99.99) & same).sum())))
    S = pd.DataFrame(rows); S.to_csv(f"{out}/dd_pool_exposure.csv", index=False)
    lt = U[["pb_identity@v2020", "pb_identity@diffdock_pm", "pb_identity@diffdock_full"]].corr(method="spearman")
    print(S.round(3).to_string(index=False)); print(lt.round(2))

    # --- C1 / C3 ---------------------------------------------------------------------------------------------
    c1, c3 = [], []
    for config, g in T.groupby("config"):
        flag = config == "sde_20_default"
        for (kind, ref), ax in names.items():
            for oc, lab in [("top1_success", "top1")]:
                d = g.dropna(subset=[ax, oc]); r, lo, hi, se, p = r3.spearman(d[ax], d[oc])
                c1.append(dict(config=config, default=flag, axis=kind, reference=ref, outcome=lab, n=len(d), rate=d[oc].mean(),
                               rho=r, ci_lo=lo, ci_hi=hi, se=se, p=p))
            d = g.dropna(subset=[ax, "mira_symrmsd"]); r, lo, hi, se, p = r3.spearman(d[ax], d.mira_symrmsd)
            row = dict(config=config, default=flag, axis=kind, reference=ref, n=len(d), rho=r, ci_lo=lo, ci_hi=hi, se=se, p=p,
                       mde_rho_80pct_power=2.8 * se)
            dp = g.dropna(subset=[ax, "mira_symrmsd"] + r3.CONTROLS)
            if len(dp) >= 30:
                pr = r3.partial_spearman(dp[ax].values, dp.mira_symrmsd.values, dp[r3.CONTROLS].values.astype(float))
                row.update(partial_rho=pr[0], partial_p=pr[4])
            c3.append(row)
    C1, C3 = pd.DataFrame(c1), pd.DataFrame(c3)
    C1.to_csv(f"{out}/dd_pool_c1.csv", index=False); C3.to_csv(f"{out}/dd_pool_c3.csv", index=False)

    # --- C2 bins, default config -----------------------------------------------------------------------------
    g = T[T.config == "sde_20_default"]; c2 = []
    for (kind, ref), ax in names.items():
        if kind == "pb_identity": b = pd.cut(g[ax], r3.SCHEMES["pb90"][0], labels=r3.SCHEMES["pb90"][1])
        else: b = r3.add_bins(g, ax)
        for lab, d in g.groupby(b, observed=False):
            dd = d.dropna(subset=["top1_success"])
            c2.append(dict(axis=kind, reference=ref, bin=lab, n=len(d), top1=dd.top1_success.mean(), top1_se=r3.boot_se(dd.top1_success),
                           mira=d.mira_symrmsd.mean(), mira_se=r3.boot_se(d.mira_symrmsd)))
    C2 = pd.DataFrame(c2); C2.to_csv(f"{out}/dd_pool_c2_bins.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\n=== default config (sde_20): rho vs top-1 and vs MIRA ===")
    a = C1[C1["default"]][["axis", "reference", "n", "rho", "ci_lo", "ci_hi", "p"]].rename(columns=lambda c: c if c in ("axis", "reference", "n") else "acc_" + c)
    b = C3[C3["default"]][["axis", "reference", "rho", "ci_lo", "ci_hi", "p", "partial_rho"]].rename(columns=lambda c: c if c in ("axis", "reference") else "mira_" + c)
    print(a.merge(b, on=["axis", "reference"]).round(3).to_string(index=False))
    print("\n=== bins (default config) ==="); print(C2.round(3).to_string(index=False))
    print("\n=== all configs: pb_identity, rho vs top-1 / MIRA ===")
    x = C1[C1.axis == "pb_identity"][["config", "reference", "rho", "p"]].merge(
        C3[C3.axis == "pb_identity"][["config", "reference", "rho", "p"]], on=["config", "reference"], suffixes=("_top1", "_mira"))
    print(x.round(3).to_string(index=False))
    figure(C2, figs)

def figure(C2, figdir):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, SUB = "#191919", "#666666"; COL = {"v2020": "#9aa0a6", "diffdock_pm": "#257de0", "diffdock_full": "#0b3d91"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": SUB, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
    d = C2[C2.axis == "pb_identity"]; labs = r3.SCHEMES["pb90"][1]
    for k, (col, yl) in enumerate([("top1", "Top-1 success (RMSD < 2 Å)"), ("mira", "MIRA (calibrated = 0.683)")]):
        for j, ref in enumerate(["v2020", "diffdock_pm", "diffdock_full"]):
            s = d[d.reference == ref].set_index("bin").loc[labs]; x = np.arange(3) + (j - 1) * 0.22
            ax[k].errorbar(x, s[col], yerr=s[col + "_se"], fmt="o", ms=5, color=COL[ref], capsize=2, lw=1.2, label=REFS[ref])
            if k == 0:
                for xi, n in zip(x, s.n): ax[k].annotate(str(int(n)), (xi, 0.02), ha="center", fontsize=7, color=COL[ref])
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(labs); ax[k].set_ylabel(yl)
        ax[k].set_xlabel("Max. protein sequence identity to reference (%)"); ax[k].grid(axis="y", color="#e6e6e6")
    ax[0].set_ylim(0, 1); ax[1].axhline(0.683, color=SUB, lw=0.8, ls=":")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left", title="Reference set", title_fontsize=8)
    fig.suptitle("DiffDock-L (sde_20): same complexes, three reference sets; ±1 bootstrap SE; numbers = bin sizes", fontsize=8.5, color=SUB)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_dd_pool_bins.png"), dpi=200); plt.close(fig)

if __name__ == "__main__":
    main()
