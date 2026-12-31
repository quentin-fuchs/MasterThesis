#!/usr/bin/env python3
"""Direction 3 -- accuracy and posterior calibration (MIRA) against training-set novelty.

Headless and deterministic (fixed seeds). Reads data/novelty_table.csv, writes results/*.csv
and figures/*.png. Only PoseBusters rows are used (the DiffDock/PDBBind rows are in-distribution
by construction and carry no novelty).

  C1  accuracy gate: does top-1 success trend with novelty at all? (Spearman + logistic OR/SD).
      If accuracy is flat, a flat MIRA is uninformative, so this gates the whole story.
  C2  binning: PoseBusters bins [0,30], (30,90], (90,100] on PoseBusters-exact identity;
      the same bins for pocket identity (same percent scale; quantile terciles collapse because
      ~25% of values are 0 and >33% are 100); terciles for ligand Tanimoto (no field convention).
      Error bars in the C2 bin figure are +-1 bootstrap SE (the std of 500 bootstrap means over
      complexes, ddof=1, rng seed 42), i.e. the thesis' convention (molcalib.mira.bootstrap_mira,
      used for every MIRA error bar in the report), applied to MIRA and, as the thesis has no
      top-1 error bars, to the 0/1 top-1 indicator. They are NOT 95% CIs. Columns top1_lo/top1_hi and
      mira_lo/mira_hi in results/c2_bins*.csv hold mean -/+ 1 SE (top1_se, mira_se); the earlier
      95% intervals are kept as top1_ci95_wilson_lo/_hi and mira_ci95_boot_lo/_hi.
  C3  continuous: Spearman rho(MIRA, axis) with BCa 95% CI; partial Spearman controlling
      n_rot_bonds + ligand heavy atoms; per-manifold (translation/rotation/torsion) rho;
      the standard error and the minimum |rho| detectable at 80% power (2.8 SE), so that a
      null is reported with the effect size it could have excluded.

Multiplicity: BH-adjusted p across every row of each table (conservative -- configs of one
model are not independent). Treat the two DEFAULT configs as the primary analysis and the rest
as robustness.
"""
import argparse, os, warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr, bootstrap, t as tdist
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

warnings.filterwarnings("ignore")
SEED, NBOOT = 20261230, 4000
AXES = {"pb_identity": "Protein sequence identity to PDBbind v2020 (%)",
        "pocket_pident": "Pocket sequence identity (%)",
        "ligand_tanimoto": "Ligand ECFP4 Tanimoto to training ligands"}
DEFAULT = {("diffdock", "sde_20_default"), ("sigmadock", "ode_25_default")}
SCHEMES = {"pb90": ([-1e-9, 30, 90, 100], ["[0,30]", "(30,90]", "(90,100]"]),   # PoseBusters Fig. 4
           "sd95": ([-1e-9, 30, 95, 100], ["[0,30]", "(30,95]", "(95,100]"])}   # SigmaDock Fig. 4 / Table 4
PB_BINS, PB_LAB = SCHEMES["pb90"]
MANIFOLDS = ["mira_translation", "mira_rotation", "mira_torsion"]
CONTROLS = ["n_rot_bonds", "ligand_heavy_atoms"]
MIRA_NULL = (2 / 3) * (41 / 40)          # S = 40 samples

def rho_vec(x, y, axis=-1):
    rx, ry = rankdata(x, axis=axis), rankdata(y, axis=axis)
    rx = rx - rx.mean(axis=axis, keepdims=True); ry = ry - ry.mean(axis=axis, keepdims=True)
    return (rx * ry).sum(axis=axis) / np.sqrt((rx ** 2).sum(axis=axis) * (ry ** 2).sum(axis=axis))

def spearman(x, y):
    """rho, BCa 95% CI, bootstrap SE, asymptotic p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 20 or np.ptp(x) == 0 or np.ptp(y) == 0: return (np.nan,) * 5
    r, p = spearmanr(x, y)
    try:
        b = bootstrap((x, y), rho_vec, paired=True, vectorized=True, n_resamples=NBOOT,
                      method="BCa", random_state=SEED)
    except Exception:
        b = bootstrap((x, y), rho_vec, paired=True, vectorized=True, n_resamples=NBOOT,
                      method="percentile", random_state=SEED)
    return r, b.confidence_interval.low, b.confidence_interval.high, b.standard_error, p

def partial_spearman(x, y, Z):
    """Partial Spearman: rank everything, residualise x and y on [1, ranked Z], correlate.
    Percentile bootstrap CI over rows; p from the t-test with n-2-k dof."""
    def one(idx):
        rk = lambda a: rankdata(a[idx])
        X = np.column_stack([np.ones(len(idx))] + [rk(Z[:, j]) for j in range(Z.shape[1])])
        res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        return np.corrcoef(res(rk(x)), res(rk(y)))[0, 1]
    n, k = len(x), Z.shape[1]
    r = one(np.arange(n)); rng = np.random.default_rng(SEED)
    bs = np.array([one(rng.integers(0, n, n)) for _ in range(1500)])
    tstat = r * np.sqrt((n - 2 - k) / (1 - r ** 2)); p = 2 * tdist.sf(abs(tstat), n - 2 - k)
    return r, *np.percentile(bs, [2.5, 97.5]), bs.std(ddof=1), p

def boot_se(v, n=500, seed=42):
    """Thesis error bar: std (ddof=1) of n bootstrap means over complexes. Re-implements
    molcalib.mira.bootstrap_mira (same n, seed and rng.choice call) so this script needs no torch."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2: return np.nan
    rng = np.random.default_rng(seed)
    return float(np.std([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)], ddof=1))

def boot_mean_ci(v, n=2000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    rng = np.random.default_rng(SEED)
    m = np.array([rng.choice(v, len(v)).mean() for _ in range(n)])
    return v.mean(), *np.percentile(m, [2.5, 97.5])

def prep(path):
    t = pd.read_csv(path); t = t[t.dataset == "posebusters"].copy()
    lig = t.groupby("complex").ligand_heavy_atoms.first()
    t["ligand_heavy_atoms"] = t.complex.map(lig)
    return t

def tercile_edges(t, axis):
    u = t.drop_duplicates("complex")[axis]
    return np.unique(np.quantile(u, [0, 1 / 3, 2 / 3, 1]))

def add_bins(t, axis, edges=None):
    if axis in ("pb_identity", "pocket_pident"):      # both are percent identity -> same PoseBusters bins
        return pd.cut(t[axis], PB_BINS, labels=PB_LAB)
    edges = tercile_edges(t, axis) if edges is None else edges
    edges = edges.copy(); edges[0] -= 1e-9
    labs = [f"T{i + 1}" for i in range(len(edges) - 1)]
    return pd.cut(t[axis], edges, labels=labs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/novelty_table.csv")
    ap.add_argument("--out", default="results"); ap.add_argument("--figs", default="figures")
    ap.add_argument("--bin-scheme", choices=list(SCHEMES), default="pb90")
    ap.add_argument("--tag", default="", help="suffix for the C2 table and bin figure, e.g. _sd95")
    a = ap.parse_args()
    global PB_BINS, PB_LAB; PB_BINS, PB_LAB = SCHEMES[a.bin_scheme]
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.figs, exist_ok=True)
    T = prep(a.table)
    cells = T.groupby(["model", "config"]).size().index.tolist()
    c1, c2, c3, c3m = [], [], [], []

    for model, config in cells:
        g = T[(T.model == model) & (T.config == config)]
        flag = (model, config) in DEFAULT
        for ax in AXES:
            for out_col, lab in [("top1_success", "top1"), ("oracle_success", "oracle_any_pose")]:
                d = g.dropna(subset=[ax, out_col]); r, lo, hi, se, p = spearman(d[ax], d[out_col])
                row = dict(model=model, config=config, default=flag, axis=ax, outcome=lab, n=len(d),
                           rate=d[out_col].mean(), rho=r, ci_lo=lo, ci_hi=hi, se=se, p=p)
                if lab == "top1":
                    dp = g.dropna(subset=[ax, out_col] + CONTROLS)
                    if len(dp) >= 30:
                        pr = partial_spearman(dp[ax].values, dp[out_col].values, dp[CONTROLS].values.astype(float))
                        row.update(partial_rho=pr[0], partial_lo=pr[1], partial_hi=pr[2], partial_p=pr[4])
                    z = (d[ax] - d[ax].mean()) / d[ax].std()
                    try:
                        m = sm.Logit(d[out_col], sm.add_constant(z)).fit(disp=0)
                        row.update(odds_ratio_per_sd=float(np.exp(m.params.iloc[1])), p_logit=float(m.pvalues.iloc[1]))
                    except Exception:
                        row.update(odds_ratio_per_sd=np.nan, p_logit=np.nan)
                c1.append(row)

            b = add_bins(g, ax)
            for lab_, d in g.groupby(b, observed=False):
                dd = d.dropna(subset=["top1_success"])
                wlo, whi = proportion_confint(dd.top1_success.sum(), len(dd), method="wilson") if len(dd) else (np.nan,) * 2
                mm, blo, bhi = boot_mean_ci(d.mira_symrmsd) if len(d) else (np.nan,) * 3
                t1, t1se, mse = dd.top1_success.mean(), boot_se(dd.top1_success), boot_se(d.mira_symrmsd)
                c2.append(dict(model=model, config=config, default=flag, axis=ax, bin=lab_, n=len(d),
                               top1=t1, top1_se=t1se, top1_lo=t1 - t1se, top1_hi=t1 + t1se,      # thesis: +-1 bootstrap SE
                               oracle=d.oracle_success.mean(),
                               mira=mm, mira_se=mse, mira_lo=mm - mse, mira_hi=mm + mse,
                               top1_ci95_wilson_lo=wlo, top1_ci95_wilson_hi=whi,                 # earlier 95% intervals
                               mira_ci95_boot_lo=blo, mira_ci95_boot_hi=bhi))

            d = g.dropna(subset=[ax, "mira_symrmsd"]); r, lo, hi, se, p = spearman(d[ax], d.mira_symrmsd)
            row = dict(model=model, config=config, default=flag, axis=ax, n=len(d), rho=r, ci_lo=lo, ci_hi=hi,
                       se=se, p=p, mde_rho_80pct_power=2.8 * se)
            dp = g.dropna(subset=[ax, "mira_symrmsd"] + CONTROLS)
            row["n_partial"] = len(dp)
            if len(dp) >= 30:
                pr = partial_spearman(dp[ax].values, dp.mira_symrmsd.values, dp[CONTROLS].values.astype(float))
                row.update(partial_rho=pr[0], partial_lo=pr[1], partial_hi=pr[2], partial_p=pr[4])
            c3.append(row)
            for mf in MANIFOLDS:
                d = g.dropna(subset=[ax, mf])
                if len(d) >= 30:
                    r, lo, hi, se, p = spearman(d[ax], d[mf])
                    c3m.append(dict(model=model, config=config, default=flag, axis=ax, manifold=mf, n=len(d),
                                    rho=r, ci_lo=lo, ci_hi=hi, se=se, p=p))

    def bh(df, col="p"):
        ok = df[col].notna(); df[col + "_bh"] = np.nan
        df.loc[ok, col + "_bh"] = multipletests(df.loc[ok, col], method="fdr_bh")[1]; return df
    C1, C3, C3M = bh(pd.DataFrame(c1)), bh(pd.DataFrame(c3)), bh(pd.DataFrame(c3m))
    C2 = pd.DataFrame(c2)
    for name, df in [("c1_accuracy_vs_novelty", C1), ("c2_bins" + a.tag, C2), ("c3_mira_vs_novelty", C3),
                     ("c3_mira_manifolds_vs_novelty", C3M)]:
        df.to_csv(os.path.join(a.out, name + ".csv"), index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    f = lambda x: x.round(3)
    print("\n=== C1  accuracy gate (default configs) ===")
    print(f(C1[C1["default"] & (C1.outcome == "top1")][["model", "axis", "n", "rate", "rho", "ci_lo", "ci_hi", "p", "odds_ratio_per_sd", "p_logit", "partial_rho", "partial_lo", "partial_hi", "partial_p"]]).to_string(index=False))
    print("\n=== C2  PoseBusters bins on pb_identity (default configs) ===")
    print(f(C2[C2["default"] & (C2.axis == "pb_identity")][["model", "bin", "n", "top1", "top1_lo", "top1_hi", "mira", "mira_lo", "mira_hi"]]).to_string(index=False))
    print("\n=== C3  rho(MIRA, axis) (default configs) ===")
    print(f(C3[C3["default"]][["model", "axis", "n", "rho", "ci_lo", "ci_hi", "p", "mde_rho_80pct_power", "n_partial", "partial_rho", "partial_lo", "partial_hi", "partial_p"]]).to_string(index=False))
    print_adjacent_tests(C2 if False else T)
    figures(C1, C2, C3, a.figs, a.tag, T)

def print_adjacent_tests(T):
    """Is the drop from the middle to the top bin real? Fisher exact on top-1 counts, default configs."""
    from scipy.stats import fisher_exact
    print("\n=== middle vs top bin, top-1 success (Fisher exact, default configs) ===")
    for (m, c) in sorted(DEFAULT):
        g = T[(T.model == m) & (T.config == c)].dropna(subset=["pb_identity", "top1_success"])
        b = pd.cut(g.pb_identity, PB_BINS, labels=PB_LAB)
        mid, top = g[b == PB_LAB[1]].top1_success, g[b == PB_LAB[2]].top1_success
        odds, p = fisher_exact([[mid.sum(), len(mid) - mid.sum()], [top.sum(), len(top) - top.sum()]])
        print(f"{m:10s} {PB_LAB[1]} {mid.mean():.3f} (n={len(mid)}) vs {PB_LAB[2]} {top.mean():.3f} (n={len(top)})  diff={top.mean()-mid.mean():+.3f}  Fisher p={p:.3f}")

def figures(C1, C2, C3, figdir, tag="", T=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"diffdock": "#257de0", "sigmadock": "#f47230"}; MK = {"diffdock": "o", "sigmadock": "s"}
    NAME = {"diffdock": "DiffDock-L", "sigmadock": "SigmaDock"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": SUB, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False})

    XLAB = {"pb_identity": "Max. protein sequence identity to PDBbind v2020 (%)",
            "pocket_pident": "Pocket sequence identity to PDBbind v2020 (%)",
            "ligand_tanimoto": "Max. ligand ECFP4 Tanimoto to training ligands"}

    def bin_fig(axn, fname):
        """2x2 binned figure (rows: top-1, MIRA; cols: DiffDock-L, SigmaDock; default configs) for one similarity axis."""
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex="col")
        B = C2[C2["default"] & (C2.axis == axn)]
        notes = []
        for j, m in enumerate(["diffdock", "sigmadock"]):
            d = B[B.model == m].set_index("bin")
            labs = list(PB_LAB) if axn in ("pb_identity", "pocket_pident") else sorted(d.index, key=str)   # T1..Tk
            d = d.loc[labs]; x = np.arange(len(labs))
            for i, (v, lo, hi, yl) in enumerate([("top1", "top1_lo", "top1_hi", "Top-1 success (RMSD < 2 Å)"),
                                                 ("mira", "mira_lo", "mira_hi", "MIRA (symRMSD)")]):
                ax = axs[i, j]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
                ax.errorbar(x, d[v], yerr=[d[v] - d[lo], d[hi] - d[v]], color=COL[m], marker=MK[m], ms=7,
                            mfc=COL[m], mec="white", mew=1.2, lw=1.8, capsize=3)
                if i == 1: ax.axhline(MIRA_NULL, color=SUB, lw=1, ls=(0, (4, 3))); ax.text(x[-1] + .35, MIRA_NULL + .002, "calibrated (0.683)", ha="right", va="bottom", fontsize=7.5, color=SUB)
                ax.set_ylabel(yl if j == 0 else "")
                y0, y1 = (0.25, 1.0) if i == 0 else (0.60, 0.70)
                lo_, hi_ = d[lo].min(), d[hi].max()
                if lo_ < y0 or hi_ > y1:                      # widen for this figure only
                    y0, y1 = min(y0, lo_ - .02), max(y1, hi_ + .02); notes.append(f"{m}/{v}")
                ax.set_ylim(y0, y1)
                if i == 0: ax.set_title(NAME[m], color=INK, fontsize=10, loc="left", fontweight="bold")
            if axn == "ligand_tanimoto":                       # tick = actual tercile range + this model's n
                e = tercile_edges(T[(T.model == m) & (T.config == dict(DEFAULT)[m])], axn)
                ticks = [f"{'[' if k == 0 else '('}{e[k]:.2f},{e[k + 1]:.2f}]\nn={n}" for k, n in enumerate(d.n)]
            else:
                ticks = [f"{l}\nn={n}" for l, n in zip(labs, d.n)]
            axs[1, j].set_xticks(x, ticks)
            axs[1, j].set_xlabel(XLAB[axn])
        foot = "Error bars: \u00b11 bootstrap SE over complexes (500 resamples), not 95% CIs"
        if axn == "pocket_pident":
            nh = {m: T[(T.model == m) & (T.config == dict(DEFAULT)[m])].drop_duplicates("complex").pocket_has_hit.eq(0).sum() for m in COL}
            nt = {m: T[(T.model == m) & (T.config == dict(DEFAULT)[m])].complex.nunique() for m in COL}
            foot = (f"Complexes with no detectable pocket homologue get identity 0 and sit in the first bin "
                    f"(DiffDock-L {nh['diffdock']}/{nt['diffdock']}, SigmaDock {nh['sigmadock']}/{nt['sigmadock']}).\n" + foot)
        fig.text(0.99, 0.003, foot, ha="right", va="bottom", fontsize=7, color=SUB, linespacing=1.3)
        fig.tight_layout(rect=(0, 0.035 if axn == "pocket_pident" else 0.02, 1, 1))
        fig.savefig(os.path.join(figdir, fname), dpi=200); plt.close(fig)
        if notes: print(f"[{fname}] widened y-limits for: {notes}")

    bin_fig("pb_identity", "fig_c2_bins" + tag + ".png")
    bin_fig("pocket_pident", "fig_c2_bins_pocket_pident" + tag + ".png")
    if tag == "": bin_fig("ligand_tanimoto", "fig_c2_bins_ligand_tanimoto.png")   # terciles: no scheme variants

    rows = [(m, ax) for ax in AXES for m in ["diffdock", "sigmadock"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4)); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    y, ticks, labs = 0, [], []
    for axn in AXES:
        for metric, df, filled in [("Top-1 success", C1[C1["default"] & (C1.outcome == "top1")], True),
                                   ("MIRA", C3[C3["default"]], False)]:
            for m in ["diffdock", "sigmadock"]:
                r = df[(df.model == m) & (df.axis == axn)].iloc[0]
                ax.errorbar(r.rho, y, xerr=[[r.rho - r.ci_lo], [r.ci_hi - r.rho]], color=COL[m], marker=MK[m], ms=7,
                            mfc=COL[m] if filled else "white", mec=COL[m], mew=1.6, lw=1.6, capsize=3)
                y += 1
        y += 0.8
    ax.axvline(0, color=SUB, lw=1); ax.set_xlabel("Spearman ρ with similarity to the training set (95% CI)\nρ > 0: higher when the target/ligand is more familiar")
    yy = 0
    for axn in AXES:
        ax.text(-0.445, yy - 0.75, AXES[axn].replace(" to PDBbind v2020", "").replace(" to training ligands", ""), fontsize=8.5, fontweight="bold", va="center", ha="left")
        yy += 4.8
    ax.set_yticks([]); ax.set_ylim(14.2, -1.6); ax.set_xlim(-0.45, 0.45)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", color=COL["diffdock"], mfc=COL["diffdock"], label="DiffDock-L"),
                       Line2D([], [], marker="s", color=COL["sigmadock"], mfc=COL["sigmadock"], label="SigmaDock"),
                       Line2D([], [], marker="o", color=SUB, mfc=SUB, ls="", label="filled = top-1 success"),
                       Line2D([], [], marker="o", color=SUB, mfc="white", ls="", label="hollow = MIRA")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_c3_forest.png"), dpi=200); plt.close(fig)

if __name__ == "__main__":
    main()
