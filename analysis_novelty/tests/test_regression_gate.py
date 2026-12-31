"""Thesis-reproduction regression gate. If any of these fail, the join broke -- do not
interpret novelty results until fixed. Run: pytest analysis_novelty/tests -q"""
import os
import pandas as pd
import pytest

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
T = pd.read_csv(os.path.join(DATA, "per_complex_table.csv"))
CELL = ["model", "dataset", "config"]
MEAN = T.groupby(CELL).mean(numeric_only=True)

COUNTS = {("diffdock", "pdbbind", "sde_20_default"): 322,
          **{("diffdock", "posebusters", c): 305 for c in ["ode_20", "sde_10", "sde_20_default", "sde_20_t1", "sde_50"]},
          **{("sigmadock", "posebusters", c): 308 for c in ["ode_25_default", "sde_10", "sde_25", "sde_50"]}}

def test_row_counts():
    assert T.groupby(CELL).size().to_dict() == COUNTS

@pytest.mark.parametrize("cell,col,val", [
    (("diffdock", "posebusters", "sde_20_default"), "mira_symrmsd", 0.633),
    (("diffdock", "posebusters", "sde_20_default"), "top1_success", 0.528),
    (("sigmadock", "posebusters", "ode_25_default"), "mira_symrmsd", 0.653),
    (("sigmadock", "posebusters", "sde_25"), "mira_symrmsd", 0.661),
    (("sigmadock", "posebusters", "sde_10"), "mira_symrmsd", 0.675),
    (("diffdock", "posebusters", "sde_20_default"), "mira_translation", 0.6315),
    (("diffdock", "posebusters", "sde_20_default"), "mira_rotation", 0.6485),
    (("diffdock", "posebusters", "sde_20_default"), "mira_torsion", 0.6423),
])
def test_thesis_numbers(cell, col, val):
    assert MEAN.loc[cell, col] == pytest.approx(val, abs=6e-4)

def test_7XPO_UPG_sole_sigmadock_rmsd_omission():
    s = T[(T.model == "sigmadock") & T.top1_rmsd.isna()]
    assert set(s.complex) == {"7XPO_UPG"}

def test_novelty_table_complete():
    N = pd.read_csv(os.path.join(DATA, "novelty_table.csv"))
    pb = N[N.dataset == "posebusters"]
    assert len(pb) == 2757
    assert not pb[["pb_identity", "pocket_pident", "ligand_tanimoto"]].isna().any().any()
