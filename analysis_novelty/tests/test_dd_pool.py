"""Sanity checks for the DiffDock-L training-pool references (PDBbind + MOAD [+ vdM])."""
import json, os
import pandas as pd
import pytest

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
REF = json.load(open(os.path.join(DATA, "reference_sets.json")))["models"]
POOL = json.load(open(os.path.join(DATA, "dd_pool_reference.json")))

def test_pool_is_superset_of_pdbbind_train_val():
    assert set(REF["diffdock_train"]["ids"]) <= set(REF["diffdock_pm"]["ids"])
    assert len(REF["diffdock_pm"]["ids"]) == len(set(REF["diffdock_pm"]["ids"]))

def test_moad_part_matches_loader_filters():
    assert POOL["n_clusters_found"] == POOL["n_clusters_split"] == 346       # all PDBBind ECOD groups exist in MOAD
    assert POOL["n_dropped_2019"] > 0 and POOL["n_released_2019_plus"] == 56272
    assert len(POOL["moad_ids"]) == POOL["n_moad_ids"]
    assert set(POOL["moad_ids"]) | set(REF["diffdock_train"]["ids"]) == set(REF["diffdock_pm"]["ids"])

def test_no_posebusters_entry_in_pdbbind_moad():
    t = pd.read_csv(os.path.join(DATA, "novelty_table.csv"))
    pb = {c[:4].lower() for c in t[t.dataset == "posebusters"].complex}
    assert not pb & set(REF["diffdock_pm"]["ids"])                           # MOAD is time-split (pre-2019)

def test_identity_grows_with_nested_reference_sets():
    d = {r: pd.read_csv(os.path.join(DATA, "novelty", f"pb_identity_{r}.csv")).set_index("complex").pb_identity
         for r in ["diffdock_train", "diffdock_pm", "diffdock_full"]}
    for v in d.values(): assert v.between(0, 100).all()
    # nested sets -> identity cannot decrease (tolerance: the MMseqs candidate list is capped, so tiny noise is possible)
    assert ((d["diffdock_pm"] - d["diffdock_train"]) > -2).mean() > 0.99
    assert ((d["diffdock_full"] - d["diffdock_pm"]) > -2).mean() > 0.99
    assert d["diffdock_full"].mean() > d["diffdock_pm"].mean() > d["diffdock_train"].mean()
