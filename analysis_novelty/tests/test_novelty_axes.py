"""Unit tests for the similarity axes (plan verification items 4-6)."""
import importlib.util, json, os
import pandas as pd
import pytest

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

pbi, pocket = load("pb_identity"), load("pocket_identity")
AL = pbi.make_aligner()

def test_pb_identity_self_is_100():
    s = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    assert pbi.pb_identity(s, s, AL) == pytest.approx(100.0)

def test_pb_identity_is_normalised_by_query_length():
    q = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    assert pbi.pb_identity(q, q + "GGGGGGGGGGGGGGGGGG", AL) == pytest.approx(100.0)   # longer target: still 100
    assert pbi.pb_identity(q + "WWWWWWWWWWWWWWWWWWWW", q, AL) < 70                    # long unmatched query tail

def test_pb_identity_unknown_residues_are_mismatches():
    assert pbi.pb_identity("XXXXXXXXXXXXXXXX", "XXXXXXXXXXXXXXXX", AL) == 0.0

def test_pocket_backtrace_self_alignment_recovers_every_pocket_position():
    q = "ACDEFGHIKLMNPQRSTVWY"; pos = {2, 5, 9, 14}
    n, ident, aligned = pocket.pocket_stats(1, q, q, pos)
    assert (n, ident, aligned) == (4, 4, [2, 5, 9, 14])

def test_pocket_backtrace_handles_gaps_and_offset():
    # query residues 3..7 (qstart=4); a gap in the query consumes only target; a gap in the target skips a query residue
    qaln, taln = "DE--FGH", "DEWWFAH"      # query = D E F G H -> positions 3,4,5,6,7
    n, ident, aligned = pocket.pocket_stats(4, qaln, taln, {3, 5, 6})
    assert aligned == [3, 5, 6] and ident == 2          # F matches, G/A mismatch, D matches
    n2, _, al2 = pocket.pocket_stats(1, "AC-DE", "ACXD-", {2, 3})
    assert al2 == [2]                                     # query D=2 aligned, E=3 faces a target gap

def test_every_posebusters_complex_has_a_pocket_and_no_reference_leakage():
    P = json.load(open(os.path.join(DATA, "test_pocket_positions.json")))
    assert len(P) == 428 and all(len(v) >= 1 for v in P.values())
    ref = json.load(open(os.path.join(DATA, "reference_sets.json")))["models"]
    ids = {i for r in ref.values() for i in r["ids"]}
    assert not {c[:4].lower() for c in P} & ids, "PoseBusters complex found inside a training reference set"

def test_identity_distribution_is_broad_not_a_spike():
    p = pd.read_csv(os.path.join(DATA, "novelty", "pb_identity_v2020.csv"))
    assert (p.pb_identity == 100).mean() < 0.35        # item 6: a spike at 100 means the filter or reference is wrong
    assert (p.pb_identity < 30).mean() > 0.15          # PoseBusters is 2021+, a genuine low-identity tail must exist
