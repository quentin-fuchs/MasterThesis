#!/usr/bin/env python3
"""Ligand novelty: max ECFP4 Tanimoto of each test ligand to the model's training ligands.

Two steps (the first needs network, run it on the laptop outside any sandbox):
  fetch   RCSB GraphQL -> nonpolymer chem-comp ids + SMILES for every reference PDB entry;
          cached to data/train_ligands_ccd.json (union of both reference sets).
  score   per model, max Tanimoto of the test ligand (read from <ID>_ligand.sdf, i.e. the
          exact ligand the model docked) against the reference ligands.

Reference ligands = every non-additive nonpolymer in the reference entries, filtered by
`--min-heavy` (drops ions / water-like solvents) and an explicit artefact list. This is a
SUPERSET of the PDBBind ligand (PDBBind keeps one ligand per entry; we cannot tell which
from the PDB entry alone), so the novelty reported is a conservative lower bound on true
novelty for PDBBind-only training. DiffDock-L additionally saw BindingMOAD ligands, which are
not included, so its ligand novelty is an UPPER bound. State both in the methods.

ECFP4 = Morgan radius 2, 2048 bits.
"""
import argparse, csv, json, os, subprocess, sys, time

GQL = "https://data.rcsb.org/graphql"
QUERY = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id nonpolymer_entities{
nonpolymer_comp{chem_comp{id} rcsb_chem_comp_descriptor{SMILES SMILES_stereo}}}}}"""

# crystallisation additives / buffers / cryoprotectants that survive the heavy-atom filter
ARTEFACTS = set("""GOL EDO PEG PGE PG4 PG0 P6G 1PE 2PE PE4 PE3 PEG PGO MPD MRD IPA ETH BME DTT TRS EPE MES
HEZ BU3 BUD ACT ACY FMT DMS SO4 PO4 CIT FLC TAR MLI MAL SUC TLA NO3 CAC OXL IMD NH4 FMT PTL""".split())

def fetch(ids, out, batch=150):
    cache = json.load(open(out)) if os.path.exists(out) else {}
    todo = [i for i in ids if i.upper() not in cache]
    print(f"fetch: {len(todo)} entries to query ({len(cache)} cached)")
    for k in range(0, len(todo), batch):
        chunk = [i.upper() for i in todo[k:k + batch]]
        payload = json.dumps({"query": QUERY, "variables": {"ids": chunk}})
        for attempt in range(4):
            # curl (system TLS store) rather than urllib: the conda python lacks the local CA bundle
            r = subprocess.run(["curl", "-fsS", "--max-time", "90", "-H", "Content-Type: application/json",
                                "--data-binary", "@-", GQL], input=payload, capture_output=True, text=True)
            if r.returncode == 0:
                resp = json.loads(r.stdout); break
            print("  retry", attempt, r.stderr.strip()[:200]); time.sleep(3 * (attempt + 1))
        else:
            sys.exit("RCSB fetch failed")
        got = {e["rcsb_id"]: e for e in (resp["data"]["entries"] or []) if e}
        for i in chunk:
            comps = {}
            for ne in (got.get(i, {}).get("nonpolymer_entities") or []):
                c = ne["nonpolymer_comp"]; d = c.get("rcsb_chem_comp_descriptor") or {}
                comps[c["chem_comp"]["id"]] = d.get("SMILES_stereo") or d.get("SMILES")
            cache[i] = comps
        json.dump(cache, open(out, "w"))
        print(f"  {min(k + batch, len(todo))}/{len(todo)}")
    return cache

def score(a):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    cache = json.load(open(a.cache))
    refsets = json.load(open(a.reference_sets))["models"]
    gen = lambda m: AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)

    comp_fp, bad = {}, 0
    for ent in cache.values():
        for cid, smi in ent.items():
            if cid in comp_fp or cid in ARTEFACTS or not smi: continue
            m = Chem.MolFromSmiles(smi)
            if m is None: bad += 1; continue
            if m.GetNumHeavyAtoms() >= a.min_heavy: comp_fp[cid] = gen(m)
    print(f"{len(comp_fp)} distinct reference ligand comps kept ({bad} unparsable)")

    test_fp = {}
    for d in sorted(os.listdir(a.test_root)):
        p = os.path.join(a.test_root, d, f"{d}_ligand.sdf")
        if os.path.exists(p):
            m = Chem.MolFromMolFile(p, removeHs=True)
            if m is not None: test_fp[d] = (gen(m), m.GetNumHeavyAtoms())
    print(f"{len(test_fp)} test ligands")

    os.makedirs(a.out_dir, exist_ok=True)
    for model, v in refsets.items():
        ids = {i.upper() for i in v["ids"]}
        cids = sorted({c for i in ids for c in cache.get(i, {}) if c in comp_fp})
        fps = [comp_fp[c] for c in cids]
        rows = []
        for d, (fp, nha) in test_fp.items():
            sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
            j = max(range(len(sims)), key=sims.__getitem__)
            rows.append(dict(complex=d, ligand_heavy_atoms=nha, ligand_tanimoto=round(sims[j], 4),
                             ligand_nn_comp=cids[j]))
        out = os.path.join(a.out_dir, f"ligand_novelty_{model}.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"{model}: {len(cids)} ref ligands -> {out}")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--reference-sets", required=True); f.add_argument("--cache", required=True)
    s = sub.add_parser("score")
    s.add_argument("--reference-sets", required=True); s.add_argument("--cache", required=True)
    s.add_argument("--test-root", dest="test_root", required=True); s.add_argument("--out-dir", dest="out_dir", required=True)
    s.add_argument("--min-heavy", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "fetch":
        ids = sorted({i for v in json.load(open(a.reference_sets))["models"].values() for i in v["ids"]})
        fetch(ids, a.cache)
    else:
        score(a)

if __name__ == "__main__":
    main()
