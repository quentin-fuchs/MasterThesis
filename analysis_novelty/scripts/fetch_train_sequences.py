#!/usr/bin/env python3
"""Extract protein sequences of each model's training reference set from pdb_seqres.

pdb_seqres.txt.gz (wwPDB) is a moving file; the pull date and sha256 are recorded in
the output metadata so the methods section can state exactly which snapshot was used.
Download it once, on the laptop, into its own directory, e.g.
    curl -fsSL -o pdb_seqres.txt.gz https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz

Sequences are SEQRES (full construct) -- the test side uses ATOM-derived sequences, so
unresolved residues count as unaligned on the test side only. MMseqs2 handles this via
the qcov filter downstream.

Usage:
    python -I scripts/fetch_train_sequences.py \
        --seqres C:/work/docking/downloads/pdb_seqres/pdb_seqres.txt.gz \
        --reference-sets data/reference_sets.json --out-dir data/train_fastas
"""
import argparse, gzip, hashlib, json, os, re

HDR = re.compile(r"^>(\w{4})_(\S+) mol:(\w+) length:(\d+)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqres", required=True)
    ap.add_argument("--reference-sets", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--pulled-at", default=None, help="ISO date of download (pulled_at.txt)")
    a = ap.parse_args()

    ref = json.load(open(a.reference_sets))["models"]
    ids = {m: {i.lower() for i in v["ids"]} for m, v in ref.items()}
    os.makedirs(a.out_dir, exist_ok=True)
    outs = {m: open(os.path.join(a.out_dir, f"train_receptors_{m}.fasta"), "w") for m in ids}
    seen = {m: set() for m in ids}
    nchain = {m: 0 for m in ids}

    with gzip.open(a.seqres, "rt") as f:
        hdr = None
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                hdr = HDR.match(line)
                continue
            if hdr is None: continue
            pid, chain, mol, _ = hdr.groups(); pid = pid.lower(); hdr = None
            if mol != "protein" or len(line) < a.min_len: continue
            for m in ids:
                if pid in ids[m]:
                    outs[m].write(f">{pid}|{chain}\n{line}\n")
                    seen[m].add(pid); nchain[m] += 1
    for o in outs.values(): o.close()

    sha = hashlib.sha256(open(a.seqres, "rb").read()).hexdigest()
    meta = {"seqres_sha256": sha, "pulled_at": a.pulled_at, "min_len": a.min_len, "models": {}}
    for m in ids:
        missing = sorted(ids[m] - seen[m])
        meta["models"][m] = {"n_reference_ids": len(ids[m]), "n_ids_with_protein": len(seen[m]),
                             "n_chains": nchain[m], "n_missing": len(missing), "missing_ids": missing}
        print(f"{m:10s} ids={len(ids[m])}  with protein seq={len(seen[m])}  chains={nchain[m]}  missing={len(missing)}")
    json.dump(meta, open(os.path.join(a.out_dir, "train_fastas_meta.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
