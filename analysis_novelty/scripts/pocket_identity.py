#!/usr/bin/env python3
"""Global and pocket-restricted sequence identity from MMseqs2 alignments.

Input : hits_<model>.m8 (run_mmseqs.py), test_pocket_positions.json (extract_test_receptors.py),
        reference_sets.json.
Output: global_pocket_identity_<model>.csv -- one row per test complex.

Definitions (per query chain, then max over the ligand-contacting chains):
  global_pident   max `pident` over hits with qcov >= --min-qcov.   0 if no hit qualifies.
  pocket_pident   among hits with pocket_cov >= --min-pocket-cov: max over hits of
                  (identical aligned pocket residues) / (aligned pocket residues).  0 if none.
  pocket_cov      pocket_cov of the hit that attains pocket_pident.
An unaligned pocket is MORE novel, so complexes with no qualifying hit are kept with 0 and a
`*_has_hit` flag rather than dropped (dropping would bias the axis toward familiar targets).
The pocket is walked through the qaln/taln backtrace, so no structural alignment is needed.
"""
import argparse, csv, json, os, sys
from collections import defaultdict

COLS = "query,target,pident,qcov,tcov,alnlen,evalue,qstart,qend,tstart,tend,qaln,taln".split(",")

def pocket_stats(qstart, qaln, taln, pocket):
    """Walk the backtrace. qstart is 1-based (MMseqs). Returns
    (n_pocket_aligned, n_pocket_identical, sorted list of aligned pocket positions)."""
    qpos = qstart - 1
    aligned, ident = [], 0
    for qc, tc in zip(qaln, taln):
        if qc == "-":                      # gap in query: consumes target only
            continue
        if qpos in pocket and tc != "-":
            aligned.append(qpos)
            ident += (qc == tc)
        qpos += 1
    return len(aligned), ident, aligned

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", required=True)
    ap.add_argument("--pockets", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference-sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-qcov", type=float, default=0.5)
    ap.add_argument("--min-pocket-cov", type=float, default=0.5)
    a = ap.parse_args()

    pockets = json.load(open(a.pockets))
    refids = {i.lower() for i in json.load(open(a.reference_sets))["models"][a.model]["ids"]}
    best = defaultdict(lambda: {"g": 0.0, "gt": "", "p": 0.0, "pc": 0.0, "pt": "",
                                "g_hit": 0, "p_hit": 0})
    for line in open(a.hits):
        r = dict(zip(COLS, line.rstrip("\n").split("\t")))
        cplx, chain = r["query"].split("|")
        if cplx not in pockets or chain not in pockets[cplx]: continue
        pocket = set(pockets[cplx][chain])
        b = best[(cplx, chain)]
        if float(r["qcov"]) >= a.min_qcov and float(r["pident"]) > b["g"]:
            b["g"], b["gt"], b["g_hit"] = float(r["pident"]), r["target"], 1
        n_al, n_id, _ = pocket_stats(int(r["qstart"]), r["qaln"], r["taln"], pocket)
        cov = n_al / len(pocket)
        if cov >= a.min_pocket_cov and n_al:
            pid = 100.0 * n_id / n_al
            if pid > b["p"] or (pid == b["p"] and cov > b["pc"]):
                b["p"], b["pc"], b["pt"], b["p_hit"] = pid, cov, r["target"], 1

    rows, selfhits = [], 0
    for cplx, chains in pockets.items():
        cs = [best[(cplx, c)] for c in chains]
        g = max(cs, key=lambda b: b["g"]); p = max(cs, key=lambda b: (b["p"], b["pc"]))
        if cplx[:4].lower() in refids: selfhits += 1
        rows.append(dict(complex=cplx, n_chains=len(chains),
                         global_pident=g["g"], global_best_target=g["gt"], global_has_hit=g["g_hit"],
                         pocket_pident=p["p"], pocket_cov=p["pc"], pocket_best_target=p["pt"],
                         pocket_has_hit=p["p_hit"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{a.model}: wrote {len(rows)} complexes -> {a.out}")
    print(f"  no global hit: {sum(1-r['global_has_hit'] for r in rows)}   no pocket hit: {sum(1-r['pocket_has_hit'] for r in rows)}")
    if selfhits:
        print(f"  WARNING: {selfhits} test PDB IDs are inside the reference set (leakage!)", file=sys.stderr)

if __name__ == "__main__":
    main()
