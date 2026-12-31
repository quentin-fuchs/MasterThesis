#!/usr/bin/env python3
"""PoseBusters-exact sequence identity (Buttenschoen et al. 2024, Sect. 2.4 and Fig. 4).

Definition, verbatim from the paper: "sequence identity between two amino acid chains is the
number of exact residue matches after sequence alignment divided by the number of residues of
the query sequence. The sequence alignment used is the Smith-Waterman algorithm implemented in
Biopython using an open gap score of -11 and an extension gap score of -1 and the BLOSUM62
substitution matrix. Unknown amino acid residues are counted as mismatches." The per-complex
value is "the maximum sequence identity between all chains in the PoseBuster test protein and
all chains in the PDBBind General Set v2020".

Aligning every test chain against all ~43k reference chains is ~34M Smith-Waterman runs, so
candidates come from a sensitive MMseqs2 search (run_mmseqs.py --evalue 10 --tag _allchains,
-a, max-seqs 2000). Candidates are ranked by pident*alnlen, which is ~ the match count that
PoseBusters' numerator counts, and the top --top-k are re-aligned exactly. A query with NO
MMseqs2 candidate gets identity 0 and pb_has_hit=0: it is below anything detectable at E<=10,
so it is in the [0,30] bin either way, but the continuous value is a floor, not a measurement.

Usage:
    python -I scripts/pb_identity.py --hits C:/work/docking/mmseqs/hits_v2020_allchains.m8 \
        --queries data/test_receptors_allchains.fasta --targets data/train_fastas/train_receptors_v2020.fasta \
        --out data/novelty/pb_identity_v2020.csv
"""
import argparse, csv, os
from collections import defaultdict
from multiprocessing import Pool

from Bio import Align
from Bio.Align import substitution_matrices

COLS = "query,target,pident,qcov,tcov,alnlen,evalue,qstart,qend,tstart,tend,qaln,taln".split(",")
_ALN = None

def make_aligner():
    a = Align.PairwiseAligner()
    a.mode = "local"
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score, a.extend_gap_score = -11, -1
    return a

def pb_identity(q, t, aligner):
    """matches / len(q) for the best Smith-Waterman alignment. 'X' never counts as a match."""
    if not q or not t: return 0.0
    best = 0
    for aln in aligner.align(q, t):          # all co-optimal alignments -> take the max matches
        m = sum(1 for (qs, qe), (ts, te) in zip(*aln.aligned)
                for i in range(qe - qs) if q[qs + i] == t[ts + i] and q[qs + i] != "X")
        best = max(best, m)
        break                                 # Biopython's first optimal alignment, as PoseBusters
    return 100.0 * best / len(q)

def _work(job):
    global _ALN
    if _ALN is None: _ALN = make_aligner()
    qid, q, targets = job
    return qid, [(tid, pb_identity(q, ts, _ALN)) for tid, ts in targets]

_OK = set("ARNDCQEGHILKMFPSTWYVBZX*")
def sanitise(s):
    """Letters outside BLOSUM62's alphabet (U, O, J, lowercase...) -> 'X' = unknown = mismatch (PoseBusters Sect. 2.4)."""
    return "".join(c if c in _OK else "X" for c in s.upper())

def read_fasta(p):
    out, k = {}, None
    for line in open(p):
        line = line.strip()
        if line.startswith(">"): k = line[1:].split()[0]; out[k] = []
        elif k: out[k].append(line)
    return {k: sanitise("".join(v)) for k, v in out.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", required=True); ap.add_argument("--queries", required=True)
    ap.add_argument("--targets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()

    Q, T = read_fasta(a.queries), read_fasta(a.targets)
    cand = defaultdict(dict)
    for line in open(a.hits):
        r = dict(zip(COLS, line.split("\t")))
        score = float(r["pident"]) * int(r["alnlen"])
        d = cand[r["query"]]
        if score > d.get(r["target"], -1): d[r["target"]] = score
    jobs = []
    for qid, q in Q.items():
        top = sorted(cand.get(qid, {}).items(), key=lambda kv: -kv[1])[:a.top_k]
        jobs.append((qid, q, [(t, T[t]) for t, _ in top]))
    print(f"{len(jobs)} query chains, {sum(len(j[2]) for j in jobs)} Smith-Waterman alignments, {a.procs} procs")

    with Pool(a.procs) as pool:
        res = dict(pool.imap_unordered(_work, jobs, chunksize=4))

    per = defaultdict(lambda: {"id": 0.0, "t": "", "hit": 0, "chain": ""})
    for qid, lst in res.items():
        cplx = qid.split("|")[0]
        for tid, v in lst:
            if v > per[cplx]["id"]: per[cplx].update(id=v, t=tid, hit=1, chain=qid.split("|")[1])
        per[cplx]                                   # ensure complexes without hits exist
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["complex", "pb_identity", "pb_best_target", "pb_best_query_chain", "pb_has_hit"])
        for c in sorted(per): w.writerow([c, round(per[c]["id"], 3), per[c]["t"], per[c]["chain"], per[c]["hit"]])
    print(f"wrote {a.out}: {len(per)} complexes; no candidate: {sum(1 - v['hit'] for v in per.values())}")

if __name__ == "__main__":
    main()
