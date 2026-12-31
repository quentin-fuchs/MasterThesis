"""Usage: OUT=audit.csv python -I scripts/audit_pb_identity_exhaustive.py   (~20 min, 12 procs)
Independent audit: PoseBusters identity by BRUTE FORCE (no MMseqs candidate step) vs stored values.
Raw SW score over every reference chain -> top-30 by score re-aligned for exact identity."""
import csv, random, sys, os, heapq
from multiprocessing import Pool
from Bio import Align
from Bio.Align import substitution_matrices
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"
def fasta(p):
    d, k = {}, None
    for l in open(p):
        l = l.strip()
        if l.startswith(">"): k = l[1:].split()[0]; d[k] = []
        elif k: d[k].append(l)
    return {k: "".join(v) for k, v in d.items()}
OK = set("ARNDCQEGHILKMFPSTWYVBZX*")
clean = lambda s: "".join(c if c in OK else "X" for c in s)
Q = {k: clean(v) for k, v in fasta(A + "data/test_receptors_allchains.fasta").items()}; T = {k: clean(v) for k, v in fasta(A + "data/train_fastas/train_receptors_v2020.fasta").items()}
stored = {r["complex"]: r for r in csv.DictReader(open(A + "data/novelty/pb_identity_v2020.csv"))}
al = None
def mk():
    a = Align.PairwiseAligner(); a.mode = "local"; a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score, a.extend_gap_score = -11, -1; return a
def ident(q, t, a):
    aln = next(iter(a.align(q, t)))
    m = sum(1 for (qs, qe), (ts, te) in zip(*aln.aligned) for i in range(qe - qs) if q[qs + i] == t[ts + i] and q[qs + i] != "X")
    return 100.0 * m / len(q)
def job(qid):
    global al
    if al is None: al = mk()
    q = Q[qid]; top = heapq.nlargest(30, ((al.score(q, t), tid) for tid, t in T.items()))
    best = max(((ident(q, T[tid], al), tid) for _, tid in top))
    return qid, best
if __name__ == "__main__":
    random.seed(7)
    nohit = [c for c, r in stored.items() if r["pb_has_hit"] == "0"]
    rest = [c for c in stored if c not in nohit]
    pick = set(nohit) | set(random.sample(rest, 25))
    qs = [q for q in Q if q.split("|")[0] in pick]
    print(len(pick), "complexes,", len(qs), "chains,", len(T), "targets", flush=True)
    with Pool(12) as p: res = dict(p.map(job, qs, chunksize=1))
    per = {}
    for qid, (v, t) in res.items():
        c = qid.split("|")[0]
        if v > per.get(c, (-1, ""))[0]: per[c] = (v, t)
    out = []
    for c in sorted(per):
        s = float(stored[c]["pb_identity"]); b = per[c][0]
        out.append((c, s, round(b, 2), per[c][1], stored[c]["pb_has_hit"]))
    diff = [(c, s, b) for c, s, b, _, _ in out if abs(s - b) > 0.5]
    print("complexes audited:", len(out), "| stored != brute-force (>0.5 pt):", len(diff))
    for c, s, b in diff: print("  DIFF", c, "stored", s, "brute", b)
    print("no-hit complexes: max brute-force identity =", max((b for c, s, b, t, h in out if h == "0"), default=None))
    print("stored vs brute max abs diff on audited complexes:", max(abs(s - b) for c, s, b, _, _ in out))
    with open(os.environ.get("OUT", "audit_pb_identity.csv"), "w") as f:
        for r in out: f.write(",".join(map(str, r)) + "\n")
