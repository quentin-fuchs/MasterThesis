#!/usr/bin/env python3
"""Run MMseqs2 (inside WSL) of the PoseBusters receptors against each model's training set.

MMseqs2 has no Windows build, so the search is shelled out via `wsl`. Windows paths are
translated to /mnt/<drive>/... in ONE helper (`to_wsl`). Work in a plain local directory
(not OneDrive) -- /mnt/c over OneDrive is very slow.

-a is required (it makes qaln/taln available, which pocket_identity.py walks to get
pocket-restricted identity); do not drop it. Output columns are fixed by FORMAT below.

Usage:
    python -I scripts/run_mmseqs.py --query data/test_receptors.fasta \
        --train-dir data/train_fastas --work C:/work/docking/mmseqs --models diffdock sigmadock
    # positive control (verification item 4): one training chain against its own set
    python -I scripts/run_mmseqs.py --positive-control --train-dir data/train_fastas --work ...
"""
import argparse, json, os, re, subprocess, sys

FORMAT = "query,target,pident,qcov,tcov,alnlen,evalue,qstart,qend,tstart,tend,qaln,taln"
COLUMNS = FORMAT.split(",")

def to_wsl(p):
    p = os.path.abspath(p).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):/(.*)$", p)
    if not m: raise ValueError(f"cannot translate to WSL path: {p}")
    return f"/mnt/{m.group(1).lower()}/{m.group(2)}"

def wsl(cmd):
    """Run a shell command in WSL, no login shell side effects; returns stdout."""
    r = subprocess.run(["wsl", "-e", "bash", "-c", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"WSL command failed ({r.returncode}):\n{cmd}\n{r.stderr[-2000:]}")
    return r.stdout

def search(query, target, out, tmp, sens, threads, evalue='1e-3'):
    cmd = (f"~/.local/bin/mmseqs easy-search '{to_wsl(query)}' '{to_wsl(target)}' '{to_wsl(out)}' "
           f"'{to_wsl(tmp)}' --min-seq-id 0 -s {sens} -a --max-seqs 2000 -e {evalue} "
           f"--threads {threads} --format-output '{FORMAT}'")
    print(cmd); wsl(cmd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query")
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", nargs="+", default=["v2020", "diffdock_train"])
    ap.add_argument("--sensitivity", default="7.5")
    ap.add_argument("--evalue", default="1e-3", help="use 10 for the PoseBusters-identity candidate search")
    ap.add_argument("--tag", default="", help="suffix for hits file, e.g. _allchains")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--positive-control", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)

    ver = wsl("~/.local/bin/mmseqs version").strip()
    json.dump({"mmseqs_version": ver, "format": FORMAT, "sensitivity": a.sensitivity},
              open(os.path.join(a.work, "mmseqs_run.json"), "w"))

    if a.positive_control:
        m = a.models[0]
        tgt = os.path.join(a.train_dir, f"train_receptors_{m}.fasta")
        hdr, seq = open(tgt).read().split("\n", 2)[:2]
        q = os.path.join(a.work, "control_query.fasta")
        open(q, "w").write(hdr + "\n" + seq + "\n")
        out = os.path.join(a.work, "control_hits.m8")
        search(q, tgt, out, os.path.join(a.work, "tmp_control"), a.sensitivity, a.threads)
        top = [l.split("\t") for l in open(out)]
        top = max(top, key=lambda r: float(r[2]))
        row = dict(zip(COLUMNS, top))
        print("control best hit:", {k: row[k] for k in ("query", "target", "pident", "qcov", "tcov")})
        assert row["query"] == row["target"] and float(row["pident"]) == 100.0 and float(row["qcov"]) == 1.0, \
            "positive control FAILED: self-hit not 100% identity / full coverage"
        print("positive control OK"); return

    for m in a.models:
        tgt = os.path.join(a.train_dir, f"train_receptors_{m}.fasta")
        out = os.path.join(a.work, f"hits_{m}{a.tag}.m8")
        search(a.query, tgt, out, os.path.join(a.work, f"tmp_{m}{a.tag}"), a.sensitivity, a.threads, a.evalue)
        print(m, "hits:", sum(1 for _ in open(out)))

if __name__ == "__main__":
    main()
