#!/usr/bin/env python3
"""DiffDock-L's actual training pool = PDBbind train+val  +  BindingMOAD  +  van-der-Mers (vdM) chains.

Source of truth is the shipped training config of the released DiffDock-L (see STATUS.md addendum) and
`datasets/moad.py` of the DiffDock repo:
  * PDBbind part   : the 17,347 IDs of `timesplit_no_lig_overlap_{train,val}` (already `diffdock_train`).
  * MOAD part      : clusters = MOAD_generalisation_splits.pkl['PDBBind'] (346 ECOD groups);
                     ligands  = new_cluster_to_ligands.pkl[cluster]; then `enforce_timesplit` drops every
                     ligand whose PDB ID is in data/splits/pdbids_2019 (RCSB entries released 2019+).
                     Further loader filters (ligand size, failed featurisation, receptor size) need the 28 GB
                     structure files and are NOT applied -> this is an UPPER bound on MOAD exposure.
  * vdM part       : pdb_2021aug02/list.csv (555,785 chains, full pool, no date filter in the loader).
                     Only a random subset is seen per epoch -> UPPER bound; vdM has no real ligands.

Nothing is downloaded in full: the MOAD index pickles sit at the start of the *uncompressed* tar on Zenodo
(HTTP range requests, ~2 MB), and vdM's list.csv is the first real member of the tar.gz (stream, stop after it).
Pickles from the internet are loaded with an allow-list unpickler (builtin containers only).

Subcommands
  fetch   -> <work>/moad/*.pkl, <work>/vdm/list.csv                (network)
  build   -> data/moad_reference.json, reference_sets.json (+diffdock_pm), FASTAs for diffdock_pm / diffdock_full
"""
import argparse, gzip, hashlib, io, json, os, pickle, re, tarfile, urllib.request, zlib

MOAD_URL = "https://zenodo.org/api/records/10656052/files/BindingMOAD_2020_processed.tar/content"
VDM_URL = "https://files.ipd.uw.edu/pub/training_sets/pdb_2021aug02.tar.gz"
# (name, offset of the tar HEADER block, size) found by walking the tar headers from byte 0; data starts at +512
MOAD_FILES = [("new_cluster_to_ligands.pkl", 226304, 840715), ("pdbbind_clusters_ecod.pkl", 7680, 204357)]
HDR = re.compile(r"^>(\w{4})_(\S+) mol:(\w+) length:(\d+)")

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins" and name in ("set", "frozenset", "list", "dict", "tuple"):
            return getattr(__import__("builtins"), name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")

def rng(url, a, b):
    r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(r, timeout=300).read()

def fetch(work):
    os.makedirs(f"{work}/moad", exist_ok=True); os.makedirs(f"{work}/vdm", exist_ok=True)
    meta = {}
    for name, off, size in MOAD_FILES:
        hdr = rng(MOAD_URL, off, off + 511)
        assert hdr[:100].rstrip(b"\0").decode().endswith(name) and int(hdr[124:136].split(b"\0")[0], 8) == size, name
        b = rng(MOAD_URL, off + 512, off + 511 + size)
        open(f"{work}/moad/{name}", "wb").write(b); meta[name] = hashlib.sha256(b).hexdigest()
        print("moad", name, len(b))
    f = urllib.request.urlopen(urllib.request.Request(VDM_URL), timeout=300)
    d = zlib.decompressobj(16 + zlib.MAX_WBITS); buf = bytearray(); start = size = None
    while True:
        c = f.read(1 << 22)
        if not c: break
        buf += d.decompress(c)
        if start is None:                       # walk tar headers (512 B each) until list.csv
            pos = 0
            while pos + 512 <= len(buf):
                name = bytes(buf[pos:pos + 100]).rstrip(b"\0").decode(); sz = int(bytes(buf[pos + 124:pos + 136]).split(b"\0")[0] or b"0", 8)
                if name.endswith("list.csv"): start, size = pos + 512, sz; break
                pos += 512 + ((sz + 511) // 512) * 512
        if start is not None and len(buf) >= start + size: break
    f.close()
    assert start is not None, "list.csv not found"
    data = bytes(buf[start:start + size]); assert len(data) == size
    open(f"{work}/vdm/list.csv", "wb").write(data); meta["vdm_list.csv"] = hashlib.sha256(data).hexdigest()
    print("vdm list.csv", len(data))
    json.dump(meta, open(f"{work}/fetch_meta.json", "w"), indent=1)

def moad_ids(work, splits_dir):
    clusters_pdbbind = pickle.load(open(f"{splits_dir}/MOAD_generalisation_splits.pkl", "rb"))["PDBBind"]
    c2l = SafeUnpickler(open(f"{work}/moad/new_cluster_to_ligands.pkl", "rb")).load()
    lig = {l for c in clusters_pdbbind for l in c2l.get(c, [])}
    r2019 = {e["identifier"].upper() for e in json.load(open(f"{splits_dir}/pdbids_2019"))["result_set"]}
    kept = {l for l in lig if l[:4].upper() not in r2019}
    return dict(n_clusters_split=len(clusters_pdbbind), n_clusters_found=sum(c in c2l for c in clusters_pdbbind),
                n_ligand_entries=len(lig), n_dropped_2019=len(lig) - len(kept), n_released_2019_plus=len(r2019),
                ids=sorted({l[:4].lower() for l in kept}), ligand_entries=sorted(kept))

def build(a):
    ms = moad_ids(a.work, a.splits_dir)
    ref = json.load(open(a.reference_sets)); models = ref["models"]
    pdbbind = set(models["diffdock_train"]["ids"]); moad = set(ms["ids"])
    union = sorted(pdbbind | moad)
    print(f"MOAD: {ms['n_clusters_found']}/{ms['n_clusters_split']} clusters, {ms['n_ligand_entries']} ligand entries, "
          f"{ms['n_dropped_2019']} dropped (2019+) -> {len(moad)} PDB IDs; overlap with PDBbind {len(moad & pdbbind)}; "
          f"union {len(union)}")
    models["diffdock_pm"] = dict(ids=union, n=len(union), exact=False, role="DiffDock-L PDBbind train+val + BindingMOAD (upper bound)",
        provenance="build_diffdock_full_reference.py", caveats=["MOAD loader filters needing structure files not applied",
        "ligand set = every non-additive nonpolymer of the entries (superset)"])
    ref["models"] = models; json.dump(ref, open(a.reference_sets, "w"), indent=2)
    json.dump({k: v for k, v in ms.items() if k != "ids"} | {"n_moad_ids": len(moad), "n_moad_not_in_pdbbind": len(moad - pdbbind),
              "moad_ids": ms["ids"], "fetch_meta": json.load(open(f"{a.work}/fetch_meta.json"))},
              open(a.out_json, "w"), indent=1)

    # FASTAs: pm = seqres chains of the union IDs; full = pm + every vdM chain not already present
    os.makedirs(a.out_dir, exist_ok=True)
    pm = open(f"{a.out_dir}/train_receptors_diffdock_pm.fasta", "w"); keys = set(); n = 0; ids = set(union)
    with gzip.open(a.seqres, "rt") as f:
        hdr = None
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"): hdr = HDR.match(line); continue
            if hdr is None: continue
            pid, chain, mol, _ = hdr.groups(); hdr = None; pid = pid.lower()
            if mol == "protein" and len(line) >= 20 and pid in ids:
                pm.write(f">{pid}|{chain}\n{line}\n"); keys.add(f"{pid}|{chain}"); n += 1
    pm.close(); print("diffdock_pm chains", n)
    import shutil; shutil.copyfile(f"{a.out_dir}/train_receptors_diffdock_pm.fasta", f"{a.out_dir}/train_receptors_diffdock_full.fasta")
    nv = nnew = 0
    with open(f"{a.out_dir}/train_receptors_diffdock_full.fasta", "a") as out:
        for i, line in enumerate(open(f"{a.work}/vdm/list.csv")):
            if i == 0: continue
            cid, dep, _, _, _, seq = line.rstrip("\n").split(",")[:6]
            pid, chain = cid.split("_", 1); k = f"{pid.lower()}|{chain}"; nv += 1
            if len(seq) < 20 or k in keys: continue
            out.write(f">{k}\n{seq}\n"); nnew += 1
    print(f"vdM chains {nv}; added to diffdock_full: {nnew}")

def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--work", required=True)
    b = sub.add_parser("build")
    b.add_argument("--work", required=True); b.add_argument("--splits-dir", required=True)
    b.add_argument("--reference-sets", required=True); b.add_argument("--seqres", required=True)
    b.add_argument("--out-json", required=True); b.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    fetch(a.work) if a.cmd == "fetch" else build(a)

if __name__ == "__main__":
    main()
