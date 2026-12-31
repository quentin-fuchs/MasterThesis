#!/usr/bin/env python3
"""Extract receptor sequences and binding-pocket positions for the evaluation complexes.

Writes, per complex, one FASTA record per ligand-contacting chain plus the 0-based
positions of the pocket residues *within that record's sequence*.

Why sequences come from ATOM records and not SEQRES: the pocket is defined
geometrically, so we need a residue -> sequence-position map. Building the sequence from
the same ATOM records that gave us the coordinates makes that map exact and by
construction. Taking SEQRES instead would need SIFTS to reconcile author numbering with
the canonical sequence, for no benefit -- the unresolved residues SEQRES adds are
precisely the ones with no coordinates and so never in a pocket.

Pocket definition: a receptor residue is in the pocket if any of its heavy atoms lies
within --cutoff (default 5 A) of any crystal-ligand heavy atom. Chains with no pocket
residue are dropped; where a pocket spans chains, every contacting chain is emitted and
the maximum over chains is taken downstream.

Usage:
    python scripts/extract_test_receptors.py \
        --root C:/work/docking/Data_raw/posebusters_benchmark_set \
        --protein-glob '*_protein.pdb' --ligand-glob '*_ligand.sdf' \
        --out-fasta data/test_receptors.fasta \
        --out-pockets data/test_pocket_positions.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.Data.IUPACData import protein_letters_3to1
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

MIN_ALL = 10   # shortest chain kept in the all-chains FASTA
THREE_TO_ONE = {k.upper(): v for k, v in protein_letters_3to1.items()}


def aa1(resname: str) -> str:
    return THREE_TO_ONE.get(resname.strip().upper(), "X")


def ligand_heavy_coords(sdf: Path) -> np.ndarray | None:
    """Heavy-atom coordinates of the crystal ligand. Falls back to a sanitize-free read."""
    for sanitize in (True, False):
        supplier = Chem.SDMolSupplier(str(sdf), removeHs=True, sanitize=sanitize)
        for mol in supplier:
            if mol is None or mol.GetNumConformers() == 0:
                continue
            pos = mol.GetConformer().GetPositions()
            heavy = [i for i, a in enumerate(mol.GetAtoms()) if a.GetAtomicNum() > 1]
            if heavy:
                return pos[heavy]
    return None


def process(pdb: Path, sdf: Path, name: str, cutoff: float, parser: PDBParser):
    """-> (records, pockets, note, all_chains). records: contacting chains [(header, seq)];
    pockets: {chain: [pos]}; all_chains: EVERY protein chain >= MIN_ALL residues (PoseBusters'
    sequence identity is a max over all chains of the test protein, Buttenschoen 2024 Fig. 4)."""
    lig = ligand_heavy_coords(sdf)
    if lig is None:
        return [], {}, "no readable ligand conformer", []

    structure = parser.get_structure(name, str(pdb))
    model = next(iter(structure))
    lig_tree = cKDTree(lig)

    records, pockets, all_chains = [], {}, []
    for chain in model:
        seq, pocket_pos = [], []
        for res in chain:
            if not is_aa(res, standard=False):
                continue  # skips waters, ions, cofactors, nucleotides
            coords = np.array([a.get_coord() for a in res
                               if a.element != "H" and not a.get_name().startswith("H")])
            if coords.size == 0:
                continue
            idx = len(seq)
            seq.append(aa1(res.get_resname()))
            # any heavy atom of this residue within cutoff of any ligand heavy atom
            if lig_tree.query_ball_point(coords, r=cutoff, return_length=True).sum() > 0:
                pocket_pos.append(idx)

        cid = chain.id.strip() or "_"
        if len(seq) >= MIN_ALL:
            all_chains.append((f"{name}|{cid}", "".join(seq)))
        if len(seq) < 20 or not pocket_pos:
            continue  # not a ligand-contacting protein chain
        records.append((f"{name}|{cid}", "".join(seq)))
        pockets[cid] = pocket_pos

    if not records:
        return [], {}, "no ligand-contacting protein chain", all_chains
    return records, pockets, "", all_chains


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--protein-glob", default="*_protein.pdb")
    ap.add_argument("--ligand-glob", default="*_ligand.sdf")
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--out-fasta", required=True, type=Path)
    ap.add_argument("--out-pockets", required=True, type=Path)
    ap.add_argument("--out-all-chains-fasta", type=Path, default=None,
                    help="every protein chain (>=10 res) of every test protein, for PoseBusters-exact identity")
    args = ap.parse_args()

    dirs = sorted(d for d in args.root.iterdir() if d.is_dir())
    if not dirs:
        print(f"no complex directories under {args.root}", file=sys.stderr)
        return 1
    print(f"{len(dirs)} complex directories under {args.root}")

    parser = PDBParser(QUIET=True)
    all_records, all_pockets, skipped, all_chain_records = [], {}, [], []

    for i, d in enumerate(dirs, 1):
        pdbs, sdfs = sorted(d.glob(args.protein_glob)), sorted(d.glob(args.ligand_glob))
        if not pdbs or not sdfs:
            skipped.append((d.name, "missing protein or ligand file"))
            continue
        try:
            recs, pockets, note, allc = process(pdbs[0], sdfs[0], d.name, args.cutoff, parser)
        except Exception as exc:  # keep going; report at the end
            skipped.append((d.name, f"{type(exc).__name__}: {exc}"))
            continue
        all_chain_records.extend(allc)
        if note:
            skipped.append((d.name, note))
            continue
        all_records.extend(recs)
        all_pockets[d.name] = pockets
        if i % 100 == 0:
            print(f"  {i}/{len(dirs)}")

    args.out_fasta.parent.mkdir(parents=True, exist_ok=True)
    with args.out_fasta.open("w") as fh:
        for header, seq in all_records:
            fh.write(f">{header}\n")
            for j in range(0, len(seq), 60):
                fh.write(seq[j:j + 60] + "\n")
    args.out_pockets.write_text(json.dumps(all_pockets, indent=1))
    if args.out_all_chains_fasta:
        with args.out_all_chains_fasta.open("w") as fh:
            for header, seq in all_chain_records:
                fh.write(f">{header}\n{seq}\n")
        print(f"wrote {args.out_all_chains_fasta}   {len(all_chain_records)} chains (all protein chains)")

    n_pocket = [len(p) for c in all_pockets.values() for p in c.values()]
    n_chains = [len(c) for c in all_pockets.values()]
    print(f"\nwrote {args.out_fasta}   {len(all_records)} chains from "
          f"{len(all_pockets)} complexes")
    print(f"wrote {args.out_pockets}")
    print(f"  pocket residues/chain: median {int(np.median(n_pocket))}, "
          f"range {min(n_pocket)}-{max(n_pocket)}")
    print(f"  contacting chains/complex: median {int(np.median(n_chains))}, "
          f"max {max(n_chains)}")
    if skipped:
        print(f"\nskipped {len(skipped)}:")
        for name, why in skipped[:15]:
            print(f"  {name}: {why}")
        if len(skipped) > 15:
            print(f"  ... and {len(skipped) - 15} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
