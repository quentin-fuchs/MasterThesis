#!/usr/bin/env python3
"""Stage the small analysis inputs off OneDrive into a plain local folder.

`Data_raw/DiffDock/` holds ~294k files and walking it from OneDrive is slow enough to
time tooling out. Everything the novelty analysis needs is a few tens of MB: the
`metrics/` trees, the DiffDock split lists, and the PoseBusters structures. `poses/` is
deliberately NOT staged -- it is only needed for the Tier-B recomputation in Workstream D
and is copied separately when that runs.

Usage:
    python scripts/stage_data.py --src <Project dir> --dst C:/work/docking
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Metrics directories, relative to the Project root. Mirrors SOURCES in
# build_per_complex_table.py -- keep the two in sync.
METRIC_DIRS = [
    "Data_raw/DiffDock/DiffDock/pb_evaluate_v2_merged/metrics",
    "Data_raw/DiffDock/DiffDock/sensitivity_ode_nsteps_v3/ode_20/metrics",
    "Data_raw/DiffDock/DiffDock/sensitivity_ode_nsteps_v3/sde_10/metrics",
    "Data_raw/DiffDock/DiffDock/sensitivity_ode_nsteps_v3/sde_20_t1/metrics",
    "Data_raw/DiffDock/DiffDock/sensitivity_ode_nsteps_v3/sde_50/metrics",
    "Data_raw/DiffDock/DiffDock/pdbbind_testset/metrics",
    "Data_raw/SigmaDock/sigmadock_pb_sde/results/posebusters/ode_25/metrics",
    "Data_raw/SigmaDock/sigmadock_pb_sde/results/posebusters/steps10/metrics",
    "Data_raw/SigmaDock/sigmadock_pb_sde/results/posebusters/steps25/metrics",
    "Data_raw/SigmaDock/sigmadock_pb_sde/results/posebusters/steps50/metrics",
]

# Everything else worth having locally.
OTHER_DIRS = [
    "Data_raw/posebusters_benchmark_set",
    "SigmaDock-DiffDock-Eval/diffdock/data/splits",
]


def copy_tree(src: Path, dst: Path, dry: bool) -> tuple[int, int]:
    """Copy src -> dst, returning (n_files, n_bytes). Existing files are overwritten."""
    if not src.is_dir():
        print(f"  MISSING  {src}", file=sys.stderr)
        return 0, 0
    n = total = 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        target = dst / f.relative_to(src)
        n += 1
        total += f.stat().st_size
        if not dry:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
    print(f"  {n:6d} files  {total / 1e6:8.1f} MB  {src.name}")
    return n, total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path,
                    help="Project root (the dir holding Data_raw/ and SigmaDock-DiffDock-Eval/)")
    ap.add_argument("--dst", required=True, type=Path, help="local staging dir")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src_root = args.src.resolve()
    if not (src_root / "Data_raw").is_dir():
        ap.error(f"{src_root} does not look like the Project root (no Data_raw/)")

    files = size = 0
    for rel in METRIC_DIRS + OTHER_DIRS:
        n, b = copy_tree(src_root / rel, args.dst / rel, args.dry_run)
        files += n
        size += b

    verb = "would copy" if args.dry_run else "staged"
    print(f"\n{verb} {files} files, {size / 1e6:.1f} MB -> {args.dst}")
    if files == 0:
        print("nothing copied -- check --src", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
