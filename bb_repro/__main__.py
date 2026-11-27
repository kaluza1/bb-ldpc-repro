"""Command-line entry for the archived-data reproduction."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

from .analysis import DATA, check_reference, read_fresh_mc, recompute
from .layout import CODES, describe


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--refit", action="store_true", help="Fit Two-Gross M/C from the weight counts")
    p.add_argument("--fresh-mc", nargs=2, type=Path, metavar=("M_SUMMARY","C_SUMMARY"),
                   help="Refit from two fresh long-range fixed-weight circuit runs")
    p.add_argument("--check", action="store_true", help="Compare the new TFIM99 table to the archive")
    args = p.parse_args()
    if args.fresh_mc and (args.refit or args.check):
        p.error("Fresh data are not expected to match the archived regression table")
    fresh = read_fresh_mc(args.fresh_mc) if args.fresh_mc else None
    out = recompute(refit=args.refit,fresh_mc=fresh)
    out["bb_codes"] = [describe(c) for c in CODES]
    out["input_sha256"] = {f.name: sha256(f.read_bytes()).hexdigest()
                            for f in sorted(DATA.iterdir()) if f.is_file()}
    if args.fresh_mc:
        out["fresh_MC_sha256"] = {op:sha256(file.read_bytes()).hexdigest()
                                  for op,file in zip("MC",args.fresh_mc,strict=True)}
    if args.check:
        error = check_reference(out["tfim99"])
        print(f"TFIM99 archive check: maximum relative difference = {error:.3g}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tfim99", "ibm_999", "one_percent"):
        write_csv(args.out_dir / f"{name}.csv", out[name])
    (args.out_dir / "report.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Recomputed {len(out['tfim99'])} TFIM99 cases and {len(out['one_percent'])} I/M brackets.")
    print(f"Outputs: {args.out_dir.resolve()}")
    print("No decoder ran in this analysis step. I/M brackets still use the archived outcomes.")


if __name__ == "__main__":
    main()
