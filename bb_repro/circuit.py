"""Generate, audit, and decode I/M/C circuits without any cloud orchestration."""

import argparse
import json
import math
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ.setdefault(key,"1")

import stim

from .analysis import load_csv
from .physical_decode import decode_run
from .physical_model import Model, ROUNDS, audit, construct, model_from_dem, noisy_circuit


ARCHES = ("long-range","nearest-neighbour")
LARGE_IDLE_COUNT = 25_000_000


def build(args):
    root = args.output
    if root.exists():
        raise FileExistsError(f"Choose a new model directory: {root}")
    rounds = ROUNDS[args.code] if args.rounds is None else args.rounds
    if rounds <= 0:
        raise ValueError("Number of rounds must be positive")
    if args.ideal_only and args.write_noisy:
        raise ValueError("--write-noisy requires a noise model")
    parts = construct(args.code,args.instruction,args.architecture,rounds)
    result = audit(parts,args.code,args.instruction,args.architecture,rounds)
    if args.require_archived_counts and result["count_match_saved_inventory"] is not True:
        raise ValueError("Generated opportunities differ from the archived inventory")
    if result["location_counts"]["idle"]>=LARGE_IDLE_COUNT and not args.ideal_only and not args.allow_large:
        raise ValueError("Large DEM: run --ideal-only first to inspect the circuit and use --allow-large explicitly")

    print(json.dumps(result,indent=2),flush=True)
    root.mkdir(parents=True,exist_ok=False)
    parts.ideal.to_file(root/"ideal.stim")
    if not args.ideal_only:
        q = 1e-7
        print("Generating noisy circuit and non-decomposed Stim DEM",flush=True)
        noisy,counts = noisy_circuit(parts,q)
        if counts != result["location_counts"]:
            raise ValueError(f"Noise and route receipts disagree: {counts}")
        dem = noisy.detector_error_model(decompose_errors=False,flatten_loops=True)
        if args.write_noisy:
            noisy.to_file(root/"probe-noisy.stim")
            dem.to_file(root/"probe.dem")
        del noisy
        if (dem.num_detectors,dem.num_observables) != (result["detector_count"],result["observable_count"]):
            raise ValueError("Detector/observable count changed in DEM")
        sorted_columns = args.architecture == "long-range" and args.instruction in ("M","C")
        model = model_from_dem(dem,q,result["raw_faults"],sort_columns=sorted_columns)
        del dem
        if args.double_probe:
            noisy,c2 = noisy_circuit(parts,2*q)
            if c2 != counts:
                raise ValueError("Location counts changed at the second probe")
            dem = noisy.detector_error_model(decompose_errors=False,flatten_loops=True)
            del noisy
            again = model_from_dem(dem,2*q,result["raw_faults"],sort_columns=sorted_columns)
            if again.fingerprint()!=model.fingerprint():
                raise ValueError("The two probe rates yield different signature models")
            del again,dem
        model.save(root/"model.npz")
        result.update(probe_q=q,double_probe=args.double_probe,stim_version=stim.__version__,
                      represented_multiplicity=result["raw_faults"]-model.zero_effect,
                      zero_effect=model.zero_effect,compressed_columns=len(model.multiplicities),
                      model_fingerprint=model.fingerprint())
    (root/"model.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"Saved to {root.resolve()}",flush=True)


def parse_plan(values):
    result = []
    for value in values:
        try:
            w,n = map(int,value.split(":"))
        except ValueError as e:
            raise ValueError("Specify --fixed WEIGHT:SHOT_COUNT") from e
        if w<0 or n<=0:
            raise ValueError("Need a non-negative weight and positive shot count")
        result.append((w,n))
    if len(set(w for w,n in result)) != len(result):
        raise ValueError("A weight may only appear once in the plan")
    return result


def run(args):
    path = args.model
    receipt = json.loads((path/"model.json").read_text(encoding="utf-8"))
    model = Model.load(path/"model.npz")
    if model.fingerprint()!=receipt["model_fingerprint"]:
        raise ValueError("The saved model does not match its receipt")
    if args.seed<0 or args.device<0:
        raise ValueError("Seed and device must be non-negative")
    if args.p is not None and (not math.isfinite(args.p) or not 0<args.p<=1):
        raise ValueError("Physical p must be in (0, 1]")
    plan = parse_plan(args.fixed or [])
    if args.cohort:
        if (receipt["code"],receipt["architecture"],receipt["instruction"]) != (
                "two-gross","long-range",args.cohort):
            raise ValueError("Archived fixed-weight counts apply only to the corresponding Two-Gross long M/C circuit")
        plan = [(int(r["weight"]),int(r["shots"])) for r in load_csv("two_gross_fixed_weight.csv")
                if r["instruction"]==args.cohort]
    shots = args.shots
    if plan:
        if shots is not None:
            raise ValueError("The fixed-weight plan already specifies the shot count")
        if any(w>model.raw_faults for w,n in plan):
            raise ValueError("Requested weight exceeds the model universe")
        shots = sum(n for w,n in plan)
    if args.replay_run and shots is not None:
        raise ValueError("Replay processes all stored shots, with no --shots override")
    if not args.replay_run and (shots is None or shots<=0):
        raise ValueError("Set --shots for direct-p sampling or use a fixed-weight plan")
    prior_p = args.prior_p if args.prior_p is not None else args.p
    if prior_p is None or not math.isfinite(prior_p) or not 0<prior_p<=1:
        raise ValueError("Set --prior-p for fixed-weight or replay runs")
    r = decode_run(model,receipt,args.output,p=args.p,schedule=plan,shots=shots,
                   prior_p=prior_p,seed=args.seed,backend=args.backend,device=args.device,
                   replay=args.replay_run)
    print(json.dumps({k:r[k] for k in ("decoded_shots","failures","by_weight")},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("build",help="Construct an auditable Stim circuit and H/A model")
    p.set_defaults(command=build)
    p.add_argument("--code",required=True,choices=tuple(ROUNDS))
    p.add_argument("--instruction",required=True,choices=("I","M","C"))
    p.add_argument("--architecture",required=True,choices=ARCHES)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--rounds",type=int)
    p.add_argument("--ideal-only",action="store_true")
    p.add_argument("--write-noisy",action="store_true",help="Also save the probe noise circuit and DEM")
    p.add_argument("--double-probe",action="store_true",help="Check multiplicities independently at a second probe q")
    p.add_argument("--allow-large",action="store_true")
    p.add_argument("--require-archived-counts",action="store_true")
    p = sub.add_parser("decode",help="Sample, decode, and resume a full shot run")
    p.set_defaults(command=run)
    p.add_argument("--model",required=True,type=Path,help="A directory created by build")
    p.add_argument("--output",required=True,type=Path,help="Output directory, or the same directory to resume")
    p.add_argument("--seed",type=int,default=20261127)
    p.add_argument("--shots",type=int)
    p.add_argument("--prior-p",type=float,help="Frozen decoder prior before multiplicity grouping")
    p.add_argument("--backend",choices=("cpu","cudaq"),default="cpu")
    p.add_argument("--device",type=int,default=0)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--p",type=float,help="Physical error rate for independent equal-q sampling")
    m.add_argument("--fixed",action="append",help="WEIGHT:COUNT; repeat to sample several weights")
    m.add_argument("--cohort",choices=("M","C"),help="Fresh fixed-weight draws at all archived Two-Gross long M/C cohort sizes")
    m.add_argument("--replay-run",type=Path,help="Re-decode every saved fault list from a completed shots.sqlite")
    args = parser.parse_args()
    args.command(args)


if __name__ == "__main__":
    main()
