"""Generate the I/M/C Clifford circuits and their equal-q compressed fault models."""

from array import array
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np
from scipy import sparse
import stim

from .analysis import load_json
from .physical_core.boundary_trace import trace_counts
from .physical_core.intermodule import build_gross_xx_experiment, build_two_gross_xx_experiment
from .physical_core.nearest_neighbor import build_nearest_neighbor_experiment
from .physical_core.stim_noise import inject_stim_noise
from .physical_core.surgery_stim import build_gross_y1_experiment, build_two_gross_y1_experiment

ROUNDS = {"gross": 10, "two-gross": 18}
KINDS = ("preparation", "measurement", "idle", "CX", "CZ", "SWAP", "CXSWAP", "CZSWAP")
PAIR = frozenset(KINDS[3:])
PREP = {"R": "X_ERROR", "RX": "Z_ERROR", "RY": "Z_ERROR"}
READ = {"M", "MX", "MY"}
MR = {"MR": "X_ERROR", "MRX": "Z_ERROR", "MRY": "Z_ERROR"}
NOTES = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "MPAD"}


@dataclass
class Parts:
    prefix: stim.Circuit
    body: stim.Circuit
    tail: stim.Circuit
    sites: tuple[int, ...]
    quiet: tuple[int, ...] = ()
    quiet_idle: tuple[int, ...] = ()
    eligible: dict | None = None
    raw_receipt: dict | None = None

    @property
    def ideal(self):
        return self.prefix + self.body + self.tail


def construct(code, op, architecture, rounds):
    near = architecture == "nearest-neighbour"
    if op == "I":
        from .physical_core.memory import build_memory, route_memory
        prefix, body, tail, n = build_memory(code, rounds)
        if near:
            body, tail, _ = route_memory(prefix, body, tail, n)
        return Parts(prefix, body, tail, tuple(range(n)), quiet_idle=(0, body.num_ticks-1))

    factory = {("gross","M"): build_gross_y1_experiment,
               ("two-gross","M"): build_two_gross_y1_experiment,
               ("gross","C"): build_gross_xx_experiment,
               ("two-gross","C"): build_two_gross_xx_experiment}[code,op]
    method = "graph-coloring" if code == "gross" else "integer-programming"
    source = factory(cycles=rounds, physical_error_rate=0., schedule_method=method,
                     validate_noiseless=False)
    if not near:
        prefix = stim.Circuit()
        source.boundary.append_preparation_to(prefix)
        body = source.noisy_body.circuit
        m = source.noisy_body.metadata
        return Parts(prefix, body, source.boundary_tail, tuple(m.idle_qubits),
                     tuple(m.noiseless_moments), tuple(m.noiseless_idle_moments),
                     dict(m.idle_eligible_qubits_by_moment), dict(m.location_counts))

    routed = build_nearest_neighbor_experiment(source, validate_noiseless=False)
    counts, trace = trace_counts(source, routed.routed_body, include_routed_moment_masks=True)
    return Parts(routed.boundary_prefix, routed.ideal_body, routed.boundary_tail,
                 tuple(routed.noisy_body.metadata.idle_qubits),
                 tuple(trace["routed_noiseless_moments"]),
                 tuple(trace["routed_noiseless_idle_moments"]), raw_receipt=counts)


def audit(parts, code, instruction, architecture, rounds):
    ideal = parts.ideal
    d, a = ideal.compile_detector_sampler(seed=20261116).sample(8, separate_observables=True)
    if d.any() or a.any() or not ideal.num_detectors or not ideal.num_observables:
        raise ValueError("Ideal round trip has nonzero detectors/observables or missing annotations")
    if parts.raw_receipt is None:
        receipt = inject_stim_noise(
            parts.body, 0, idle_qubits=parts.sites, noiseless_moments=parts.quiet,
            noiseless_idle_moments=parts.quiet_idle,
            idle_eligible_qubits_by_moment=parts.eligible).metadata.location_counts
    else:
        receipt = parts.raw_receipt
    counts = {key: int(receipt.get(key, 0)) for key in KINDS}
    if rounds == ROUNDS[code]:
        key = {"gross":"Gross", "two-gross":"Two-Gross"}[code]
        ref = load_json("inputs.json")["route_counts"][key][instruction][
            "long" if architecture == "long-range" else "near"]
        matches = list(counts.values()) == ref
    else:
        matches = None
    return dict(code=code, instruction=instruction, architecture=architecture, rounds=rounds,
                body_ticks=parts.body.num_ticks, detector_count=ideal.num_detectors,
                observable_count=ideal.num_observables, physical_qubits=len(parts.sites),
                noiseless_passed=True, location_counts=counts, raw_faults=15*sum(counts.values()),
                count_match_saved_inventory=matches,
                ideal_sha256=sha256(str(ideal).encode()).hexdigest())


def noisy_circuit(parts, q):
    """Group independent elementary faults into exact isotropic channels.

    The corresponding parity probabilities are p0 for 15 repeated reset or
    readout bits and p1/p2 for 1/2-qubit Paulis. This leaves the ideal outer
    Choi boundaries untouched and makes the representation tractable.
    """
    log_signal = math.log1p(-2*q)
    p0 = -.5*math.expm1(15*log_signal)
    p1 = -.75*math.expm1(10*log_signal)
    p2 = -(15/16)*math.expm1(8*log_signal)
    quiet, quiet_idle = set(parts.quiet), set(parts.quiet_idle)
    eligible = parts.eligible or {}
    out = parts.prefix.copy()
    occupied = False
    moment = 0
    touched = set()
    from collections import Counter
    counts = Counter()

    def idle():
        if moment not in quiet and moment not in quiet_idle:
            qs = [j for j in eligible.get(moment,parts.sites) if j not in touched]
            if qs:
                out.append("DEPOLARIZE1",qs,p1)
                counts["idle"] += len(qs)

    body = parts.body
    if any(isinstance(op, stim.CircuitRepeatBlock) for op in body):
        body = body.flattened()
    for op in body:
        name = op.name
        if name == "TICK":
            idle()
            out.append(op)
            moment += 1
            occupied = False
            touched.clear()
            continue
        if name in NOTES:
            out.append(op)
            continue
        ts = op.targets_copy()
        if name in PAIR:
            qs = [t.value for a,b in zip(ts[::2],ts[1::2],strict=True)
                  if a.is_qubit_target and b.is_qubit_target for t in (a,b)]
            if not qs:
                out.append(op)  # Classical Pauli-frame feedback, not a two-qubit location.
                continue
        else:
            if not all(t.is_qubit_target for t in ts):
                raise ValueError(f"Unexpected target for {name}")
            qs = [t.value for t in ts]
        occupied = True
        touched.update(qs)
        if moment in quiet:
            out.append(op)
        elif name in PAIR:
            out.append(op)
            out.append("DEPOLARIZE2",qs,p2)
            counts[name] += len(qs)//2
        elif name in PREP:
            out.append(op)
            out.append(PREP[name],qs,p0)
            counts["preparation"] += len(qs)
        elif name in READ or name in MR:
            out.append(name,ts,p0)
            counts["measurement"] += len(qs)
            if name in MR:
                out.append(MR[name],qs,p0)
                counts["preparation"] += len(qs)
        elif name in ("I","II"):
            out.append(op)
            out.append("DEPOLARIZE1",qs,p1)
            counts["idle"] += len(qs)
        elif stim.gate_data(name).is_unitary and not stim.gate_data(name).is_two_qubit_gate:
            out.append(op)
        else:
            raise ValueError(f"Unmodeled operation {name}")
    if occupied:
        idle()
    out += parts.tail
    return out, {key: counts[key] for key in KINDS}


@dataclass
class Model:
    h: sparse.csc_matrix
    a: sparse.csc_matrix
    multiplicities: np.ndarray
    raw_faults: int

    @property
    def zero_effect(self):
        return self.raw_faults-int(self.multiplicities.sum(dtype=np.int64))

    def fingerprint(self):
        h = sha256()
        for value in (self.h.shape,self.a.shape,[self.raw_faults],self.multiplicities,
                      self.h.indptr,self.h.indices,self.a.indptr,self.a.indices):
            h.update(np.asarray(value,dtype="<i8").tobytes())
        return h.hexdigest()

    def save(self,path):
        np.savez_compressed(path,raw_faults=np.int64(self.raw_faults),multiplicities=self.multiplicities,
            h_shape=self.h.shape,h_ptr=self.h.indptr,h_idx=self.h.indices,
            a_shape=self.a.shape,a_ptr=self.a.indptr,a_idx=self.a.indices)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as buf:
            mat = {}
            for j in "ha":
                idx = buf[j+"_idx"]
                mat[j] = sparse.csc_matrix((np.ones(len(idx),dtype=np.uint8),idx,buf[j+"_ptr"]),
                                           shape=tuple(buf[j+"_shape"]))
                mat[j].check_format(full_check=True)
            m, raw = buf["multiplicities"].astype(np.int64),int(buf["raw_faults"])
        if (m.ndim != 1 or min(m,default=0)<=0 or mat["h"].shape[1] != len(m)
                or mat["a"].shape[1] != len(m) or int(m.sum())>raw):
            raise ValueError("Invalid replay model")
        return cls(mat["h"],mat["a"],m,raw)


def model_from_dem(dem, q, n, *, sort_columns=False):
    """Infer exact integer multiplicities; retain zero-effect faults in the universe."""
    h_idx, a_idx = array("i"), array("i")
    h_ptr, a_ptr, weights = array("i",[0]), array("i",[0]), array("q")
    seen = set()
    denom = math.log1p(-2*q)

    def add(d,a,m):
        h_idx.extend(d); a_idx.extend(a); weights.append(m)
        h_ptr.append(len(h_idx)); a_ptr.append(len(a_idx))

    saved = []
    detector_offset = 0
    for line in dem:
        if line.type in ("detector","logical_observable"):
            continue
        if line.type == "shift_detectors":
            delta, = line.targets_copy()
            detector_offset += int(delta)
            continue
        if line.type != "error":
            raise ValueError("Need a flat, non-decomposed error model")
        p, = line.args_copy()
        inverse = math.log1p(-2*p)/denom
        m = round(inverse)
        if abs(inverse-m) > 1e-4 or not 1 <= m <= n:
            raise ValueError("Ambiguous DEM multiplicity")
        d, a = [], []
        for t in line.targets_copy():
            if t.is_relative_detector_id():
                d.append(detector_offset+t.val)
            elif t.is_logical_observable_id():
                a.append(t.val)
            else:
                raise ValueError("Unexpected DEM target")
        if not (d or a) or d != sorted(set(d)) or a != sorted(set(a)):
            raise ValueError("Noncanonical DEM signature")
        key = sha256(array("i",d+[-1]+a)).digest()[:16]
        if key in seen:
            raise ValueError("Repeated DEM signature")
        seen.add(key)
        if sort_columns:
            saved.append((d,a,m))
        else:
            add(d,a,m)
    for d,a,m in sorted(saved):
        add(d,a,m)
    cols = len(weights)
    if not cols or sum(weights) > n:
        raise ValueError("Invalid compressed fault universe")

    def packed(indices, pointers, rows):
        ix, ip = (np.frombuffer(v,dtype=np.int32) for v in (indices,pointers))
        return sparse.csc_matrix((np.ones(len(ix),dtype=np.uint8),ix,ip),shape=(rows,cols))

    return Model(packed(h_idx,h_ptr,dem.num_detectors),packed(a_idx,a_ptr,dem.num_observables),
                 np.frombuffer(weights,dtype=np.int64),n)
