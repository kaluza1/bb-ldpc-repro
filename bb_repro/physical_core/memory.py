"""Fig. 4(b)'s staggered memory schedule and the archived atomic I router."""

from collections import Counter

from qldpc.circuits import (MeasurementRecord, QubitIDs, SyndromeMeasurementStrategy,
                            as_noiseless_circuit, get_memory_experiment_parts,
                            with_remapped_qubits)
from qldpc.codes import BBCode
from qldpc.objects import Node
import stim
from sympy.abc import x, y

from .nearest_neighbor import _remap_boundary_circuit

SCHEDULE = (
    ("ZA2",), ("XA0","ZA1"), ("XB0","ZB2"), ("XB2","ZB0"),
    ("XB1","ZB1"), ("XA2","ZA0"), ("XA1",),
)
OFFSETS = {"A": ((0,0),(0,1),(3,-1)), "B": ((0,0),(1,0),(-1,-3))}


def site(ell, m, key, i, j):
    # The archive numbers sites with both cell axes reversed relative to Fig. 3(a).
    dx, dy = {"X": (0,0), "R": (1,0), "L": (0,1), "Z": (1,1)}[key]
    return (2*(j % m)+dy)*(2*ell)+2*(i % ell)+dx


def syndrome_body(ell, m, rounds, *, detectors):
    def q(kind,i,j):
        return site(ell,m,kind,i,j)

    cells = [(i,j) for j in range(m) for i in range(ell)]
    xids = [q("X",i,j) for i,j in cells]
    zids = [q("Z",i,j) for i,j in cells]
    out = stim.Circuit()
    records = {}
    previous = {}
    out.append("RX", zids)
    out.append("TICK")
    for cycle in range(rounds):
        out.append("RX", xids)
        for step, layer in enumerate(SCHEDULE):
            for check, poly, offset in layer:
                dx,dy = OFFSETS[poly][int(offset)]
                sign = -1 if check == "X" else 1
                data = "L" if (check,poly) in (("X","A"),("Z","B")) else "R"
                targets = [val for i,j in cells for val in (
                    q(check,i,j), q(data,i+sign*dx,j+sign*dy))]
                out.append("CX" if check=="X" else "CZ", targets)
            if step == 6:
                start = out.num_measurements
                out.append("MX", zids)
                records = dict(zip(zids,range(start,start+len(zids)),strict=True))
            out.append("TICK")
        start = out.num_measurements
        out.append("MX", xids)
        records.update(zip(xids,range(start,start+len(xids)),strict=True))
        if cycle + 1 < rounds:
            out.append("RX", zids)
        out.append("TICK")
        if detectors:
            if cycle:
                out.append("SHIFT_COORDS", [], (1,0,0))
            cursor = out.num_measurements
            for index, a in enumerate(xids+zids):
                ref = [stim.target_rec(records[a]-cursor)]
                if cycle:
                    ref.append(stim.target_rec(previous[a]-cursor))
                out.append("DETECTOR", ref, (0,0,index))
        previous = records
    if out.num_ticks != 8*rounds+1 or out.num_measurements != 2*ell*m*rounds:
        raise ValueError("The reconstructed I schedule does not have the expected dimensions")
    return out, records


class StaggeredStrategy(SyndromeMeasurementStrategy):
    def __init__(self, ell, m):
        self.ell, self.m = ell, m

    def get_circuit(self, code, qubit_ids=None):
        body, records = syndrome_body(self.ell,self.m,1,detectors=False)
        return body, MeasurementRecord({q:[r] for q,r in records.items()})


def build_memory(code, rounds):
    ell, m = 12, {"gross": 6, "two-gross": 12}[code]
    bb = BBCode((ell,m), 1+y+x**3/y, 1+x+x**(-1)*y**(-3))

    def remapped(is_data, count):
        labels = (bb.get_node_label(Node(i, is_data=is_data)) for i in range(count))
        return [site(ell,m,role,-i,-j) for role,i,j in labels]

    qids = QubitIDs(remapped(True,bb.num_qudits), remapped(False,bb.num_checks))
    parts = get_memory_experiment_parts(bb, basis=None, num_rounds=rounds, qubit_ids=qids,
                                         syndrome_measurement_strategy=StaggeredStrategy(ell,m))
    body, _ = syndrome_body(ell,m,rounds,detectors=True)
    return (as_noiseless_circuit(parts.initialization), body.flattened(),
            as_noiseless_circuit(parts.readout), 4*ell*m)


def route_memory(prefix, body, tail, physical, width=24):
    """Two L-path candidates, original moment barriers, fused final edge."""
    pos = {q:q for q in range(physical)}
    occ = dict(pos)
    free = dict.fromkeys(pos,0)
    floor = 0
    tasks, notes = [], []
    old = 0

    def place(name, sites, tokens, record=None):
        layer = max(floor, *(free[q] for q in tokens))
        tasks.append((layer,len(tasks),name,sites,record))
        for q in tokens:
            free[q] = layer+1

    def swap(lhs,rhs,name="SWAP"):
        a,b = occ[lhs],occ[rhs]
        place(name,(lhs,rhs),(a,b))
        occ[lhs],occ[rhs] = b,a
        pos[a],pos[b] = rhs,lhs

    def path(a,b,xfirst):
        x,y = a%width,a//width
        tx,ty = b%width,b//width
        sites = [a]
        for axis in ((0,1) if xfirst else (1,0)):
            while (x!=tx if axis==0 else y!=ty):
                if axis==0:
                    x += 1 if tx>x else -1
                else:
                    y += 1 if ty>y else -1
                sites.append(y*width+x)
        return sites

    for op in body:
        name = op.name
        ts = op.targets_copy()
        if name == "TICK":
            floor = max(floor,*free.values())
        elif name in ("DETECTOR","OBSERVABLE_INCLUDE"):
            notes.append((name,[old+t.value for t in ts],op.gate_args_copy()))
        elif name in ("SHIFT_COORDS","QUBIT_COORDS"):
            continue
        elif name in ("CX","CZ"):
            for u,v in zip(ts[::2],ts[1::2],strict=True):
                a,b = u.value,v.value
                p = min((path(pos[a],pos[b],True),path(pos[a],pos[b],False)),
                        key=lambda xs:max(free[occ[s]] for s in xs))
                for u,v in zip(p[:-2],p[1:-1],strict=True):
                    swap(u,v)
                if len(p) == 2:
                    place(name,(pos[a],pos[b]),(a,b))
                else:
                    swap(pos[a],pos[b],name+"SWAP")
        elif name in ("RX","MX"):
            for t in ts:
                qid = t.value
                place(name,(pos[qid],),(qid,),old if name=="MX" else None)
                old += name=="MX"
        else:
            raise ValueError(f"Unexpected memory operation {name}")
    out, record_map = stim.Circuit(), {}
    last = None
    macro_counts = Counter()
    for layer, _, name, sites, record in sorted(tasks):
        if layer != last:
            if last is not None:
                out.append("TICK")
            last = layer
            touched = set()
        if touched.intersection(sites):
            raise ValueError("A route uses one site twice in the same moment")
        touched.update(sites)
        if len(sites) == 2:
            a,b = sites
            if abs(a%width-b%width)+abs(a//width-b//width) != 1:
                raise ValueError("A two-site macro is not nearest neighbour")
        if record is not None:
            record_map[record] = out.num_measurements
        out.append(name,sites)
        macro_counts[name] += 1
    if last is not None:
        out.append("TICK")
    for name, refs, args in notes:
        out.append(name,[stim.target_rec(record_map[r]-out.num_measurements) for r in refs],args)
    if out.num_measurements != body.num_measurements:
        raise ValueError("Routes changed the measurement count")
    base = prefix.num_measurements
    from_q = {q:pos.get(q,q) for q in range(max(prefix.num_qubits,tail.num_qubits,physical))}
    old_records = dict(zip(range(base),range(base)))
    old_records.update({base+k:base+v for k,v in record_map.items()})
    tail = with_remapped_qubits(tail,from_q)
    tail, _ = _remap_boundary_circuit(tail,qubit_map={q:q for q in from_q},
            initial_old_cursor=base+old,initial_new_cursor=base+old,record_map=old_records)
    return out, tail, dict(macro_counts)
