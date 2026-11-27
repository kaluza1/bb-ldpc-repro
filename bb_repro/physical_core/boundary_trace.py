"""Count routed opportunities while retaining source ideal boundary moments.

Replays the existing greedy token scheduler for counts only. It must match
its complete macro/depth totals, but is not a second decoder/circuit model.
"""
from collections import Counter, defaultdict
import networkx as nx
from .nearest_neighbor import translate_body_to_qiskit
from .routing import near_square_open_grid


def trace_counts(source, routed, *, include_routed_moment_masks=False):
    translation=translate_body_to_qiskit(source.ideal_body,
        physical_old_qubits=source.noisy_body.metadata.idle_qubits)
    physical=len(translation.physical_old_qubits)
    graph,_shape=near_square_open_grid(physical)
    position=dict(routed.initial_token_to_site)
    occupant={site:token for token,site in position.items()}
    available=dict.fromkeys(position,0)
    floor=0;moment=0
    counts_by_layer=defaultdict(Counter)
    touched_by_layer=defaultdict(set)
    moment_by_layer={}
    def schedule(name,sites,tokens):
        layer=max((floor,*(available[t] for t in tokens)))
        if layer in moment_by_layer and moment_by_layer[layer]!=moment:
            raise ValueError('Source moment barrier crossed')
        moment_by_layer[layer]=moment
        if touched_by_layer[layer].intersection(sites):raise ValueError('Site collision')
        touched_by_layer[layer].update(sites)
        counts_by_layer[layer][name]+=1
        for token in tokens:available[token]=layer+1
    def swap(left,right,name='SWAP'):
        lt,rt=occupant[left],occupant[right]
        schedule(name,(left,right),(lt,rt))
        occupant[left],occupant[right]=rt,lt
        position[lt],position[rt]=right,left
    single={'reset':'R','h':'H','s':'S','sdg':'S_DAG','measure':'M'}
    for ins in translation.circuit.data:
        raw=ins.operation.name
        tokens=tuple(int(translation.circuit.find_bit(q).index) for q in ins.qubits)
        if raw=='barrier':
            floor=max((floor,*available.values()));moment+=1
        elif raw in single:
            token,=tokens;schedule(single[raw],(position[token],),(token,))
        else:
            if raw not in ('cx','cz'):raise ValueError('Unexpected source operation')
            first,second=tokens
            path=nx.shortest_path(graph,position[first],position[second])
            for left,right in zip(path[:-2],path[1:-1],strict=True):swap(left,right)
            left,right=position[first],position[second]
            if len(path)==2:schedule(raw.upper(),(left,right),(first,second))
            else:swap(left,right,raw.upper()+'SWAP')
    all_counts=Counter()
    for c in counts_by_layer.values():all_counts.update(c)
    if dict(all_counts)!=dict(routed.macro_counts):raise ValueError('Trace macro totals differ from materialized route')
    if max(moment_by_layer)+1!=routed.routed_layers:raise ValueError('Trace depth differs')
    if len(moment_by_layer)!=routed.routed_layers:raise ValueError('Unexpected empty routed layer')
    if position!=dict(routed.final_token_to_site):raise ValueError('Trace final token positions differ')
    noiseless=set(source.noisy_body.metadata.noiseless_moments)
    no_idle=set(source.noisy_body.metadata.noiseless_idle_moments)
    result=Counter(); raw_counts=Counter(); skipped=Counter()
    for layer,c in counts_by_layer.items():
        mapped=Counter({'preparation':c['R'],'measurement':c['M'],
                        'idle':physical-len(touched_by_layer[layer])})
        for name in ('CX','CZ','SWAP','CXSWAP','CZSWAP'):mapped[name]=c[name]
        raw_counts.update(mapped)
        if moment_by_layer[layer] in noiseless:
            skipped.update(mapped);continue
        if moment_by_layer[layer] in no_idle:
            skipped['idle']+=mapped['idle'];mapped['idle']=0
        result.update(mapped)
    evidence={
        'source_noiseless_moments':sorted(noiseless),
        'source_noiseless_idle_moments':sorted(no_idle),
        'noiseless_routed_layers':sum(m in noiseless for m in moment_by_layer.values()),
        'idle_suppressed_routed_layers':sum(m in no_idle for m in moment_by_layer.values()),
        'raw_counts':dict(raw_counts),'removed_boundary_counts':dict(skipped),
        'trace_macros_depth_final_placement_match':True,
        'idle_eligibility':'all allocated physical sites outside source noiseless/idle-suppressed boundary moments; source active-lifetime subsets are NOT transported',
    }
    if include_routed_moment_masks:
        evidence['routed_noiseless_moments']=sorted(
            layer for layer,m in moment_by_layer.items() if m in noiseless)
        evidence['routed_noiseless_idle_moments']=sorted(
            layer for layer,m in moment_by_layer.items() if m in no_idle)
    return dict(result),evidence
