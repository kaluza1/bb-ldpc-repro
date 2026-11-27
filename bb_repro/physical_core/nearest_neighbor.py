"""Route a validated long-range M/C circuit onto an open nearest-neighbour grid."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import time
from typing import Any, Mapping, Sequence

import networkx as nx
from qiskit import QuantumCircuit
import stim

from .routing import near_square_open_grid
from .stim_noise import NoisyStimCircuit, inject_stim_noise
from .surgery_stim import MeasurementExperiment


GREEDY_ROUTER_PROFILE = "manhattan-greedy-fused"


@dataclass(frozen=True)
class StoredDetector:
    records: tuple[int, ...]
    coordinates: tuple[float, ...]


@dataclass(frozen=True)
class StoredFeedback:
    gate: str
    record: int
    target_old_qubit: int


@dataclass(frozen=True)
class QiskitBodyTranslation:
    circuit: QuantumCircuit
    physical_old_qubits: tuple[int, ...]
    old_to_token: Mapping[int, int]
    token_to_old: Mapping[int, int]
    measurement_source_to_old_record: Mapping[int, int]
    detectors: tuple[StoredDetector, ...]
    feedback: tuple[StoredFeedback, ...]
    old_measurements: int


def _absolute_record(cursor: int, target: stim.GateTarget) -> int:
    if not target.is_measurement_record_target:
        raise ValueError("target is not a measurement record")
    record = cursor + int(target.value)
    if not 0 <= record < cursor:
        raise ValueError("record target lies outside preceding measurements")
    return record


def translate_body_to_qiskit(
    body: stim.Circuit,
    *,
    physical_old_qubits: Sequence[int],
) -> QiskitBodyTranslation:
    """Translate physical operations while storing record-level annotations."""

    physical = tuple(physical_old_qubits)
    if len(physical) != len(set(physical)):
        raise ValueError("physical_old_qubits contains duplicates")
    old_to_token = {old: token for token, old in enumerate(physical)}
    token_to_old = {token: old for old, token in old_to_token.items()}
    qc = QuantumCircuit(len(physical), body.num_measurements)
    source_to_record: dict[int, int] = {}
    detectors: list[StoredDetector] = []
    feedback: list[StoredFeedback] = []
    old_cursor = 0

    def token(old: int) -> int:
        try:
            return old_to_token[old]
        except KeyError as exc:
            raise ValueError(f"body touches nonphysical qubit {old}") from exc

    for instruction in body.flattened():
        if not isinstance(instruction, stim.CircuitInstruction):
            raise AssertionError("flattened body contains a repeat block")
        name = instruction.name
        targets = instruction.targets_copy()
        if name == "DETECTOR":
            detectors.append(
                StoredDetector(
                    tuple(_absolute_record(old_cursor, target) for target in targets),
                    tuple(float(value) for value in instruction.gate_args_copy()),
                )
            )
            continue
        if name in {"QUBIT_COORDS", "SHIFT_COORDS", "OBSERVABLE_INCLUDE"}:
            continue
        if name == "TICK":
            qc.barrier(*range(qc.num_qubits))
            continue
        if name in {"CX", "CZ"} and any(
            target.is_measurement_record_target for target in targets
        ):
            for offset in range(0, len(targets), 2):
                control, target = targets[offset : offset + 2]
                feedback.append(
                    StoredFeedback(
                        name,
                        _absolute_record(old_cursor, control),
                        int(target.value),
                    )
                )
            continue
        if name in {"R", "RX"}:
            for target in targets:
                qid = token(int(target.value))
                qc.reset(qid)
                if name == "RX":
                    qc.h(qid)
            continue
        if name in {"M", "MX"}:
            for target in targets:
                qid = token(int(target.value))
                if name == "MX":
                    qc.h(qid)
                qc.measure(qid, old_cursor)
                source_to_record[len(qc.data) - 1] = old_cursor
                old_cursor += 1
            continue
        if name in {"H", "S", "S_DAG"}:
            method = {"H": qc.h, "S": qc.s, "S_DAG": qc.sdg}[name]
            for target in targets:
                method(token(int(target.value)))
            continue
        if name in {"CX", "CZ", "SWAP", "CXSWAP", "CZSWAP"}:
            if len(targets) % 2:
                raise ValueError(f"{name} has an odd target count")
            for offset in range(0, len(targets), 2):
                first, second = targets[offset : offset + 2]
                left, right = token(int(first.value)), token(int(second.value))
                if name == "CX":
                    qc.cx(left, right)
                elif name == "CZ":
                    qc.cz(left, right)
                elif name == "SWAP":
                    qc.swap(left, right)
                else:
                    raise ValueError("fused macros are expected only after routing")
            continue
        raise ValueError(f"unsupported body instruction {name!r}")
    if old_cursor != body.num_measurements:
        raise AssertionError("body measurement accounting is incomplete")
    return QiskitBodyTranslation(
        circuit=qc,
        physical_old_qubits=physical,
        old_to_token=old_to_token,
        token_to_old=token_to_old,
        measurement_source_to_old_record=source_to_record,
        detectors=tuple(detectors),
        feedback=tuple(feedback),
        old_measurements=old_cursor,
    )


@dataclass(frozen=True)
class RoutedBody:
    circuit: stim.Circuit
    old_to_new_record: Mapping[int, int]
    initial_token_to_site: Mapping[int, int]
    final_token_to_site: Mapping[int, int]
    macro_counts: Mapping[str, int]
    source_instructions: int
    routed_steps: int
    routed_layers: int
    schedule_duration: int
    elapsed_seconds: float
    profile: str


@dataclass(frozen=True)
class _ScheduledGreedyOperation:
    layer: int
    order: int
    operation: str
    sites: tuple[int, ...]
    old_record: int | None = None


def route_translated_body_greedy(source: QiskitBodyTranslation) -> RoutedBody:
    """Deterministically route every source gate by a shortest open-grid path.

    Routing SWAPs update the logical-token placement.  When a non-local CX/CZ
    reaches its final edge, the source gate and the final placement exchange
    are represented by one CXSWAP/CZSWAP macro.  Operations are packed into
    the earliest layer allowed by token availability, preserving all
    same-token dependencies and every Qiskit barrier.
    """

    started = time.perf_counter()
    graph, _shape = near_square_open_grid(source.circuit.num_qubits)
    initial = {token: token for token in range(source.circuit.num_qubits)}
    position = dict(initial)
    occupant = {site: token for token, site in position.items()}
    available = {token: 0 for token in position}
    floor = 0
    scheduled: list[_ScheduledGreedyOperation] = []
    order = 0

    def token_for_qubit(qubit: Any) -> int:
        return int(source.circuit.find_bit(qubit).index)

    def schedule(
        operation: str,
        sites: tuple[int, ...],
        tokens: tuple[int, ...],
        *,
        old_record: int | None = None,
    ) -> int:
        nonlocal order
        layer = max((floor, *(available[token] for token in tokens)))
        scheduled.append(
            _ScheduledGreedyOperation(
                layer=layer,
                order=order,
                operation=operation,
                sites=sites,
                old_record=old_record,
            )
        )
        order += 1
        for token in tokens:
            available[token] = layer + 1
        return layer

    def routing_swap(left: int, right: int, operation: str = "SWAP") -> None:
        left_token, right_token = occupant[left], occupant[right]
        schedule(operation, (left, right), (left_token, right_token))
        occupant[left], occupant[right] = right_token, left_token
        position[left_token], position[right_token] = right, left

    single_operation_map = {
        "reset": "R",
        "h": "H",
        "s": "S",
        "sdg": "S_DAG",
        "measure": "M",
    }
    for source_index, instruction in enumerate(source.circuit.data):
        raw = instruction.operation.name
        logical = tuple(token_for_qubit(qubit) for qubit in instruction.qubits)
        if raw == "barrier":
            floor = max((floor, *available.values()))
            continue
        if raw in single_operation_map:
            if len(logical) != 1:
                raise AssertionError(f"{raw} is not a one-token operation")
            token = logical[0]
            old_record = (
                source.measurement_source_to_old_record[source_index]
                if raw == "measure"
                else None
            )
            schedule(
                single_operation_map[raw],
                (position[token],),
                (token,),
                old_record=old_record,
            )
            continue
        if raw not in {"cx", "cz"}:
            raise ValueError(
                f"greedy router does not support source operation {raw!r}"
            )
        if len(logical) != 2:
            raise AssertionError(f"{raw} is not a two-token operation")
        first_token, second_token = logical
        path = nx.shortest_path(
            graph, position[first_token], position[second_token]
        )
        for left, right in zip(path[:-2], path[1:-1], strict=True):
            if occupant[left] != first_token:
                raise AssertionError("shortest-path replay lost the moving token")
            routing_swap(left, right)
        first_site = position[first_token]
        second_site = position[second_token]
        if not graph.has_edge(first_site, second_site):
            raise AssertionError("greedy path did not make source tokens adjacent")
        if len(path) == 2:
            schedule(
                "CX" if raw == "cx" else "CZ",
                (first_site, second_site),
                (first_token, second_token),
            )
        else:
            routing_swap(
                first_site,
                second_site,
                "CXSWAP" if raw == "cx" else "CZSWAP",
            )

    layers: dict[int, list[_ScheduledGreedyOperation]] = {}
    for operation in scheduled:
        layers.setdefault(operation.layer, []).append(operation)
    output = stim.Circuit()
    record_map: dict[int, int] = {}
    counts: Counter[str] = Counter()
    for layer in sorted(layers):
        touched: set[int] = set()
        for operation in sorted(layers[layer], key=lambda item: item.order):
            if touched.intersection(operation.sites):
                raise AssertionError("greedy layer contains a site collision")
            touched.update(operation.sites)
            if operation.old_record is not None:
                record_map[operation.old_record] = output.num_measurements
            output.append(operation.operation, operation.sites)
            counts[operation.operation] += 1
        output.append("TICK")
    if set(record_map) != set(range(source.old_measurements)):
        raise AssertionError("greedy measurement record map is incomplete")

    cursor = output.num_measurements
    for feedback in source.feedback:
        control = stim.target_rec(record_map[feedback.record] - cursor)
        target_token = source.old_to_token[feedback.target_old_qubit]
        output.append(feedback.gate, [control, position[target_token]])
    for detector in source.detectors:
        output.append(
            "DETECTOR",
            [stim.target_rec(record_map[record] - cursor) for record in detector.records],
            detector.coordinates,
        )
    elapsed = time.perf_counter() - started
    layer_count = max(layers, default=-1) + 1
    return RoutedBody(
        circuit=output,
        old_to_new_record=record_map,
        initial_token_to_site=initial,
        final_token_to_site=position,
        macro_counts=dict(sorted(counts.items())),
        source_instructions=len(source.circuit.data),
        routed_steps=len(scheduled),
        routed_layers=layer_count,
        schedule_duration=layer_count,
        elapsed_seconds=elapsed,
        profile=GREEDY_ROUTER_PROFILE,
    )


def _remap_boundary_circuit(
    circuit: stim.Circuit,
    *,
    qubit_map: Mapping[int, int],
    initial_old_cursor: int = 0,
    initial_new_cursor: int = 0,
    record_map: Mapping[int, int] | None = None,
) -> tuple[stim.Circuit, dict[int, int]]:
    output = stim.Circuit()
    records = dict(record_map or {})
    old_cursor = initial_old_cursor
    new_cursor = initial_new_cursor
    for instruction in circuit.flattened():
        if not isinstance(instruction, stim.CircuitInstruction):
            raise AssertionError("flattened boundary contains repeat")
        remapped: list[stim.GateTarget | int] = []
        for target in instruction.targets_copy():
            if target.is_qubit_target:
                remapped.append(qubit_map[int(target.value)])
            elif target.is_measurement_record_target:
                old_record = _absolute_record(old_cursor, target)
                remapped.append(stim.target_rec(records[old_record] - new_cursor))
            else:
                remapped.append(target)
        before_old = old_cursor
        before_new = new_cursor
        output.append(
            instruction.name,
            remapped,
            instruction.gate_args_copy(),
        )
        produced = instruction.num_measurements
        for offset in range(produced):
            records[before_old + offset] = before_new + offset
        old_cursor += produced
        new_cursor += produced
    return output, records


@dataclass(frozen=True)
class NearestNeighbourExperiment:
    source: MeasurementExperiment
    routed_body: RoutedBody
    ideal_body: stim.Circuit
    noisy_body: NoisyStimCircuit
    boundary_prefix: stim.Circuit
    boundary_tail: stim.Circuit
    circuit: stim.Circuit

    def validate_noiseless(self, shots: int = 4) -> None:
        dets, obs = self.circuit.without_noise().compile_detector_sampler(
            seed=0
        ).sample(shots, separate_observables=True)
        if dets.any() or obs.any():
            raise ValueError("routed circuit is not noiselessly deterministic")

    def metadata(self) -> dict[str, object]:
        source_metadata = self.source.metadata()
        return {
            "schema": "tour-de-gross-independent-nearest-neighbour-v1",
            "evidence_class": "new-nearest-neighbour-extension",
            "code": self.source.system.code.key,
            "instruction": source_metadata.get("instruction", "unknown"),
            "source_schema": source_metadata.get("schema", "unknown"),
            "profile": self.routed_body.profile,
            "router_elapsed_seconds": self.routed_body.elapsed_seconds,
            "source_instructions": self.routed_body.source_instructions,
            "routed_steps": self.routed_body.routed_steps,
            "routed_layers": self.routed_body.routed_layers,
            "schedule_duration": self.routed_body.schedule_duration,
            "macro_counts": dict(self.routed_body.macro_counts),
            "noise": self.noisy_body.metadata.to_dict(),
            "qubits_including_references": self.circuit.num_qubits,
            "detectors": self.circuit.num_detectors,
            "observables": self.circuit.num_observables,
        }


def build_nearest_neighbor_experiment(
    source: MeasurementExperiment,
    *,
    validate_noiseless: bool = True,
) -> NearestNeighbourExperiment:
    physical_old = source.noisy_body.metadata.idle_qubits
    translation = translate_body_to_qiskit(
        source.ideal_body, physical_old_qubits=physical_old
    )
    routed = route_translated_body_greedy(translation)
    physical_count = len(physical_old)
    reference_count = source.system.code.k - 1
    reference_start = source.boundary.base.data_qubits
    prep_old = source.boundary.base.preparation
    tail_old = source.boundary_tail

    initial_qubits: dict[int, int] = {}
    final_qubits: dict[int, int] = {}
    for old in physical_old:
        token = translation.old_to_token[old]
        initial_qubits[old] = routed.initial_token_to_site[token]
        final_qubits[old] = routed.final_token_to_site[token]
    for reference in range(reference_count):
        old = reference_start + reference
        site = physical_count + reference
        initial_qubits[old] = site
        final_qubits[old] = site
    prep_new, _ = _remap_boundary_circuit(
        prep_old, qubit_map=initial_qubits
    )
    tail_new, _ = _remap_boundary_circuit(
        tail_old,
        qubit_map=final_qubits,
        initial_old_cursor=source.ideal_body.num_measurements,
        initial_new_cursor=routed.circuit.num_measurements,
        record_map=routed.old_to_new_record,
    )
    noisy = inject_stim_noise(
        routed.circuit,
        source.physical_error_rate,
        idle_qubits=tuple(range(physical_count)),
    )
    full = prep_new + noisy.circuit + tail_new
    result = NearestNeighbourExperiment(
        source=source,
        routed_body=routed,
        ideal_body=routed.circuit,
        noisy_body=noisy,
        boundary_prefix=prep_new,
        boundary_tail=tail_new,
        circuit=full,
    )
    if validate_noiseless:
        result.validate_noiseless()
    return result


__all__ = [
    "GREEDY_ROUTER_PROFILE",
    "NearestNeighbourExperiment",
    "QiskitBodyTranslation",
    "RoutedBody",
    "build_nearest_neighbor_experiment",
    "route_translated_body_greedy",
    "translate_body_to_qiskit",
]
