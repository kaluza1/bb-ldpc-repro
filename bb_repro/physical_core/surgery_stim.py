"""Full long-range Stim circuit for the representative in-module M gadget."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

import networkx as nx
import stim

from .bb_code import BBCode, GROSS_CODE, TWO_GROSS_CODE
from .bb_stim import append_noiseless_syndrome_round
from .lpu_checks import (
    DeformedCheckSystem,
    gross_deformed_checks,
    two_gross_deformed_checks,
)
from .measurement_boundary import (
    SingleLogicalMeasurementBoundary,
    build_single_logical_measurement_boundary,
)
from .schedule import (
    ScheduleResult,
    SyndromeCheck,
    solve_graph_coloring_schedule,
    solve_syndrome_schedule,
)
from .stim_noise import (
    NoisyStimCircuit,
    active_lifetime_idle_eligibility,
    inject_stim_noise,
)


@dataclass(frozen=True)
class DeformedRoundRecords:
    by_name: Mapping[str, tuple[int, ...]]


def _check_map(system: DeformedCheckSystem) -> Mapping[str, SyndromeCheck]:
    return {check.name: check for check in system.checks}


def _append_detector_from_absolute(
    circuit: stim.Circuit,
    records: Sequence[int],
    coordinates: tuple[float, ...],
) -> None:
    cursor = circuit.num_measurements
    circuit.append(
        "DETECTOR",
        [stim.target_rec(record - cursor) for record in records],
        coordinates,
    )


def _append_controlled_pauli_layer(
    circuit: stim.Circuit, interactions
) -> None:
    y_data = [item.data for item in interactions if item.pauli == "Y"]
    if y_data:
        circuit.append("S_DAG", y_data)
    cx_targets: list[int] = []
    cz_targets: list[int] = []
    for item in interactions:
        target = cx_targets if item.pauli in {"X", "Y"} else cz_targets
        target.extend((item.ancilla, item.data))
    if cx_targets:
        circuit.append("CX", cx_targets)
    if cz_targets:
        circuit.append("CZ", cz_targets)
    if y_data:
        circuit.append("S", y_data)


def append_deformed_cycles(
    circuit: stim.Circuit,
    system: DeformedCheckSystem,
    schedule: ScheduleResult,
    *,
    cycles: int,
) -> tuple[DeformedRoundRecords, ...]:
    """Emit Appendix A.5 rounds with boundary edge operations overlapped.

    The initial edge reset shares the first check-preparation moment.  The
    final check-measurement moment is intentionally left open so the caller can
    append the Step-3 edge-Z readout before closing it with ``TICK``.  These
    operations have disjoint supports and the overlap removes two artificial
    serialized idle moments from the earlier reconstruction.
    """

    if cycles < 1:
        raise ValueError("cycles must be positive")
    schedule.validate(system.checks)
    checks = _check_map(system)
    interactions_by_check: dict[str, list] = defaultdict(list)
    for item in schedule.interactions:
        interactions_by_check[item.check].append(item)

    events: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    round_measurement_events: dict[tuple[int, int], str] = {}
    time_shift = 1  # earliest Bell initialization is moment zero
    for cycle in range(cycles):
        offset = cycle * schedule.coefficient + time_shift
        for check in system.checks:
            items = interactions_by_check[check.name]
            if check.bell_pair is None:
                first = min(item.time for item in items)
                last = max(item.time for item in items)
                events[offset + first - 1]["prep_single"].append(check)
                events[offset + last + 1]["measure"].append((cycle, check))
            else:
                bell_time = schedule.bell_preparation_times[check.name]
                last = max(item.time for item in items)
                events[offset + bell_time - 1]["prep_bell"].append(check)
                events[offset + bell_time]["bell_cx"].append(check)
                events[offset + last + 1]["measure"].append((cycle, check))
        for item in schedule.interactions:
            events[offset + item.time]["interaction"].append(item)

    circuit.append("R", system.active_edge_data_qubits)
    records_by_round: list[dict[str, tuple[int, ...]]] = [
        {} for _ in range(cycles)
    ]
    event_moments = sorted(events)
    for event_offset, moment in enumerate(event_moments):
        event = events[moment]
        for check in sorted(event.get("prep_single", ()), key=lambda value: value.name):
            circuit.append("RX", check.ancillas)
        for check in sorted(event.get("prep_bell", ()), key=lambda value: value.name):
            first, second = check.bell_pair  # type: ignore[misc]
            circuit.append("RX", [first])
            circuit.append("R", [second])
        for check in sorted(event.get("bell_cx", ()), key=lambda value: value.name):
            circuit.append("CX", check.bell_pair)
        _append_controlled_pauli_layer(circuit, event.get("interaction", ()))
        for cycle, check in sorted(
            event.get("measure", ()), key=lambda value: value[1].name
        ):
            before = circuit.num_measurements
            circuit.append("MX", check.ancillas)
            records_by_round[cycle][check.name] = tuple(
                range(before, before + len(check.ancillas))
            )
        if event_offset + 1 < len(event_moments):
            circuit.append("TICK")

    result = tuple(DeformedRoundRecords(records) for records in records_by_round)
    expected_names = {check.name for check in system.checks}
    for cycle, round_records in enumerate(result):
        if set(round_records.by_name) != expected_names:
            raise AssertionError(f"cycle {cycle} has incomplete check records")
        if cycle == 0:
            # Extended BB checks and cycle checks are fixed by the initial BB
            # state and |0> edge preparations.  Vertex outcomes are gauge-
            # random except for their global logical parity.
            known = [
                name
                for name in expected_names
                if name.startswith("bb:") or name.startswith("cycle:")
            ]
            for detector_index, name in enumerate(sorted(known)):
                _append_detector_from_absolute(
                    circuit,
                    round_records.by_name[name],
                    (detector_index, cycle, 0),
                )
        else:
            previous = result[cycle - 1]
            for detector_index, name in enumerate(sorted(expected_names)):
                _append_detector_from_absolute(
                    circuit,
                    round_records.by_name[name] + previous.by_name[name],
                    (detector_index, cycle, 0),
                )
    return result


def _active_graph(system: DeformedCheckSystem) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(system.graph.active_subset_for(system.generators).vertex_ids)
    for edge in system.graph.edges:
        if edge.id in system.active_edge_ids:
            graph.add_edge(*edge.endpoints, edge_id=edge.id)
    if not nx.is_connected(graph):
        raise ValueError("active LPU graph is disconnected")
    return graph


def _correction_parity_edges(
    system: DeformedCheckSystem,
) -> Mapping[int, frozenset[str]]:
    """For each original BB check, the Step-4 tracked-correction edges whose
    parity flips that check's expected eigenvalue.

    Mirrors :func:`_append_tracked_return_correction`'s graph/path traversal,
    but computes the GF(2) linear combination of edge measurement records
    that reproduces the same correction decision instead of emitting gates.
    A check-support qubit ``q`` corrected with Pauli ``p`` by vertex ``v``
    (because ``q`` is one of ``v``'s code-qubit terms) flips ``check_index``'s
    eigenvalue exactly when ``p`` anticommutes with ``check_index``'s Pauli
    type; that flip is conditioned on the parity of the edge measurements
    along ``v``'s path from the graph root, matching
    :func:`_append_tracked_return_correction`'s per-edge controlled gates.
    Composing an even number of such flips for the same check cancels, which
    is why edge sets are combined with symmetric difference (GF(2) XOR)
    rather than union.
    """

    graph = _active_graph(system)
    root = min(graph.nodes)
    paths = nx.single_source_shortest_path(graph, root)
    checks = _check_map(system)
    result: dict[int, set[str]] = defaultdict(set)
    for vertex in sorted(graph.nodes):
        vertex_check = checks[f"vertex:{vertex}"]
        code_terms = [term for term in vertex_check.terms if term.data < system.code.n]
        if not code_terms:
            continue
        path = paths[vertex]
        path_edges = frozenset(
            graph.edges[left, right]["edge_id"] for left, right in zip(path, path[1:])
        )
        if not path_edges:
            continue
        for term in code_terms:
            for check_index in system.code.data_check_supports[term.data]:
                check_type, _, _ = system.code.decode_check_index(check_index)
                if term.pauli != check_type:
                    result[check_index] ^= path_edges
    return {index: frozenset(edges) for index, edges in result.items()}


def _append_tracked_return_correction(
    circuit: stim.Circuit,
    system: DeformedCheckSystem,
    edge_measurements: Mapping[str, int],
) -> None:
    graph = _active_graph(system)
    root = min(graph.nodes)
    paths = nx.single_source_shortest_path(graph, root)
    checks = _check_map(system)
    cursor = circuit.num_measurements
    for vertex in sorted(graph.nodes):
        vertex_check = checks[f"vertex:{vertex}"]
        code_terms = [term for term in vertex_check.terms if term.data < system.code.n]
        path = paths[vertex]
        for left, right in zip(path, path[1:]):
            edge_id = graph.edges[left, right]["edge_id"]
            control = stim.target_rec(edge_measurements[edge_id] - cursor)
            for term in code_terms:
                if term.pauli == "Y":
                    # A tracked Pauli-Y correction is XZ up to an irrelevant
                    # phase.  Keeping it as two record-controlled Clifford
                    # updates lets the noise layer identify both as software
                    # feedback instead of a physical two-qubit CY gate.
                    circuit.append("CX", [control, term.data])
                    circuit.append("CZ", [control, term.data])
                else:
                    circuit.append(f"C{term.pauli}", [control, term.data])


@dataclass(frozen=True)
class MeasurementExperiment:
    system: DeformedCheckSystem
    schedule: ScheduleResult
    cycles: int
    physical_error_rate: float
    ideal_body: stim.Circuit
    noisy_body: NoisyStimCircuit
    boundary: SingleLogicalMeasurementBoundary
    boundary_tail: stim.Circuit
    noiseless_body_moments: tuple[int, ...]
    idle_eligible_qubits_by_moment: Mapping[int, tuple[int, ...]]
    noiseless_idle_body_moments: tuple[int, ...]
    circuit: stim.Circuit

    def validate_noiseless(self, *, shots: int = 8) -> None:
        dets, obs = self.circuit.without_noise().compile_detector_sampler(
            seed=0
        ).sample(shots=shots, separate_observables=True)
        if dets.any() or obs.any():
            raise ValueError(
                f"M circuit is nondeterministic: detectors={dets.sum()}, "
                f"observables={obs.sum()}"
            )

    def metadata(self) -> dict[str, object]:
        return {
            "schema": "tour-de-gross-independent-M-stim-v1",
            "code": self.system.code.key,
            "instruction": "M(Y1)",
            "cycles": self.cycles,
            "physical_error_rate": self.physical_error_rate,
            "system": self.system.metadata(),
            "schedule": self.schedule.metadata(),
            "noise": self.noisy_body.metadata.to_dict(),
            "boundary": self.boundary.metadata(),
            "noiseless_body_moments": list(self.noiseless_body_moments),
            "noiseless_idle_body_moments": list(
                self.noiseless_idle_body_moments
            ),
            "idle_lifetime_policy": (
                "code data active at entry; edge/check ancillas active only "
                "from reset through destructive measurement"
            ),
            "idle_lifetime_evidence": (
                "paper schedule: check initialization and measurement bound "
                "each ancilla lifetime"
            ),
            "outer_boundary_idle_evidence": (
                "Table 6 N-calibrated reconstruction inference; suppression "
                "of leading/trailing empty data-wire idle slots is not "
                "explicitly stated in the paper"
            ),
            "circuit_qubits_including_references": self.circuit.num_qubits,
            "detectors": self.circuit.num_detectors,
            "logical_observables": self.circuit.num_observables,
            "ideal_body_ticks": sum(
                instruction.name == "TICK"
                for instruction in self.ideal_body.flattened()
                if isinstance(instruction, stim.CircuitInstruction)
            ),
            "controlled_y_lowering": (
                "S_DAG(data); CX(check,data); S(data) in one scheduled macro "
                "moment; the CX is the sole two-qubit fault location"
            ),
        }


def build_measurement_experiment(
    system: DeformedCheckSystem,
    *,
    cycles: int,
    physical_error_rate: float,
    schedule_time_limit_seconds: float = 60.0,
    schedule_method: str = "integer-programming",
    validate_noiseless: bool = True,
) -> MeasurementExperiment:
    """Build initialize/deform/repeat/return/correct/readout for M(Y1)."""

    if system.generators != frozenset(("X1", "Z1")):
        raise ValueError("the validated benchmark boundary currently targets Y1=X1*Z1")
    if cycles < 1:
        raise ValueError("cycles must be positive")
    if schedule_method == "integer-programming":
        schedule = solve_syndrome_schedule(
            system.checks,
            maximum_time=11,
            time_limit_seconds=schedule_time_limit_seconds,
        )
    elif schedule_method == "graph-coloring":
        first_bb_ancilla = system.code.n + system.code.k
        schedule = solve_graph_coloring_schedule(
            system.checks,
            bb_data_qubits=range(system.code.n),
            bb_ancillas=range(
                first_bb_ancilla,
                first_bb_ancilla + system.code.number_of_checks,
            ),
            coefficient=12,
            time_limit_seconds=schedule_time_limit_seconds,
        )
    else:
        raise ValueError(
            "schedule_method must be integer-programming or graph-coloring"
        )
    body = stim.Circuit()
    deformed_records = append_deformed_cycles(
        body, system, schedule, cycles=cycles
    )
    last_deformed = deformed_records[-1]

    edge_measurements: dict[str, int] = {}
    for edge_id in sorted(system.active_edge_ids):
        edge_measurements[edge_id] = body.num_measurements
        body.append("M", [system.layout.edge_data[edge_id]])
    body.append("TICK")
    final_stabilizer_start = body.num_ticks
    returned = append_noiseless_syndrome_round(
        body,
        system.code,
        previous_records=None,
        append_detectors=False,
    )
    final_stabilizer_stop = body.num_ticks
    noiseless_body_moments = tuple(
        range(final_stabilizer_start, final_stabilizer_stop)
    )

    # Close each modified BB stabilizer against the undeformed return round.
    for check_index in range(system.code.number_of_checks):
        name_prefix = system.code.decode_check_index(check_index)
        check_name = f"bb:{name_prefix[0]}:{name_prefix[1]}:{name_prefix[2]}"
        records = list(last_deformed.by_name[check_name])
        records.append(returned.by_check[check_index])
        records.extend(
            edge_measurements[edge_id]
            for edge_id, attached in system.edge_to_code_checks.items()
            if check_index in attached
        )
        _append_detector_from_absolute(body, records, (check_index, cycles, 1))

    # Z-edge readout closes all retained cycle checks.
    for offset, cycle in enumerate(
        sorted(
            (
                cycle
                for cycle in system.graph.cycles
                if cycle.id
                in system.graph.active_subset_for(system.generators).cycle_ids
            ),
            key=lambda value: value.id,
        )
    ):
        records = list(last_deformed.by_name[f"cycle:{cycle.id}"])
        records.extend(edge_measurements[edge_id] for edge_id in cycle.edge_ids)
        _append_detector_from_absolute(
            body, records, (system.code.number_of_checks + offset, cycles, 1)
        )

    _append_tracked_return_correction(body, system, edge_measurements)
    physical_qubits = tuple(
        list(range(system.code.n))
        + list(
            range(
                system.code.n + system.code.k,
                system.layout.stop_lpu_qubit,
            )
        )
    )
    idle_eligible_qubits_by_moment = active_lifetime_idle_eligibility(
        body,
        physical_qubits=physical_qubits,
        initially_active_qubits=range(system.code.n),
    )
    noiseless_idle_body_moments = (
        (0, final_stabilizer_start - 1)
        if final_stabilizer_start > 1
        else (0,)
    )
    noisy_body = inject_stim_noise(
        body,
        physical_error_rate,
        idle_qubits=physical_qubits,
        idle_eligible_qubits_by_moment=idle_eligible_qubits_by_moment,
        noiseless_idle_moments=noiseless_idle_body_moments,
        noiseless_moments=noiseless_body_moments,
    )

    boundary = build_single_logical_measurement_boundary(
        system.code, logical_index=0, pauli="Y"
    )
    # Record indices created by the body do not change when noiseless boundary
    # preparation is prepended because the preparation contains no measurements.
    vertex_measurement_records = tuple(
        record
        for name, records in sorted(last_deformed.by_name.items())
        if name.startswith("vertex:")
        for record in records
    )
    # Build the readout as an explicit component.  Stim coalesces adjacent
    # instructions when circuits are concatenated (for example a feedback CX
    # at the end of the body and a CX at the start of inverse preparation).
    # Consequently, recovering the tail later by slicing the concatenated
    # circuit at an instruction count is not reliable.  A disposable MPAD
    # gives the builder the correct record cursor; slicing it away leaves a
    # standalone tail whose rec offsets are valid after any body with the same
    # measurement count.
    tail_builder = stim.Circuit()
    tail_builder.append("MPAD", [0] * body.num_measurements)
    tail_start = len(tail_builder)
    # The tracked Step-4 correction is applied after the return syndrome was
    # measured, so a naive comparison against the pre-correction `returned`
    # records would require adding the tracked syndrome-frame flips a second
    # time.  `_correction_parity_edges` computes exactly that second copy (the
    # GF(2) parity of edge records whose Step-4 correction flips each check),
    # so including both the `returned` record and those same edge records
    # cancels the correction's effect algebraically and closes the detector
    # locally, instead of leaving each check's boundary detector dependent on
    # the qubits' entire history since their last physical reset.
    correction_parity_edges = _correction_parity_edges(system)
    closing_records = {
        check_index: (
            returned.by_check[check_index],
            *(
                edge_measurements[edge_id]
                for edge_id in sorted(correction_parity_edges.get(check_index, ()))
            ),
        )
        for check_index in range(system.code.number_of_checks)
    }
    boundary.append_final_readout_to(
        tail_builder,
        last_original_check_records=closing_records,
        logical_measurement_records=vertex_measurement_records,
    )
    boundary_tail = tail_builder[tail_start:]
    circuit = stim.Circuit()
    boundary.append_preparation_to(circuit)
    circuit += noisy_body.circuit
    circuit += boundary_tail
    result = MeasurementExperiment(
        system=system,
        schedule=schedule,
        cycles=cycles,
        physical_error_rate=physical_error_rate,
        ideal_body=body,
        noisy_body=noisy_body,
        boundary=boundary,
        boundary_tail=boundary_tail,
        noiseless_body_moments=noiseless_body_moments,
        idle_eligible_qubits_by_moment=idle_eligible_qubits_by_moment,
        noiseless_idle_body_moments=noiseless_idle_body_moments,
        circuit=circuit,
    )
    if validate_noiseless:
        result.validate_noiseless()
    return result


def build_gross_y1_experiment(
    *,
    physical_error_rate: float = 0.0,
    cycles: int = 10,
    schedule_method: str = "integer-programming",
    validate_noiseless: bool = True,
) -> MeasurementExperiment:
    return build_measurement_experiment(
        gross_deformed_checks(("X1", "Z1")),
        cycles=cycles,
        physical_error_rate=physical_error_rate,
        schedule_method=schedule_method,
        validate_noiseless=validate_noiseless,
    )


def build_two_gross_y1_experiment(
    *,
    physical_error_rate: float = 0.0,
    cycles: int = 18,
    schedule_method: str = "integer-programming",
    validate_noiseless: bool = True,
) -> MeasurementExperiment:
    return build_measurement_experiment(
        two_gross_deformed_checks(("X1", "Z1")),
        cycles=cycles,
        physical_error_rate=physical_error_rate,
        schedule_method=schedule_method,
        validate_noiseless=validate_noiseless,
    )


__all__ = [
    "DeformedRoundRecords",
    "MeasurementExperiment",
    "append_deformed_cycles",
    "build_gross_y1_experiment",
    "build_measurement_experiment",
    "build_two_gross_y1_experiment",
]
