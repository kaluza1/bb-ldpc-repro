"""Independent Figure-13 reconstruction of the inter-module X1 tensor X1 measurement.

The construction joins two left half-LPUs with ``d-1`` pairs of bridge
qubits.  Each pair is identified by a two-ancilla Bell check, while the
``d-2`` retained weight-four bridge cycles are measured by Bell checks.  This is the
1-to-1 adapter used in Figure 13(b); the paper does not publish its gate-level
netlist, so qubit numbering and the particular schedule tie-breaking are explicitly
classified as deterministic reconstruction choices.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, Sequence

import networkx as nx
import stim

from .bb_code import BBCode, GROSS_CODE, TWO_GROSS_CODE
from .bb_stim import (
    code_logicals_x,
    code_logicals_z,
    code_stabilizers,
    syndrome_layer_interactions,
)
from .choi import ChoiBoundary, build_choi_boundary
from .lpu_checks import DeformedCheckSystem, gross_deformed_checks, two_gross_deformed_checks
from .lpu_graph import Component, GrossLpuGraph
from .schedule import (
    CheckTerm,
    ScheduleResult,
    SyndromeCheck,
    solve_graph_coloring_schedule,
    solve_syndrome_schedule,
    validate_commuting_checks,
)
from .stim_noise import (
    NoisyStimCircuit,
    active_lifetime_idle_eligibility,
    inject_stim_noise,
)
from .surgery_stim import append_deformed_cycles


MODULES = ("A", "B")


def _pad_and_shift(pauli: stim.PauliString, *, offset: int, width: int) -> stim.PauliString:
    result = stim.PauliString(width)
    for index in range(len(pauli)):
        result[offset + index] = pauli[index]
    return result


@dataclass(frozen=True)
class IntermoduleLayout:
    reference_qubits: tuple[int, ...]
    bb_ancillas: Mapping[tuple[str, int], int]
    edge_data: Mapping[tuple[str, str], int]
    vertex_ancillas: Mapping[tuple[str, str], tuple[int, ...]]
    half_cycle_ancillas: Mapping[tuple[str, str], int]
    adapter_vertex_ancillas: Mapping[str, tuple[int, int]]
    adapter_cycle_ancillas: Mapping[str, tuple[int, int]]
    first_physical_ancilla: int
    stop_physical_qubit: int


@dataclass(frozen=True)
class IntermoduleCheckSystem:
    code: BBCode
    graph: GrossLpuGraph
    layout: IntermoduleLayout
    checks: tuple[SyndromeCheck, ...]
    edge_to_code_checks: Mapping[tuple[str, str], tuple[int, ...]]
    cycle_edges: Mapping[str, tuple[tuple[str, str], ...]]
    combined_graph: nx.Graph

    @property
    def active_edge_keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self.layout.edge_data))

    @property
    def active_edge_data_qubits(self) -> tuple[int, ...]:
        return tuple(self.layout.edge_data[key] for key in self.active_edge_keys)

    @property
    def physical_qubits(self) -> tuple[int, ...]:
        references = set(self.layout.reference_qubits)
        return tuple(
            qubit
            for qubit in range(self.layout.stop_physical_qubit)
            if qubit not in references
        )

    def metadata(self) -> dict[str, object]:
        return {
            "evidence_class": "paper-structure-plus-deterministic-reconstruction",
            "paper_method": "Section 2.4 and Appendix A.4, Figure 13(b)",
            "representative": "X1 tensor X1",
            "code": self.code.key,
            "modules": 2,
            "bridge_qubits_per_module": self.graph.bridge_size,
            "adapter_check_qubits": self.graph.code_code_adapter_check_count,
            "retained_split_bridge_cycles": self.graph.bridge_size - 1,
            "active_edge_data_qubits": len(self.layout.edge_data),
            "syndrome_checks": len(self.checks),
            "physical_qubits_excluding_references": len(self.physical_qubits),
            "reference_qubits": len(self.layout.reference_qubits),
            "unpublished_choices": (
                "physical numbering; Bell-check orientation; schedule tie-breaking"
            ),
        }

    def validate(self) -> None:
        validate_commuting_checks(self.checks)
        if self.graph.code_code_adapter_check_count != 2 * self.graph.bridge_size:
            raise AssertionError("adapter check count is inconsistent")
        if len(self.layout.adapter_vertex_ancillas) != self.graph.bridge_size:
            raise AssertionError("one bridge-identification Bell check is required per bridge")
        if len(self.layout.adapter_cycle_ancillas) != self.graph.bridge_size - 1:
            raise AssertionError("connected bridge has d-2 retained split cycles")
        if not nx.is_connected(self.combined_graph):
            raise ValueError("inter-module gauging graph must be connected")


def _allocate_intermodule_layout(
    code: BBCode,
    graph: GrossLpuGraph,
    half: DeformedCheckSystem,
) -> IntermoduleLayout:
    # References occupy the conventional Choi positions directly after both
    # data blocks.  They are excluded from every physical-noise location.
    references = tuple(range(2 * code.n, 2 * code.n + code.k - 1))
    cursor = 2 * code.n + code.k - 1
    first = cursor
    bb: dict[tuple[str, int], int] = {}
    for module in MODULES:
        for check_index in range(code.number_of_checks):
            bb[(module, check_index)] = cursor
            cursor += 1

    subset = graph.active_subset_for(("X1",))
    bridge_ids = tuple(edge.id for edge in graph.edges_in(Component.BRIDGE))
    # Appendix A.4 specifies that the retained U_B checks remain weight four.
    # A left-half inter-module measurement therefore also needs the otherwise
    # inactive E_r edge occurring in each retained bridge cycle.  Those edge
    # qubits participate only in U_B and their final Z readout; the connections
    # from E_r to the original BB checks are not activated for X1.
    retained_bridge_edge_ids = {
        edge_id
        for cycle in graph.cycles_in(Component.UB)
        if cycle.degree == 4
        for edge_id in cycle.edge_ids
    }
    active_edge_ids = set(subset.edge_ids) | set(bridge_ids) | retained_bridge_edge_ids
    edge_data: dict[tuple[str, str], int] = {}
    for module in MODULES:
        for edge_id in sorted(active_edge_ids):
            edge_data[(module, edge_id)] = cursor
            cursor += 1

    vertex: dict[tuple[str, str], tuple[int, ...]] = {}
    for module in MODULES:
        for vertex_id in sorted(subset.vertex_ids):
            width = len(half.layout.vertex_ancillas[vertex_id])
            vertex[(module, vertex_id)] = tuple(range(cursor, cursor + width))
            cursor += width

    half_cycles: dict[tuple[str, str], int] = {}
    for module in MODULES:
        for cycle_id in sorted(subset.cycle_ids):
            half_cycles[(module, cycle_id)] = cursor
            cursor += 1

    adapter_vertices: dict[str, tuple[int, int]] = {}
    for bridge_id in sorted(bridge_ids):
        adapter_vertices[bridge_id] = (cursor, cursor + 1)
        cursor += 2

    retained_ub = tuple(
        cycle for cycle in graph.cycles_in(Component.UB) if cycle.degree == 4
    )
    adapter_cycles: dict[str, tuple[int, int]] = {}
    for cycle in sorted(retained_ub, key=lambda item: item.id):
        adapter_cycles[cycle.id] = (cursor, cursor + 1)
        cursor += 2

    return IntermoduleLayout(
        reference_qubits=references,
        bb_ancillas=MappingProxyType(bb),
        edge_data=MappingProxyType(edge_data),
        vertex_ancillas=MappingProxyType(vertex),
        half_cycle_ancillas=MappingProxyType(half_cycles),
        adapter_vertex_ancillas=MappingProxyType(adapter_vertices),
        adapter_cycle_ancillas=MappingProxyType(adapter_cycles),
        first_physical_ancilla=first,
        stop_physical_qubit=cursor,
    )


def _remap_half_check(
    check: SyndromeCheck,
    *,
    module: str,
    code: BBCode,
    half: DeformedCheckSystem,
    layout: IntermoduleLayout,
) -> SyndromeCheck:
    reverse_edge = {value: key for key, value in half.layout.edge_data.items()}
    reverse_vertex = {
        qubit: (vertex_id, half_index)
        for vertex_id, qubits in half.layout.vertex_ancillas.items()
        for half_index, qubit in enumerate(qubits)
    }
    reverse_cycle = {value: key for key, value in half.layout.cycle_ancilla.items()}

    def data_id(old: int) -> int:
        if old < code.n:
            return (0 if module == "A" else code.n) + old
        return layout.edge_data[(module, reverse_edge[old])]

    def ancilla_id(old: int) -> int:
        first_bb = code.n + code.k
        if first_bb <= old < first_bb + code.number_of_checks:
            return layout.bb_ancillas[(module, old - first_bb)]
        if old in reverse_vertex:
            vertex_id, half_index = reverse_vertex[old]
            return layout.vertex_ancillas[(module, vertex_id)][half_index]
        if old in reverse_cycle:
            return layout.half_cycle_ancillas[(module, reverse_cycle[old])]
        raise ValueError(f"unmapped half-LPU ancilla {old}")

    if check.name.startswith("bb:"):
        name = f"bb:{module}:{check.name[3:]}"
    elif check.name.startswith("vertex:"):
        name = f"vertex:{module}:{check.name[7:]}"
    elif check.name.startswith("cycle:"):
        name = f"cycle:{module}:{check.name[6:]}"
    else:
        raise ValueError(f"unexpected half-check name {check.name}")
    terms = tuple(
        CheckTerm(
            data=data_id(term.data),
            pauli=term.pauli,
            ancilla=ancilla_id(term.ancilla),
            fixed_time=term.fixed_time,
        )
        for term in check.terms
    )
    bell_pair = (
        None
        if check.bell_pair is None
        else tuple(ancilla_id(value) for value in check.bell_pair)
    )
    return SyndromeCheck(name, terms, bell_pair=bell_pair)  # type: ignore[arg-type]


def build_intermodule_check_system(
    code: BBCode,
    graph: GrossLpuGraph,
    half: DeformedCheckSystem,
) -> IntermoduleCheckSystem:
    if half.generators != frozenset(("X1",)):
        raise ValueError("the representative C gadget needs the left X1 half-LPU")
    layout = _allocate_intermodule_layout(code, graph, half)
    checks: list[SyndromeCheck] = []
    for module in MODULES:
        checks.extend(
            _remap_half_check(
                check, module=module, code=code, half=half, layout=layout
            )
            for check in half.checks
        )

    by_name = {check.name: check for check in checks}
    bridge_edges = tuple(sorted(graph.edges_in(Component.BRIDGE), key=lambda item: item.id))
    subset = graph.active_subset_for(("X1",))
    combined = nx.Graph()
    for module in MODULES:
        combined.add_nodes_from((module, vertex_id) for vertex_id in subset.vertex_ids)
        for edge in graph.edges:
            if edge.id in subset.edge_ids:
                combined.add_edge(
                    (module, edge.endpoints[0]),
                    (module, edge.endpoints[1]),
                    edge_key=(module, edge.id),
                )

    for edge in bridge_edges:
        active_endpoints = [value for value in edge.endpoints if value in subset.vertex_ids]
        if len(active_endpoints) != 1:
            raise ValueError(f"bridge {edge.id} does not meet the left half exactly once")
        endpoint = active_endpoints[0]
        adapter_node = ("W", edge.id)
        combined.add_node(adapter_node)
        for module in MODULES:
            check_name = f"vertex:{module}:{endpoint}"
            old = by_name[check_name]
            ancilla = layout.vertex_ancillas[(module, endpoint)][0]
            by_name[check_name] = SyndromeCheck(
                old.name,
                old.terms
                + (CheckTerm(layout.edge_data[(module, edge.id)], "X", ancilla),),
                bell_pair=old.bell_pair,
            )
            combined.add_edge(
                (module, endpoint),
                adapter_node,
                edge_key=(module, edge.id),
            )
        pair = layout.adapter_vertex_ancillas[edge.id]
        by_name[f"vertex:W:{edge.id}"] = SyndromeCheck(
            f"vertex:W:{edge.id}",
            (
                CheckTerm(layout.edge_data[("A", edge.id)], "X", pair[0]),
                CheckTerm(layout.edge_data[("B", edge.id)], "X", pair[1]),
            ),
            bell_pair=pair,
        )

    cycle_edges: dict[str, tuple[tuple[str, str], ...]] = {}
    for cycle in sorted(graph.cycles_in(Component.UB), key=lambda item: item.id):
        if cycle.degree != 4:
            # Appendix A.4 footnote 14: the weight-three bridge check is not used.
            continue
        support = tuple(cycle.edge_ids)
        if len(support) != 4:
            raise ValueError(f"bridge cycle {cycle.id} is not weight four")
        pair = layout.adapter_cycle_ancillas[cycle.id]
        name = f"cycle:adapter:{cycle.id}"
        terms: list[CheckTerm] = []
        keys: list[tuple[str, str]] = []
        for side, module in enumerate(MODULES):
            for edge_id in support:
                key = (module, edge_id)
                keys.append(key)
                terms.append(CheckTerm(layout.edge_data[key], "Z", pair[side]))
        by_name[name] = SyndromeCheck(name, tuple(terms), bell_pair=pair)
        cycle_edges[name] = tuple(keys)

    # Half-LPU cycle supports are needed when the edge qubits are read out.
    for module in MODULES:
        for cycle in graph.cycles:
            if cycle.id not in subset.cycle_ids:
                continue
            name = f"cycle:{module}:{cycle.id}"
            cycle_edges[name] = tuple((module, edge_id) for edge_id in cycle.edge_ids)

    edge_to_checks: dict[tuple[str, str], tuple[int, ...]] = {}
    for module in MODULES:
        for edge_id, attached in half.edge_to_code_checks.items():
            global_attached = tuple(
                (0 if module == "A" else code.number_of_checks) + value
                for value in attached
            )
            edge_to_checks[(module, edge_id)] = global_attached
        for edge in bridge_edges:
            edge_to_checks[(module, edge.id)] = ()
        for key in layout.edge_data:
            if key[0] == module and key not in edge_to_checks:
                # Supplemental E_r qubits close the paper's weight-four U_B
                # checks but do not activate the right-half BB ports for X1.
                edge_to_checks[key] = ()

    result = IntermoduleCheckSystem(
        code=code,
        graph=graph,
        layout=layout,
        checks=tuple(by_name[name] for name in sorted(by_name)),
        edge_to_code_checks=MappingProxyType(edge_to_checks),
        cycle_edges=MappingProxyType(cycle_edges),
        combined_graph=combined,
    )
    result.validate()
    return result


def gross_intermodule_checks() -> IntermoduleCheckSystem:
    from .lpu_graph import GROSS_LPU

    return build_intermodule_check_system(
        GROSS_CODE, GROSS_LPU, gross_deformed_checks(("X1",))
    )


def two_gross_intermodule_checks() -> IntermoduleCheckSystem:
    from .lpu_graph import TWO_GROSS_LPU

    return build_intermodule_check_system(
        TWO_GROSS_CODE, TWO_GROSS_LPU, two_gross_deformed_checks(("X1",))
    )


@dataclass(frozen=True)
class IntermoduleMeasurementBoundary:
    code: BBCode
    base: ChoiBoundary
    joint_check_index: int
    original_check_count: int
    ancillary_check_indices: tuple[int, ...]
    module_b_logical_detector_policy: str

    @property
    def logical_observables(self) -> int:
        return 2 * (self.code.k - 1) + 1

    def append_preparation_to(self, circuit: stim.Circuit) -> None:
        self.base.append_preparation_to(circuit)

    def append_final_readout_to(
        self,
        circuit: stim.Circuit,
        *,
        last_original_check_records: Mapping[int, Sequence[int]] | None = None,
        logical_measurement_records: Sequence[int],
    ) -> None:
        """Append the noiseless destructive readout and closing detectors.

        ``last_original_check_records`` maps each of the ``2 *
        original_check_count`` physical BB check indices to the absolute
        measurement records that must be XORed against this boundary's own
        stabilizer reconstruction to keep the detector local -- see
        :func:`surgery_stim._correction_parity_edges` for the underlying
        GF(2) argument, which applies identically here.  It has no entry for
        ``ancillary_check_indices``: those track module B's other logical X
        operators staying fixed at +1, a boundary-only condition with no
        physical return-round measurement to close against, so they keep
        depending on ``check_relations`` alone.
        """

        if not logical_measurement_records:
            raise ValueError("joint logical measurement parity cannot be empty")
        before = circuit.num_measurements
        circuit += self.base.inverse_preparation
        circuit.append("M", range(self.base.total_qubits))
        after = circuit.num_measurements
        independent = len(self.base.independent_check_indices)

        def relation_targets(index: int) -> list[stim.GateTarget]:
            targets = [
                stim.target_rec(before + position - after)
                for position in self.base.check_relations[index]
            ]
            if last_original_check_records is not None and index in last_original_check_records:
                targets.extend(
                    stim.target_rec(record - after)
                    for record in last_original_check_records[index]
                )
            return targets

        for check_index in range(self.original_check_count):
            circuit.append(
                "DETECTOR", relation_targets(check_index), (check_index, 0, 2)
            )
        for check_index in self.ancillary_check_indices:
            circuit.append(
                "DETECTOR", relation_targets(check_index), (check_index, 0, 2)
            )
        circuit.append(
            "DETECTOR",
            relation_targets(self.joint_check_index)
            + [stim.target_rec(record - after) for record in logical_measurement_records],
            (self.joint_check_index, 0, 2),
        )
        circuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(record - after) for record in logical_measurement_records],
            0,
        )
        for offset in range(2 * (self.code.k - 1)):
            circuit.append(
                "OBSERVABLE_INCLUDE",
                [stim.target_rec(before + independent + offset - after)],
                1 + offset,
            )

    def metadata(self) -> dict[str, object]:
        return {
            "evidence_class": "deterministic-reconstruction",
            "paper_method": "Appendix A.7 measurement benchmark with K=23",
            "tracked_module": "A",
            "module_B_logical_boundary": "all logical X values fixed to +1",
            "module_B_logical_detector_policy": self.module_b_logical_detector_policy,
            "reference_qubits": self.code.k - 1,
            "logical_observables": self.logical_observables,
        }


def build_intermodule_boundary(
    code: BBCode,
    *,
    module_b_logical_detector_policy: str = "all",
) -> IntermoduleMeasurementBoundary:
    if module_b_logical_detector_policy not in {"all", "none"}:
        raise ValueError(
            "module_b_logical_detector_policy must be all or none"
        )
    width = 2 * code.n
    stabilizers_a = tuple(_pad_and_shift(value, offset=0, width=width) for value in code_stabilizers(code))
    stabilizers_b = tuple(_pad_and_shift(value, offset=code.n, width=width) for value in code_stabilizers(code))
    logical_x = code_logicals_x(code)
    logical_z = code_logicals_z(code)
    x1_a = _pad_and_shift(logical_x[0], offset=0, width=width)
    x1_b = _pad_and_shift(logical_x[0], offset=code.n, width=width)
    joint = x1_a * x1_b
    fixed_b = tuple(_pad_and_shift(value, offset=code.n, width=width) for value in logical_x)
    checks = stabilizers_a + stabilizers_b + (joint,) + fixed_b
    remaining_x = tuple(_pad_and_shift(value, offset=0, width=width) for value in logical_x[1:])
    remaining_z = tuple(_pad_and_shift(value, offset=0, width=width) for value in logical_z[1:])
    base = build_choi_boundary(
        data_qubits=width,
        checks=checks,
        logical_x=remaining_x,
        logical_z=remaining_z,
    )
    original = 2 * code.number_of_checks
    joint_index = original
    ancillary = (
        tuple(range(joint_index + 1, len(checks)))
        if module_b_logical_detector_policy == "all"
        else ()
    )
    return IntermoduleMeasurementBoundary(
        code,
        base,
        joint_index,
        original,
        ancillary,
        module_b_logical_detector_policy,
    )


@dataclass(frozen=True)
class ReturnedIntermoduleRecords:
    by_global_check: Mapping[int, int]


def _append_original_round(
    circuit: stim.Circuit,
    system: IntermoduleCheckSystem,
) -> ReturnedIntermoduleRecords:
    code = system.code
    x_range = range(code.cells)
    z_range = range(code.cells, code.number_of_checks)
    z_ancillas = [system.layout.bb_ancillas[(module, index)] for module in MODULES for index in z_range]
    x_ancillas = [system.layout.bb_ancillas[(module, index)] for module in MODULES for index in x_range]
    circuit.append("R", z_ancillas)
    circuit.append("H", z_ancillas)
    circuit.append("TICK")
    records: dict[int, int] = {}
    for layer_index, layer in enumerate(syndrome_layer_interactions(code), start=1):
        if layer_index == 1:
            circuit.append("R", x_ancillas)
            circuit.append("H", x_ancillas)
        for gate in ("CX", "CZ"):
            targets: list[int] = []
            for candidate, old_ancilla, old_data in layer:
                if candidate != gate:
                    continue
                check_index = old_ancilla - (code.n + code.k)
                for module in MODULES:
                    data_offset = 0 if module == "A" else code.n
                    targets.extend(
                        (system.layout.bb_ancillas[(module, check_index)], data_offset + old_data)
                    )
            if targets:
                circuit.append(gate, targets)
        circuit.append("TICK")
        if layer_index == 7:
            circuit.append("H", z_ancillas)
            before = circuit.num_measurements
            circuit.append("M", z_ancillas)
            for offset, (module, check_index) in enumerate(
                (module, index) for module in MODULES for index in z_range
            ):
                global_index = (0 if module == "A" else code.number_of_checks) + check_index
                records[global_index] = before + offset
    circuit.append("H", x_ancillas)
    before = circuit.num_measurements
    circuit.append("M", x_ancillas)
    for offset, (module, check_index) in enumerate(
        (module, index) for module in MODULES for index in x_range
    ):
        global_index = (0 if module == "A" else code.number_of_checks) + check_index
        records[global_index] = before + offset
    circuit.append("TICK")
    return ReturnedIntermoduleRecords(MappingProxyType(records))


def _append_detector(circuit: stim.Circuit, records: Sequence[int], coords: tuple[float, ...]) -> None:
    cursor = circuit.num_measurements
    circuit.append(
        "DETECTOR", [stim.target_rec(record - cursor) for record in records], coords
    )


def _correction_parity_edges(
    system: IntermoduleCheckSystem,
) -> Mapping[int, frozenset[tuple[str, str]]]:
    """For each global BB check (0..2*number_of_checks-1), the edge keys
    whose Step-4-style tracked correction parity flips that check's expected
    eigenvalue.  Mirrors :func:`_append_return_correction`'s traversal; see
    :func:`surgery_stim._correction_parity_edges` for the underlying GF(2)
    argument, which applies identically to this two-module construction.
    """

    code = system.code
    paths = nx.single_source_shortest_path(
        system.combined_graph, min(system.combined_graph.nodes, key=str)
    )
    checks = {check.name: check for check in system.checks}
    result: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for vertex, path in sorted(paths.items(), key=lambda item: str(item[0])):
        if vertex[0] not in MODULES:
            continue
        module, vertex_id = vertex
        check = checks[f"vertex:{module}:{vertex_id}"]
        code_terms = [term for term in check.terms if term.data < 2 * code.n]
        if not code_terms:
            continue
        path_edges = frozenset(
            system.combined_graph.edges[left, right]["edge_key"]
            for left, right in zip(path, path[1:])
        )
        if not path_edges:
            continue
        for term in code_terms:
            term_module = "A" if term.data < code.n else "B"
            local_data = term.data if term_module == "A" else term.data - code.n
            for local_check in code.data_check_supports[local_data]:
                check_type, _, _ = code.decode_check_index(local_check)
                if term.pauli == check_type:
                    continue
                global_check = (
                    0 if term_module == "A" else code.number_of_checks
                ) + local_check
                result[global_check] ^= path_edges
    return {index: frozenset(edges) for index, edges in result.items()}


def _append_return_correction(
    circuit: stim.Circuit,
    system: IntermoduleCheckSystem,
    edge_measurements: Mapping[tuple[str, str], int],
) -> None:
    paths = nx.single_source_shortest_path(system.combined_graph, min(system.combined_graph.nodes, key=str))
    checks = {check.name: check for check in system.checks}
    cursor = circuit.num_measurements
    for vertex, path in sorted(paths.items(), key=lambda item: str(item[0])):
        if vertex[0] not in MODULES:
            continue
        module, vertex_id = vertex
        check = checks[f"vertex:{module}:{vertex_id}"]
        code_terms = [term for term in check.terms if term.data < 2 * system.code.n]
        for left, right in zip(path, path[1:]):
            edge_key = system.combined_graph.edges[left, right]["edge_key"]
            control = stim.target_rec(edge_measurements[edge_key] - cursor)
            for term in code_terms:
                circuit.append("CX", [control, term.data])


@dataclass(frozen=True)
class IntermoduleExperiment:
    system: IntermoduleCheckSystem
    schedule: ScheduleResult
    cycles: int
    physical_error_rate: float
    ideal_body: stim.Circuit
    noisy_body: NoisyStimCircuit
    boundary: IntermoduleMeasurementBoundary
    boundary_tail: stim.Circuit
    noiseless_body_moments: tuple[int, ...]
    idle_eligible_qubits_by_moment: Mapping[int, tuple[int, ...]]
    noiseless_idle_body_moments: tuple[int, ...]
    circuit: stim.Circuit

    def validate_noiseless(self, shots: int = 4) -> None:
        dets, obs = self.circuit.without_noise().compile_detector_sampler(seed=0).sample(
            shots, separate_observables=True
        )
        if dets.any() or obs.any():
            raise ValueError(
                f"C circuit is nondeterministic: detectors={dets.sum()}, observables={obs.sum()}"
            )

    def metadata(self) -> dict[str, object]:
        return {
            "schema": "tour-de-gross-independent-C-stim-v1",
            "instruction": "C(X1 tensor X1)",
            "code": self.system.code.key,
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
                "both code-data blocks active at entry; edge/check/adapter "
                "ancillas active only from reset through destructive measurement"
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
            "qubits_including_references": self.circuit.num_qubits,
            "detectors": self.circuit.num_detectors,
            "logical_observables": self.circuit.num_observables,
        }


def build_intermodule_experiment(
    system: IntermoduleCheckSystem,
    *,
    cycles: int,
    physical_error_rate: float,
    schedule_time_limit_seconds: float = 60.0,
    schedule_method: str = "integer-programming",
    schedule_cycle_spacing: int | None = None,
    module_b_logical_detector_policy: str = "all",
    validate_noiseless: bool = True,
) -> IntermoduleExperiment:
    if cycles < 1:
        raise ValueError("cycles must be positive")
    if schedule_method == "integer-programming":
        schedule = solve_syndrome_schedule(
            system.checks,
            maximum_time=11,
            time_limit_seconds=schedule_time_limit_seconds,
        )
    elif schedule_method == "graph-coloring":
        schedule = solve_graph_coloring_schedule(
            system.checks,
            bb_data_qubits=range(2 * system.code.n),
            bb_ancillas=system.layout.bb_ancillas.values(),
            coefficient=12,
            time_limit_seconds=schedule_time_limit_seconds,
        )
    else:
        raise ValueError(
            "schedule_method must be integer-programming or graph-coloring"
        )
    if schedule_cycle_spacing is not None:
        if (
            isinstance(schedule_cycle_spacing, bool)
            or schedule_cycle_spacing < schedule.coefficient
        ):
            raise ValueError(
                "schedule_cycle_spacing must be an integer no smaller than "
                f"the solved lifetime coefficient ({schedule.coefficient})"
            )
        schedule = replace(
            schedule,
            status=(
                f"{schedule.status}; CYCLE_SPACING_OVERRIDE="
                f"{schedule_cycle_spacing}"
            ),
            coefficient=schedule_cycle_spacing,
        )
    body = stim.Circuit()
    deformed = append_deformed_cycles(body, system, schedule, cycles=cycles)
    last = deformed[-1]
    edge_measurements: dict[tuple[str, str], int] = {}
    for key in system.active_edge_keys:
        edge_measurements[key] = body.num_measurements
        body.append("M", [system.layout.edge_data[key]])
    body.append("TICK")
    final_stabilizer_start = body.num_ticks
    returned = _append_original_round(body, system)
    final_stabilizer_stop = body.num_ticks
    noiseless_body_moments = tuple(
        range(final_stabilizer_start, final_stabilizer_stop)
    )

    code = system.code
    for global_check in range(2 * code.number_of_checks):
        module = "A" if global_check < code.number_of_checks else "B"
        local = global_check % code.number_of_checks
        check_type, i, j = code.decode_check_index(local)
        name = f"bb:{module}:{check_type}:{i}:{j}"
        records = list(last.by_name[name])
        records.append(returned.by_global_check[global_check])
        records.extend(
            edge_measurements[key]
            for key, attached in system.edge_to_code_checks.items()
            if global_check in attached
        )
        _append_detector(body, records, (global_check, cycles, 1))
    for offset, (name, keys) in enumerate(sorted(system.cycle_edges.items())):
        records = list(last.by_name[name])
        records.extend(edge_measurements[key] for key in keys)
        _append_detector(
            body,
            records,
            (2 * code.number_of_checks + offset, cycles, 1),
        )

    _append_return_correction(body, system, edge_measurements)
    idle_eligible_qubits_by_moment = active_lifetime_idle_eligibility(
        body,
        physical_qubits=system.physical_qubits,
        initially_active_qubits=range(2 * code.n),
    )
    noiseless_idle_body_moments = (
        (0, final_stabilizer_start - 1)
        if final_stabilizer_start > 1
        else (0,)
    )
    noisy = inject_stim_noise(
        body,
        physical_error_rate,
        idle_qubits=system.physical_qubits,
        idle_eligible_qubits_by_moment=idle_eligible_qubits_by_moment,
        noiseless_idle_moments=noiseless_idle_body_moments,
        noiseless_moments=noiseless_body_moments,
    )
    boundary = build_intermodule_boundary(
        code,
        module_b_logical_detector_policy=module_b_logical_detector_policy,
    )
    logical_records = tuple(
        record
        for name, records in sorted(last.by_name.items())
        if name.startswith("vertex:")
        for record in records
    )
    # Preserve the boundary readout as its own component.  Instruction-count
    # slicing of the full circuit is unsafe because Stim merges adjacent gates
    # across circuit-concatenation boundaries.
    tail_builder = stim.Circuit()
    tail_builder.append("MPAD", [0] * body.num_measurements)
    tail_start = len(tail_builder)
    # See `surgery_stim.build_measurement_experiment` for why the boundary
    # detector needs both the pre-correction `returned` record and the
    # Step-4 correction's own edge-record parity to close locally.
    correction_parity_edges = _correction_parity_edges(system)
    closing_records = {
        global_check: (
            returned.by_global_check[global_check],
            *(
                edge_measurements[edge_key]
                for edge_key in sorted(
                    correction_parity_edges.get(global_check, ()), key=str
                )
            ),
        )
        for global_check in range(2 * code.number_of_checks)
    }
    boundary.append_final_readout_to(
        tail_builder,
        last_original_check_records=closing_records,
        logical_measurement_records=logical_records,
    )
    boundary_tail = tail_builder[tail_start:]
    circuit = stim.Circuit()
    boundary.append_preparation_to(circuit)
    circuit += noisy.circuit
    circuit += boundary_tail
    result = IntermoduleExperiment(
        system=system,
        schedule=schedule,
        cycles=cycles,
        physical_error_rate=physical_error_rate,
        ideal_body=body,
        noisy_body=noisy,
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


def build_gross_xx_experiment(
    *,
    physical_error_rate: float = 0.0,
    cycles: int = 10,
    schedule_method: str = "integer-programming",
    schedule_cycle_spacing: int | None = None,
    module_b_logical_detector_policy: str = "all",
    validate_noiseless: bool = True,
) -> IntermoduleExperiment:
    return build_intermodule_experiment(
        gross_intermodule_checks(),
        cycles=cycles,
        physical_error_rate=physical_error_rate,
        schedule_method=schedule_method,
        schedule_cycle_spacing=schedule_cycle_spacing,
        module_b_logical_detector_policy=module_b_logical_detector_policy,
        validate_noiseless=validate_noiseless,
    )


def build_two_gross_xx_experiment(
    *,
    physical_error_rate: float = 0.0,
    cycles: int = 18,
    schedule_method: str = "integer-programming",
    schedule_cycle_spacing: int | None = None,
    module_b_logical_detector_policy: str = "all",
    validate_noiseless: bool = True,
) -> IntermoduleExperiment:
    return build_intermodule_experiment(
        two_gross_intermodule_checks(),
        cycles=cycles,
        physical_error_rate=physical_error_rate,
        schedule_method=schedule_method,
        schedule_cycle_spacing=schedule_cycle_spacing,
        module_b_logical_detector_policy=module_b_logical_detector_policy,
        validate_noiseless=validate_noiseless,
    )


__all__ = [
    "IntermoduleCheckSystem",
    "IntermoduleExperiment",
    "IntermoduleLayout",
    "IntermoduleMeasurementBoundary",
    "build_gross_xx_experiment",
    "build_intermodule_boundary",
    "build_intermodule_check_system",
    "build_intermodule_experiment",
    "build_two_gross_xx_experiment",
    "gross_intermodule_checks",
    "two_gross_intermodule_checks",
]
