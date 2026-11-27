"""Resolve paper LPU graphs into commuting deformed-code checks.

Appendix A.4 does not print fifteen separate port tables.  The active ports
are nevertheless determined for a requested product of the four named pivot
logicals: a vertex uses the matching logical-support data port, and an
internal edge uses the opposite-type BB check port paired with that logical.
This module performs that deterministic resolution and validates the complete
deformed stabilizer set before any Stim circuit is emitted.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from .bb_code import BBCode, GROSS_CODE, TWO_GROSS_CODE
from .bb_stim import check_ancilla, syndrome_layer_interactions
from .lpu_graph import (
    CheckType,
    Component,
    GROSS_LPU,
    GrossLpuGraph,
    LpuEdge,
    QubitLabel,
    TWO_GROSS_LPU,
)
from .schedule import CheckTerm, SyndromeCheck, validate_commuting_checks


_GENERATOR_COMPONENT = {
    "X1": Component.EL,
    "Z7": Component.EL,
    "X7": Component.ER,
    "Z1": Component.ER,
}
_GENERATOR_PORT_TYPE = {
    "X1": CheckType.Z,
    "Z7": CheckType.X,
    "X7": CheckType.Z,
    "Z1": CheckType.X,
}
_GENERATOR_PAULI = {"X1": "X", "Z7": "Z", "X7": "X", "Z1": "Z"}


def _multiply_pauli(left: str, right: str) -> str:
    if left == "I":
        return right
    if right == "I":
        return left
    if left == right:
        return "I"
    return "Y" if {left, right} == {"X", "Z"} else (
        "Z" if {left, right} == {"X", "Y"} else "X"
    )


def _data_index(code: BBCode, label: QubitLabel) -> int:
    return code.data_index(
        label.role.value, label.monomial.x, label.monomial.y
    )


@dataclass(frozen=True)
class LpuQubitLayout:
    edge_data: Mapping[str, int]
    vertex_ancillas: Mapping[str, tuple[int, ...]]
    cycle_ancilla: Mapping[str, int]
    first_lpu_qubit: int
    stop_lpu_qubit: int

    @property
    def lpu_qubits(self) -> int:
        return self.stop_lpu_qubit - self.first_lpu_qubit


def allocate_lpu_qubits(code: BBCode, graph: GrossLpuGraph) -> LpuQubitLayout:
    """Assign stable physical ids to every fixed-connectivity LPU qubit."""

    cursor = code.n + code.k + code.number_of_checks
    first = cursor
    edge_data: dict[str, int] = {}
    for edge in graph.edges:
        edge_data[edge.id] = cursor
        cursor += 1
    vertex_ancillas: dict[str, tuple[int, ...]] = {}
    for vertex in graph.vertices.values():
        width = 2 if vertex.is_bell_check else 1
        vertex_ancillas[vertex.id] = tuple(range(cursor, cursor + width))
        cursor += width
    cycle_ancilla: dict[str, int] = {}
    for cycle in graph.cycles:
        cycle_ancilla[cycle.id] = cursor
        cursor += 1
    layout = LpuQubitLayout(
        edge_data=MappingProxyType(edge_data),
        vertex_ancillas=MappingProxyType(vertex_ancillas),
        cycle_ancilla=MappingProxyType(cycle_ancilla),
        first_lpu_qubit=first,
        stop_lpu_qubit=cursor,
    )
    if layout.lpu_qubits != graph.lpu_qubit_count:
        raise AssertionError("LPU layout does not match the paper qubit census")
    return layout


def _fixed_bb_times(code: BBCode) -> Mapping[tuple[int, int], int]:
    result: dict[tuple[int, int], int] = {}
    for time, layer in enumerate(syndrome_layer_interactions(code), start=1):
        for _gate, ancilla, data in layer:
            result[(ancilla, data)] = time
    return MappingProxyType(result)


def _selected_vertex_terms(
    code: BBCode,
    graph: GrossLpuGraph,
    vertex_id: str,
    selected: frozenset[str],
) -> Mapping[int, str]:
    vertex = graph.vertices[vertex_id]
    terms: dict[int, str] = {}
    for generator in selected:
        matches = set(vertex.code_data_ports) & set(
            graph.logical_supports[generator]
        )
        if len(matches) > 1:
            raise ValueError(
                f"vertex {vertex_id} has multiple ports for {generator}"
            )
        for label in matches:
            data = _data_index(code, label)
            terms[data] = _multiply_pauli(
                terms.get(data, "I"), _GENERATOR_PAULI[generator]
            )
    return MappingProxyType(
        {data: pauli for data, pauli in terms.items() if pauli != "I"}
    )


def _selected_edge_ports(
    edge: LpuEdge, selected: frozenset[str]
) -> tuple[tuple[CheckType, int, int], ...]:
    """Return selected port type and monomial coordinates for one edge."""

    # The explicitly added Two-gross expansion edges and all bridge edges
    # exist only inside the auxiliary graph and have no BB-check port.
    if not edge.code_check_ports:
        return ()
    result: list[tuple[CheckType, int, int]] = []
    for generator in selected:
        if edge.component is not _GENERATOR_COMPONENT[generator]:
            continue
        required = _GENERATOR_PORT_TYPE[generator]
        matches = [port for port in edge.code_check_ports if port.check_type is required]
        if len(matches) != 1:
            raise ValueError(
                f"edge {edge.id} does not uniquely resolve {generator} port"
            )
        port = matches[0]
        result.append((port.check_type, port.monomial.x, port.monomial.y))
    return tuple(result)


def _bell_half_for_data(
    code: BBCode,
    graph: GrossLpuGraph,
    vertex_id: str,
    data: int,
) -> int:
    vertex = graph.vertices[vertex_id]
    block, i, j = code.decode_data_index(data)
    for half, alias in enumerate(vertex.aliases):
        candidates = {alias, alias.dual()}
        if any(
            label.role.value == block
            and label.monomial.x == i
            and label.monomial.y == j
            for label in candidates
        ):
            return half
    raise ValueError(f"cannot assign Bell vertex data port {data}")


@dataclass(frozen=True)
class DeformedCheckSystem:
    code: BBCode
    graph: GrossLpuGraph
    generators: frozenset[str]
    active_subset_key: str
    layout: LpuQubitLayout
    checks: tuple[SyndromeCheck, ...]
    edge_to_code_checks: Mapping[str, tuple[int, ...]]

    @property
    def active_edge_ids(self) -> frozenset[str]:
        return self.graph.active_subset_for(self.generators).edge_ids

    @property
    def active_edge_data_qubits(self) -> tuple[int, ...]:
        return tuple(
            self.layout.edge_data[edge_id] for edge_id in sorted(self.active_edge_ids)
        )

    @property
    def active_lpu_check_count(self) -> int:
        return len(self.checks) - self.code.number_of_checks

    def metadata(self) -> dict[str, object]:
        return {
            "evidence_class": "deterministic-port-resolution",
            "paper_method": "Appendix A.3-A.5 gauging measurement",
            "code": self.code.key,
            "generators": sorted(self.generators),
            "active_subset": self.active_subset_key,
            "active_edges": len(self.active_edge_ids),
            "active_lpu_checks": self.active_lpu_check_count,
            "fixed_lpu_qubits": self.layout.lpu_qubits,
            "port_rule": (
                "vertex intersection with named logical support; internal edge "
                "opposite-type BB port"
            ),
        }

    def validate(self) -> None:
        validate_commuting_checks(self.checks)
        names = {check.name for check in self.checks}
        if len(names) != len(self.checks):
            raise ValueError("deformed check names are not unique")
        if len(self.checks) != (
            self.code.number_of_checks + self.active_lpu_check_count
        ):
            raise AssertionError("deformed check accounting failed")


def build_deformed_check_system(
    code: BBCode,
    graph: GrossLpuGraph,
    generators: Iterable[str],
) -> DeformedCheckSystem:
    selected = frozenset(generators)
    subset = graph.active_subset_for(selected)
    layout = allocate_lpu_qubits(code, graph)
    fixed_times = _fixed_bb_times(code)

    edge_by_id = {edge.id: edge for edge in graph.edges}
    code_extensions: dict[int, list[int]] = defaultdict(list)
    edge_to_code_checks: dict[str, tuple[int, ...]] = {}
    for edge_id in sorted(subset.edge_ids):
        edge = edge_by_id[edge_id]
        checks_for_edge: list[int] = []
        for check_type, i, j in _selected_edge_ports(edge, selected):
            check_index = code.check_index(check_type.value, i, j)
            code_extensions[check_index].append(layout.edge_data[edge_id])
            checks_for_edge.append(check_index)
        edge_to_code_checks[edge_id] = tuple(sorted(checks_for_edge))

    checks: list[SyndromeCheck] = []
    for check_index in range(code.number_of_checks):
        check_type, i, j = code.decode_check_index(check_index)
        ancilla = check_ancilla(code, check_index)
        pauli = check_type
        terms = [
            CheckTerm(
                data=data,
                pauli=pauli,
                ancilla=ancilla,
                fixed_time=fixed_times[(ancilla, data)],
            )
            for data in code.check_support(check_type, i, j)
        ]
        terms.extend(
            CheckTerm(data=edge_data, pauli="Z", ancilla=ancilla)
            for edge_data in sorted(code_extensions.get(check_index, ()))
        )
        checks.append(SyndromeCheck(f"bb:{check_type}:{i}:{j}", tuple(terms)))

    incidence: dict[str, list[tuple[str, QubitLabel]]] = defaultdict(list)
    for edge_id in sorted(subset.edge_ids):
        edge = edge_by_id[edge_id]
        for endpoint, label in zip(edge.endpoints, edge.endpoint_labels):
            incidence[endpoint].append((edge_id, label))

    for vertex_id in sorted(subset.vertex_ids):
        vertex = graph.vertices[vertex_id]
        ancillas = layout.vertex_ancillas[vertex_id]
        terms: list[CheckTerm] = []
        for edge_id, endpoint_label in sorted(incidence[vertex_id]):
            if len(ancillas) == 1:
                ancilla = ancillas[0]
            else:
                try:
                    half = vertex.aliases.index(endpoint_label)
                except ValueError as exc:
                    raise ValueError(
                        f"Bell incidence label missing from {vertex_id} aliases"
                    ) from exc
                ancilla = ancillas[half]
            terms.append(
                CheckTerm(layout.edge_data[edge_id], "X", ancilla)
            )
        for data, pauli in sorted(
            _selected_vertex_terms(code, graph, vertex_id, selected).items()
        ):
            ancilla = (
                ancillas[0]
                if len(ancillas) == 1
                else ancillas[
                    _bell_half_for_data(code, graph, vertex_id, data)
                ]
            )
            terms.append(CheckTerm(data, pauli, ancilla))
        checks.append(
            SyndromeCheck(
                f"vertex:{vertex_id}",
                tuple(terms),
                bell_pair=ancillas if len(ancillas) == 2 else None,
            )
        )

    cycle_by_id = {cycle.id: cycle for cycle in graph.cycles}
    for cycle_id in sorted(subset.cycle_ids):
        cycle = cycle_by_id[cycle_id]
        ancilla = layout.cycle_ancilla[cycle_id]
        checks.append(
            SyndromeCheck(
                f"cycle:{cycle_id}",
                tuple(
                    CheckTerm(layout.edge_data[edge_id], "Z", ancilla)
                    for edge_id in cycle.edge_ids
                ),
            )
        )

    result = DeformedCheckSystem(
        code=code,
        graph=graph,
        generators=selected,
        active_subset_key=subset.key,
        layout=layout,
        checks=tuple(checks),
        edge_to_code_checks=MappingProxyType(edge_to_code_checks),
    )
    result.validate()
    return result


def gross_deformed_checks(generators: Iterable[str]) -> DeformedCheckSystem:
    return build_deformed_check_system(GROSS_CODE, GROSS_LPU, generators)


def two_gross_deformed_checks(generators: Iterable[str]) -> DeformedCheckSystem:
    return build_deformed_check_system(TWO_GROSS_CODE, TWO_GROSS_LPU, generators)


__all__ = [
    "DeformedCheckSystem",
    "LpuQubitLayout",
    "allocate_lpu_qubits",
    "build_deformed_check_system",
    "gross_deformed_checks",
    "two_gross_deformed_checks",
]
