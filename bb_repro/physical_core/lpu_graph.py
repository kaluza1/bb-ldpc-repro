"""Machine-readable reconstruction of the Gross logical processing unit.

This module implements only information that can be traced to the pinned
``Tour de gross`` v1 paper.  In particular:

* the Gross logical supports come from Appendix A.1, Eq. (32);
* the auxiliary graph construction and retained cycle checks come from
  Appendix A.3, Eqs. (37)--(40);
* the half/full activation rule comes from Appendix A.4; and
* physical degree/count checks come from Figure 5.

The paper does not enumerate the operator-dependent subset of LPU-to-code
ports that is switched on for each of the fifteen measurements.  That field is
therefore deliberately left unresolved instead of being guessed here.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from types import MappingProxyType
from typing import Iterable, Mapping


GROSS_ELL = 12
GROSS_M = 6
GROSS_DISTANCE = 12
TWO_GROSS_ELL = 12
TWO_GROSS_M = 12
TWO_GROSS_DISTANCE = 18


class QubitRole(str, Enum):
    """The two data-qubit roles in a BB-code unit cell."""

    LEFT = "L"
    RIGHT = "R"


class CheckType(str, Enum):
    X = "X"
    Z = "Z"


class Component(str, Enum):
    """Figure 5 component labels, plus the separately counted Bell check."""

    VL = "Vl"
    EL = "El"
    UL = "Ul"
    BRIDGE = "B"
    UB = "UB"
    UR = "Ur"
    ER = "Er"
    VR = "Vr"
    V_BELL = "vBell"


class EvidenceClass(str, Enum):
    PAPER_SPECIFIED = "paper-specified"
    DETERMINISTIC_RECONSTRUCTION = "deterministic-reconstruction"
    UNRESOLVED = "unresolved-paper-detail"


@dataclass(frozen=True)
class Provenance:
    evidence: EvidenceClass
    citation: str
    detail: str


@dataclass(frozen=True)
class SpecificationGap:
    key: str
    citation: str
    missing_detail: str
    handling: str


@dataclass(frozen=True, order=True)
class Monomial:
    """A normalized monomial ``x**x y**y`` on a finite torus."""

    x: int
    y: int
    ell: int = GROSS_ELL
    m: int = GROSS_M

    def __post_init__(self) -> None:
        if self.ell <= 0 or self.m <= 0:
            raise ValueError("torus dimensions must be positive")
        object.__setattr__(self, "x", self.x % self.ell)
        object.__setattr__(self, "y", self.y % self.m)

    def __mul__(self, other: Monomial) -> Monomial:
        if (self.ell, self.m) != (other.ell, other.m):
            raise ValueError("cannot multiply monomials from different tori")
        return Monomial(self.x + other.x, self.y + other.y, self.ell, self.m)

    def transpose(self) -> Monomial:
        """Return the paper's monomial transpose, ``x^-i y^-j``."""

        return Monomial(-self.x, -self.y, self.ell, self.m)

    def compact(self) -> str:
        return f"x{self.x}y{self.y}"


@dataclass(frozen=True)
class QubitLabel:
    monomial: Monomial
    role: QubitRole

    def dual(self, shift: Monomial | None = None) -> QubitLabel:
        """Apply ``gamma -> mu gamma^T`` and exchange L/R roles."""

        shift = shift or Monomial(1, 1, self.monomial.ell, self.monomial.m)
        role = QubitRole.RIGHT if self.role is QubitRole.LEFT else QubitRole.LEFT
        return QubitLabel(shift * self.monomial.transpose(), role)

    def compact(self) -> str:
        return f"{self.monomial.compact()}{self.role.value}"


@dataclass(frozen=True)
class CodeCheckPort:
    check_type: CheckType
    monomial: Monomial


@dataclass(frozen=True)
class LpuVertex:
    id: str
    component: Component
    aliases: tuple[QubitLabel, ...]
    code_data_ports: tuple[QubitLabel, ...]
    provenance: Provenance

    @property
    def is_bell_check(self) -> bool:
        return self.component is Component.V_BELL


@dataclass(frozen=True)
class LpuEdge:
    """An LPU edge qubit and its graph/code incidences."""

    id: str
    component: Component
    endpoints: tuple[str, str]
    endpoint_labels: tuple[QubitLabel, QubitLabel]
    code_check_ports: tuple[CodeCheckPort, ...]
    provenance: Provenance


@dataclass(frozen=True)
class LpuCycle:
    """One retained cycle check from the paper's reduced cycle set."""

    id: str
    component: Component
    vertices: tuple[str, ...]
    edge_ids: tuple[str, ...]
    paper_walk: tuple[QubitLabel, ...]
    provenance: Provenance

    @property
    def degree(self) -> int:
        return len(self.edge_ids)


@dataclass(frozen=True)
class ActiveSubset:
    """Component-level activation for one of the three A.4 LPU modes.

    ``active_code_ports`` is intentionally ``None``.  Appendix A.4 requires an
    appropriate operator-dependent subset, but does not list that subset for
    every operator.  A later circuit layer must resolve it and record its own
    provenance before emitting a physical circuit.
    """

    key: str
    vertex_ids: frozenset[str]
    edge_ids: frozenset[str]
    cycle_ids: frozenset[str]
    active_code_ports: None
    provenance: Provenance


_PROV_LOGICAL = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.1, Eq. (32)",
    "Gross p, q, r, s logical-support polynomials and mu=nu=xy.",
)
_PROV_VERTEX = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, pp. 48-49",
    "One auxiliary vertex per X-logical support qubit; x^4R and x^9yL are identified.",
)
_PROV_INTERNAL_EDGE = Provenance(
    EvidenceClass.DETERMINISTIC_RECONSTRUCTION,
    "Appendix A.1 and Appendix A.3, p. 48",
    "The paper defines an edge for each pair of support qubits sharing a Z check; pairs are derived exactly from the BB adjacency rule.",
)
_PROV_BRIDGE_EDGE = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, Eq. (39)",
    "The eleven Gross bridge-edge endpoint pairs are explicitly drawn.",
)
_PROV_UL = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, Eq. (37)",
    "Five retained left cycle checks after original-code check redundancies.",
)
_PROV_UR = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, Eq. (38)",
    "Three retained right cycle checks after original-code check redundancies.",
)
_PROV_UB = Provenance(
    EvidenceClass.DETERMINISTIC_RECONSTRUCTION,
    "Appendix A.3, Eqs. (39)-(40)",
    "Ten square cycles from consecutive bridge pairs plus the explicitly stated closing triangle; orientation and IDs are canonical serialization choices.",
)
_PROV_ACTIVE = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.4, pp. 51-52",
    "Half-LPU l, half-LPU r, and entire-LPU component activation rule.",
)
_PROV_TWO_LOGICAL = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.1, Eq. (33)",
    "Two-gross p, q, r, s logical-support polynomials and mu=nu=xy.",
)
_PROV_TWO_VERTEX = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, pp. 49-51",
    "One auxiliary vertex per X-logical support qubit; x^3y^2R and x^10y^11L are identified.",
)
_PROV_TWO_NATURAL_EDGE = Provenance(
    EvidenceClass.DETERMINISTIC_RECONSTRUCTION,
    "Appendix A.1, Eq. (33), and Appendix A.3, p. 50",
    "The thirty natural edges are the support-qubit pairs sharing a Z check, derived exactly from BB adjacency.",
)
_PROV_TWO_EXPANSION_EDGE = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, Eqs. (41) and (53)",
    "The two additional expansion edges in each half-LPU are explicitly listed.",
)
_PROV_TWO_UL = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, Eqs. (42)-(52)",
    "Eleven retained left cycle checks for two-gross.",
)
_PROV_TWO_UR = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, Eqs. (54)-(62)",
    "Nine retained right cycle checks for two-gross.",
)
_PROV_TWO_BRIDGE_EDGE = Provenance(
    EvidenceClass.PAPER_SPECIFIED,
    "Appendix A.3, Eq. (63)",
    "The seventeen two-gross bridge-edge endpoint pairs are explicitly drawn.",
)
_PROV_TWO_UB = Provenance(
    EvidenceClass.DETERMINISTIC_RECONSTRUCTION,
    "Appendix A.3, Eqs. (63)-(64)",
    "Sixteen square cycles from consecutive bridge pairs plus the stated closing triangle; orientation and IDs are serialization choices.",
)


OPEN_SPECIFICATIONS = (
    SpecificationGap(
        key="operator_dependent_code_ports",
        citation="Appendix A.4, p. 52",
        missing_detail=(
            "The paper says to use the appropriate subset of vertex-to-code and "
            "edge-to-code connections, but does not enumerate it for all fifteen measurements."
        ),
        handling="ActiveSubset.active_code_ports remains None; no port is fabricated.",
    ),
)


PAPER_GROSS_DEGREE_CENSUS: Mapping[Component, Mapping[int, int]] = MappingProxyType(
    {
        Component.VL: MappingProxyType({6: 11}),
        Component.EL: MappingProxyType({4: 1, 5: 2, 6: 13, 7: 2}),
        Component.UL: MappingProxyType({4: 2, 5: 3}),
        Component.BRIDGE: MappingProxyType({3: 1, 4: 10}),
        Component.UB: MappingProxyType({3: 1, 4: 10}),
        Component.UR: MappingProxyType({4: 2, 5: 1}),
        Component.ER: MappingProxyType({4: 2, 5: 8, 6: 8}),
        Component.VR: MappingProxyType({6: 11}),
    }
)


PAPER_TWO_GROSS_DEGREE_CENSUS: Mapping[Component, Mapping[int, int]] = (
    MappingProxyType(
        {
            Component.VL: MappingProxyType({5: 2, 6: 13, 7: 4}),
            Component.EL: MappingProxyType({3: 1, 4: 1, 5: 8, 6: 12, 7: 10}),
            Component.UL: MappingProxyType({3: 4, 5: 6, 6: 1}),
            Component.BRIDGE: MappingProxyType({3: 1, 4: 16}),
            Component.UB: MappingProxyType({3: 1, 4: 16}),
            Component.UR: MappingProxyType({3: 5, 4: 1, 5: 1, 6: 2}),
            Component.ER: MappingProxyType({4: 4, 5: 11, 6: 13, 7: 4}),
            Component.VR: MappingProxyType({5: 2, 6: 13, 7: 4}),
        }
    )
)


GENERATOR_ORDER = ("X1", "Z7", "X7", "Z1")
LEFT_GENERATORS = frozenset(("X1", "Z7"))
RIGHT_GENERATORS = frozenset(("X7", "Z1"))


def _m(x: int = 0, y: int = 0) -> Monomial:
    return Monomial(x, y, GROSS_ELL, GROSS_M)


def _q(x: int, y: int, role: QubitRole) -> QubitLabel:
    return QubitLabel(_m(x, y), role)


def _tm(x: int = 0, y: int = 0) -> Monomial:
    return Monomial(x, y, TWO_GROSS_ELL, TWO_GROSS_M)


def _tq(x: int, y: int, role: QubitRole) -> QubitLabel:
    return QubitLabel(_tm(x, y), role)


def _label_sort_key(label: QubitLabel) -> tuple[str, int, int]:
    return (label.role.value, label.monomial.x, label.monomial.y)


def _vertex_id(label: QubitLabel, component: Component) -> str:
    return f"{component.value}:{label.compact()}"


def _support(terms: Iterable[tuple[int, int]], role: QubitRole) -> frozenset[QubitLabel]:
    return frozenset(_q(x, y, role) for x, y in terms)


# Eq. (32), written term-by-term to retain a direct paper audit trail.
_P = ((4, 0), (5, 0), (6, 1), (4, 2), (5, 4), (6, 5))
_Q = ((3, 0), (4, 0), (3, 1), (3, 2), (4, 2), (3, 5))
_R = ((0, 0), (8, 0), (1, 1), (9, 1), (3, 4), (11, 4))
_S = ((1, 0), (9, 0), (4, 4), (8, 4), (0, 5), (8, 5))

# Eq. (33), again retained term-by-term instead of inferred from a figure.
_TWO_P = (
    (2, 0),
    (2, 2),
    (8, 2),
    (9, 2),
    (3, 3),
    (4, 3),
    (7, 4),
    (8, 6),
    (6, 7),
    (7, 11),
)
_TWO_Q = (
    (3, 2),
    (5, 3),
    (7, 3),
    (11, 3),
    (8, 4),
    (8, 5),
    (6, 7),
    (4, 8),
    (1, 9),
    (1, 10),
)
_TWO_R = (
    (4, 2),
    (11, 2),
    (0, 5),
    (1, 5),
    (5, 5),
    (6, 5),
    (1, 8),
    (8, 8),
    (2, 11),
    (10, 11),
)
_TWO_S = (
    (2, 6),
    (11, 6),
    (2, 9),
    (11, 9),
    (2, 10),
    (11, 10),
    (8, 7),
    (11, 7),
    (5, 8),
    (11, 8),
)


def gross_logical_supports() -> Mapping[str, frozenset[QubitLabel]]:
    """Return the four pivot logical supports fixed by Eq. (32)."""

    x1 = _support(_P, QubitRole.LEFT) | _support(_Q, QubitRole.RIGHT)
    x7 = _support(_R, QubitRole.LEFT) | _support(_S, QubitRole.RIGHT)
    z7 = frozenset(label.dual(_m(1, 1)) for label in x1)
    z1 = frozenset(label.dual(_m(1, 1)) for label in x7)
    return MappingProxyType({"X1": x1, "Z7": z7, "X7": x7, "Z1": z1})


def two_gross_logical_supports() -> Mapping[str, frozenset[QubitLabel]]:
    """Return the four two-gross pivot logical supports fixed by Eq. (33)."""

    x1 = frozenset(_tq(x, y, QubitRole.LEFT) for x, y in _TWO_P) | frozenset(
        _tq(x, y, QubitRole.RIGHT) for x, y in _TWO_Q
    )
    x7 = frozenset(_tq(x, y, QubitRole.LEFT) for x, y in _TWO_R) | frozenset(
        _tq(x, y, QubitRole.RIGHT) for x, y in _TWO_S
    )
    z7 = frozenset(label.dual(_tm(1, 1)) for label in x1)
    z1 = frozenset(label.dual(_tm(1, 1)) for label in x7)
    return MappingProxyType({"X1": x1, "Z7": z7, "X7": x7, "Z1": z1})


def _adjacent_z_checks(label: QubitLabel) -> frozenset[Monomial]:
    # A Z check c supports L qubits c B^T and R qubits c A^T.  Therefore
    # the checks incident on a data qubit are q B (L) or q A (R).
    shifts = (
        ((0, 0), (1, 0), (-1, -3))
        if label.role is QubitRole.LEFT
        else ((0, 0), (0, 1), (3, -1))
    )
    return frozenset(
        label.monomial
        * Monomial(dx, dy, label.monomial.ell, label.monomial.m)
        for dx, dy in shifts
    )


def _adjacent_x_checks(label: QubitLabel) -> frozenset[Monomial]:
    # An X check c supports L qubits c A and R qubits c B.  Incident check
    # labels are consequently q A^T (L) or q B^T (R).
    shifts = (
        ((0, 0), (0, -1), (-3, 1))
        if label.role is QubitRole.LEFT
        else ((0, 0), (-1, 0), (1, 3))
    )
    return frozenset(
        label.monomial
        * Monomial(dx, dy, label.monomial.ell, label.monomial.m)
        for dx, dy in shifts
    )


@dataclass(frozen=True)
class GrossLpuGraph:
    vertices: Mapping[str, LpuVertex]
    edges: tuple[LpuEdge, ...]
    cycles: tuple[LpuCycle, ...]
    logical_supports: Mapping[str, frozenset[QubitLabel]]
    logical_support_provenance: Provenance
    active_subsets: Mapping[str, ActiveSubset]
    open_specifications: tuple[SpecificationGap, ...]

    def vertices_in(self, component: Component) -> tuple[LpuVertex, ...]:
        return tuple(v for v in self.vertices.values() if v.component is component)

    def edges_in(self, component: Component) -> tuple[LpuEdge, ...]:
        return tuple(e for e in self.edges if e.component is component)

    def cycles_in(self, component: Component) -> tuple[LpuCycle, ...]:
        return tuple(c for c in self.cycles if c.component is component)

    def component_physical_counts(self) -> Mapping[Component, int]:
        """Return physical ancilla counts, counting vBell as two qubits."""

        return MappingProxyType(
            {
                Component.VL: len(self.vertices_in(Component.VL)),
                Component.EL: len(self.edges_in(Component.EL)),
                Component.UL: len(self.cycles_in(Component.UL)),
                Component.BRIDGE: len(self.edges_in(Component.BRIDGE)),
                Component.UB: len(self.cycles_in(Component.UB)),
                Component.UR: len(self.cycles_in(Component.UR)),
                Component.ER: len(self.edges_in(Component.ER)),
                Component.VR: len(self.vertices_in(Component.VR)),
                Component.V_BELL: 2,
            }
        )

    @property
    def lpu_qubit_count(self) -> int:
        return sum(self.component_physical_counts().values())

    @property
    def bridge_size(self) -> int:
        return len(self.edges_in(Component.BRIDGE))

    @property
    def code_code_adapter_check_count(self) -> int:
        # Section 2.4: a = 2 |B| = 2(d-1).
        return 2 * self.bridge_size

    @property
    def abstract_cycle_rank(self) -> int:
        """Cycle rank of G, before the six original-code redundancies."""

        return len(self.edges) - len(self.vertices) + 1

    def physical_degree_census(self) -> Mapping[Component, Mapping[int, int]]:
        """Recompute the Figure 5 Gross degree census from incidences."""

        vertex_edge_incidence: Counter[str] = Counter()
        for edge in self.edges:
            vertex_edge_incidence.update(edge.endpoints)

        edge_cycle_incidence: Counter[str] = Counter()
        for cycle in self.cycles:
            edge_cycle_incidence.update(cycle.edge_ids)

        census: dict[Component, Counter[int]] = {
            component: Counter() for component in PAPER_GROSS_DEGREE_CENSUS
        }
        for component in (Component.VL, Component.VR):
            for vertex in self.vertices_in(component):
                degree = vertex_edge_incidence[vertex.id] + len(vertex.code_data_ports)
                census[component][degree] += 1

        for component in (Component.EL, Component.ER, Component.BRIDGE):
            for edge in self.edges_in(component):
                degree = 2 + len(edge.code_check_ports) + edge_cycle_incidence[edge.id]
                census[component][degree] += 1

        for component in (Component.UL, Component.UR, Component.UB):
            for cycle in self.cycles_in(component):
                census[component][cycle.degree] += 1

        return MappingProxyType(
            {
                component: MappingProxyType(dict(sorted(counts.items())))
                for component, counts in census.items()
            }
        )

    def bell_check_side_degrees(self) -> tuple[int, int]:
        """Degree of each physical half of the split weight-eight vBell check."""

        bell = self.vertices_in(Component.V_BELL)[0]
        degrees = []
        for alias in bell.aliases:
            incident = sum(alias in edge.endpoint_labels for edge in self.edges)
            # Each half has one code-data port and the inter-half Bell coupling.
            degrees.append(incident + 1 + 1)
        return tuple(degrees)  # type: ignore[return-value]

    def active_subset_for(self, generators: Iterable[str]) -> ActiveSubset:
        """Return the A.4 half/full component mode for a nontrivial Pauli."""

        selected = frozenset(generators)
        unknown = selected - frozenset(GENERATOR_ORDER)
        if unknown:
            raise ValueError(f"unknown logical generators: {sorted(unknown)}")
        if not selected:
            raise ValueError("the trivial logical operator has no M instruction")
        if selected <= LEFT_GENERATORS:
            return self.active_subsets["half-left"]
        if selected <= RIGHT_GENERATORS:
            return self.active_subsets["half-right"]
        return self.active_subsets["full"]

    def all_measurement_modes(self) -> Mapping[frozenset[str], ActiveSubset]:
        modes: dict[frozenset[str], ActiveSubset] = {}
        for size in range(1, len(GENERATOR_ORDER) + 1):
            for generators in combinations(GENERATOR_ORDER, size):
                key = frozenset(generators)
                modes[key] = self.active_subset_for(key)
        return MappingProxyType(modes)

    def active_physical_qubit_count(self, subset: ActiveSubset) -> int:
        checks = sum(
            2 if self.vertices[vertex_id].is_bell_check else 1
            for vertex_id in subset.vertex_ids
        )
        return checks + len(subset.edge_ids) + len(subset.cycle_ids)

    def validate_paper_counts(self) -> None:
        expected_components = {
            Component.VL: 11,
            Component.EL: 18,
            Component.UL: 5,
            Component.BRIDGE: 11,
            Component.UB: 11,
            Component.UR: 3,
            Component.ER: 18,
            Component.VR: 11,
            Component.V_BELL: 2,
        }
        if dict(self.component_physical_counts()) != expected_components:
            raise ValueError("Gross LPU component counts do not match Figure 5")
        if self.lpu_qubit_count != 90:
            raise ValueError("Gross LPU must contain 90 physical ancilla qubits")
        if self.bridge_size != GROSS_DISTANCE - 1:
            raise ValueError("Gross bridge must contain d-1=11 edge qubits")
        if self.code_code_adapter_check_count != 22:
            raise ValueError("Gross code-code adapter must contain 22 check qubits")
        actual_census = {k: dict(v) for k, v in self.physical_degree_census().items()}
        expected_census = {k: dict(v) for k, v in PAPER_GROSS_DEGREE_CENSUS.items()}
        if actual_census != expected_census:
            raise ValueError(
                f"Gross degree census mismatch: expected {expected_census}, got {actual_census}"
            )
        if self.bell_check_side_degrees() != (5, 5):
            raise ValueError("each physical side of vBell must have degree five")


class TwoGrossLpuGraph(GrossLpuGraph):
    """The same machine-readable schema with two-gross paper invariants."""

    def validate_paper_counts(self) -> None:
        expected_components = {
            Component.VL: 19,
            Component.EL: 32,
            Component.UL: 11,
            Component.BRIDGE: 17,
            Component.UB: 17,
            Component.UR: 9,
            Component.ER: 32,
            Component.VR: 19,
            Component.V_BELL: 2,
        }
        if dict(self.component_physical_counts()) != expected_components:
            raise ValueError("Two-gross LPU component counts do not match Figure 5")
        if self.lpu_qubit_count != 158:
            raise ValueError("Two-gross LPU must contain 158 physical ancilla qubits")
        if self.bridge_size != TWO_GROSS_DISTANCE - 1:
            raise ValueError("Two-gross bridge must contain d-1=17 edge qubits")
        if self.code_code_adapter_check_count != 34:
            raise ValueError("Two-gross code-code adapter must contain 34 check qubits")
        actual_census = {k: dict(v) for k, v in self.physical_degree_census().items()}
        expected_census = {
            k: dict(v) for k, v in PAPER_TWO_GROSS_DEGREE_CENSUS.items()
        }
        if actual_census != expected_census:
            raise ValueError(
                f"Two-gross degree census mismatch: expected {expected_census}, got {actual_census}"
            )
        if self.bell_check_side_degrees() != (5, 5):
            raise ValueError("each physical side of two-gross vBell must have degree five")


def _derive_internal_edges(
    labels: frozenset[QubitLabel],
    component: Component,
    prefix: str,
    alias_to_vertex: Mapping[QubitLabel, str],
    provenance: Provenance = _PROV_INTERNAL_EDGE,
) -> list[LpuEdge]:
    check_incidence: dict[Monomial, list[QubitLabel]] = defaultdict(list)
    for label in labels:
        for check in _adjacent_z_checks(label):
            check_incidence[check].append(label)

    malformed = {check: hits for check, hits in check_incidence.items() if len(hits) != 2}
    if malformed:
        raise ValueError(f"logical support does not pair at Z checks: {malformed}")

    edges: list[LpuEdge] = []
    ordered = sorted(
        check_incidence.items(),
        key=lambda item: (item[0].x, item[0].y),
    )
    for index, (z_check, raw_endpoints) in enumerate(ordered):
        endpoint_labels = tuple(sorted(raw_endpoints, key=_label_sort_key))
        dimensions = endpoint_labels[0].monomial
        dual_shift = Monomial(1, 1, dimensions.ell, dimensions.m)
        dual_endpoints = tuple(label.dual(dual_shift) for label in endpoint_labels)
        common_x = set(_adjacent_x_checks(dual_endpoints[0])) & set(
            _adjacent_x_checks(dual_endpoints[1])
        )
        if len(common_x) != 1:
            raise ValueError(
                f"dual endpoints for {endpoint_labels!r} do not share exactly one X check"
            )
        x_check = next(iter(common_x))
        edges.append(
            LpuEdge(
                id=f"{prefix}:{index:02d}",
                component=component,
                endpoints=(
                    alias_to_vertex[endpoint_labels[0]],
                    alias_to_vertex[endpoint_labels[1]],
                ),
                endpoint_labels=endpoint_labels,  # type: ignore[arg-type]
                code_check_ports=(
                    CodeCheckPort(CheckType.Z, z_check),
                    CodeCheckPort(CheckType.X, x_check),
                ),
                provenance=provenance,
            )
        )
    return edges


def _make_cycle(
    cycle_id: str,
    component: Component,
    source_walk: tuple[QubitLabel, ...],
    alias_to_vertex: Mapping[QubitLabel, str],
    edge_by_label_pair: Mapping[frozenset[QubitLabel], LpuEdge],
    provenance: Provenance,
) -> LpuCycle:
    if len(source_walk) < 3:
        raise ValueError("a cycle needs at least three source vertices")
    walk = source_walk
    if alias_to_vertex[walk[0]] != alias_to_vertex[walk[-1]]:
        walk = walk + (walk[0],)

    edge_ids: list[str] = []
    for left, right in zip(walk, walk[1:]):
        pair = frozenset((left, right))
        try:
            edge_ids.append(edge_by_label_pair[pair].id)
        except KeyError as exc:
            raise ValueError(
                f"paper cycle {cycle_id} uses absent edge {left.compact()}--{right.compact()}"
            ) from exc
    if len(edge_ids) != len(set(edge_ids)):
        raise ValueError(f"paper cycle {cycle_id} repeats an edge")
    return LpuCycle(
        id=cycle_id,
        component=component,
        vertices=tuple(alias_to_vertex[label] for label in walk[:-1]),
        edge_ids=tuple(edge_ids),
        paper_walk=walk,
        provenance=provenance,
    )


def build_gross_lpu() -> GrossLpuGraph:
    supports = gross_logical_supports()
    x1 = supports["X1"]
    x7 = supports["X7"]

    left_bell_alias = _q(4, 0, QubitRole.RIGHT)
    right_bell_alias = _q(9, 1, QubitRole.LEFT)
    if left_bell_alias.dual(_m(1, 1)) != right_bell_alias:
        raise ValueError("the two paper-specified vBell aliases must be ZX duals")

    vertices: dict[str, LpuVertex] = {}
    alias_to_vertex: dict[QubitLabel, str] = {}
    for label in sorted(x1 - {left_bell_alias}, key=_label_sort_key):
        vertex_id = _vertex_id(label, Component.VL)
        vertices[vertex_id] = LpuVertex(
            vertex_id,
            Component.VL,
            (label,),
            (label, label.dual(_m(1, 1))),
            _PROV_VERTEX,
        )
        alias_to_vertex[label] = vertex_id
    for label in sorted(x7 - {right_bell_alias}, key=_label_sort_key):
        vertex_id = _vertex_id(label, Component.VR)
        vertices[vertex_id] = LpuVertex(
            vertex_id,
            Component.VR,
            (label,),
            (label, label.dual(_m(1, 1))),
            _PROV_VERTEX,
        )
        alias_to_vertex[label] = vertex_id

    bell_id = "vBell"
    vertices[bell_id] = LpuVertex(
        bell_id,
        Component.V_BELL,
        (left_bell_alias, right_bell_alias),
        (left_bell_alias, right_bell_alias),
        _PROV_VERTEX,
    )
    alias_to_vertex[left_bell_alias] = bell_id
    alias_to_vertex[right_bell_alias] = bell_id

    edges = _derive_internal_edges(x1, Component.EL, "el", alias_to_vertex)
    edges.extend(_derive_internal_edges(x7, Component.ER, "er", alias_to_vertex))

    top = (
        _q(6, 5, QubitRole.LEFT),
        _q(4, 2, QubitRole.LEFT),
        _q(3, 5, QubitRole.RIGHT),
        _q(5, 4, QubitRole.LEFT),
        _q(6, 1, QubitRole.LEFT),
        _q(4, 2, QubitRole.RIGHT),
        _q(5, 0, QubitRole.LEFT),
        _q(4, 0, QubitRole.LEFT),
        _q(3, 2, QubitRole.RIGHT),
        _q(3, 1, QubitRole.RIGHT),
        _q(3, 0, QubitRole.RIGHT),
    )
    bottom = (
        _q(11, 4, QubitRole.LEFT),
        _q(8, 5, QubitRole.RIGHT),
        _q(8, 4, QubitRole.RIGHT),
        _q(0, 0, QubitRole.LEFT),
        _q(1, 0, QubitRole.RIGHT),
        _q(4, 4, QubitRole.RIGHT),
        _q(8, 0, QubitRole.LEFT),
        _q(9, 0, QubitRole.RIGHT),
        _q(0, 5, QubitRole.RIGHT),
        _q(3, 4, QubitRole.LEFT),
        _q(1, 1, QubitRole.LEFT),
    )
    for index, (left, right) in enumerate(zip(top, bottom)):
        edges.append(
            LpuEdge(
                id=f"b:{index:02d}",
                component=Component.BRIDGE,
                endpoints=(alias_to_vertex[left], alias_to_vertex[right]),
                endpoint_labels=(left, right),
                code_check_ports=(),
                provenance=_PROV_BRIDGE_EDGE,
            )
        )

    edge_by_pair: dict[frozenset[QubitLabel], LpuEdge] = {}
    for edge in edges:
        pair = frozenset(edge.endpoint_labels)
        if pair in edge_by_pair:
            raise ValueError(f"duplicate LPU edge endpoint pair: {edge.endpoint_labels!r}")
        edge_by_pair[pair] = edge

    ul_walks = (
        (
            _q(4, 0, QubitRole.LEFT),
            _q(3, 2, QubitRole.RIGHT),
            _q(3, 1, QubitRole.RIGHT),
            _q(5, 0, QubitRole.LEFT),
        ),
        (
            _q(3, 5, QubitRole.RIGHT),
            _q(3, 0, QubitRole.RIGHT),
            _q(6, 5, QubitRole.LEFT),
            _q(4, 2, QubitRole.LEFT),
        ),
        (
            _q(3, 5, QubitRole.RIGHT),
            _q(3, 0, QubitRole.RIGHT),
            _q(6, 5, QubitRole.LEFT),
            left_bell_alias,
            _q(5, 4, QubitRole.LEFT),
        ),
        (
            _q(4, 0, QubitRole.LEFT),
            _q(3, 2, QubitRole.RIGHT),
            _q(6, 1, QubitRole.LEFT),
            _q(5, 4, QubitRole.LEFT),
            left_bell_alias,
        ),
        (
            _q(3, 1, QubitRole.RIGHT),
            _q(3, 2, QubitRole.RIGHT),
            _q(6, 1, QubitRole.LEFT),
            _q(4, 2, QubitRole.RIGHT),
            _q(5, 0, QubitRole.LEFT),
        ),
    )
    ur_walks = (
        (
            right_bell_alias,
            _q(8, 4, QubitRole.RIGHT),
            _q(8, 5, QubitRole.RIGHT),
            _q(11, 4, QubitRole.LEFT),
        ),
        (
            _q(1, 1, QubitRole.LEFT),
            _q(1, 0, QubitRole.RIGHT),
            _q(4, 4, QubitRole.RIGHT),
            _q(3, 4, QubitRole.LEFT),
        ),
        (
            _q(0, 0, QubitRole.LEFT),
            _q(0, 5, QubitRole.RIGHT),
            _q(9, 0, QubitRole.RIGHT),
            right_bell_alias,
            _q(8, 4, QubitRole.RIGHT),
        ),
    )

    cycles: list[LpuCycle] = []
    for index, walk in enumerate(ul_walks):
        cycles.append(
            _make_cycle(
                f"ul:{index:02d}",
                Component.UL,
                walk,
                alias_to_vertex,
                edge_by_pair,
                _PROV_UL,
            )
        )
    for index, walk in enumerate(ur_walks):
        cycles.append(
            _make_cycle(
                f"ur:{index:02d}",
                Component.UR,
                walk,
                alias_to_vertex,
                edge_by_pair,
                _PROV_UR,
            )
        )
    for index in range(10):
        square = (top[index], top[index + 1], bottom[index + 1], bottom[index])
        cycles.append(
            _make_cycle(
                f"ub:{index:02d}",
                Component.UB,
                square,
                alias_to_vertex,
                edge_by_pair,
                _PROV_UB,
            )
        )
    # Eq. (40) closes at the identified vertex using its two different aliases.
    closing_triangle = (left_bell_alias, top[0], bottom[0], right_bell_alias)
    cycles.append(
        _make_cycle(
            "ub:10",
            Component.UB,
            closing_triangle,
            alias_to_vertex,
            edge_by_pair,
            _PROV_UB,
        )
    )

    frozen_vertices = MappingProxyType(vertices)

    def make_active(key: str, components: frozenset[Component]) -> ActiveSubset:
        vertex_ids = frozenset(
            vertex.id for vertex in vertices.values() if vertex.component in components
        )
        edge_ids = frozenset(edge.id for edge in edges if edge.component in components)
        cycle_ids = frozenset(cycle.id for cycle in cycles if cycle.component in components)
        return ActiveSubset(
            key=key,
            vertex_ids=vertex_ids,
            edge_ids=edge_ids,
            cycle_ids=cycle_ids,
            active_code_ports=None,
            provenance=_PROV_ACTIVE,
        )

    active_subsets = MappingProxyType(
        {
            "half-left": make_active(
                "half-left",
                frozenset((Component.VL, Component.EL, Component.UL, Component.V_BELL)),
            ),
            "half-right": make_active(
                "half-right",
                frozenset((Component.VR, Component.ER, Component.UR, Component.V_BELL)),
            ),
            "full": make_active("full", frozenset(Component)),
        }
    )

    graph = GrossLpuGraph(
        vertices=frozen_vertices,
        edges=tuple(edges),
        cycles=tuple(cycles),
        logical_supports=supports,
        logical_support_provenance=_PROV_LOGICAL,
        active_subsets=active_subsets,
        open_specifications=OPEN_SPECIFICATIONS,
    )
    graph.validate_paper_counts()
    return graph


def build_two_gross_lpu() -> TwoGrossLpuGraph:
    """Build the exact Appendix A.3 two-gross LPU graph data."""

    supports = two_gross_logical_supports()
    x1 = supports["X1"]
    x7 = supports["X7"]

    left_bell_alias = _tq(3, 2, QubitRole.RIGHT)
    right_bell_alias = _tq(10, 11, QubitRole.LEFT)
    if left_bell_alias.dual(_tm(1, 1)) != right_bell_alias:
        raise ValueError("the two paper-specified two-gross vBell aliases must be ZX duals")

    vertices: dict[str, LpuVertex] = {}
    alias_to_vertex: dict[QubitLabel, str] = {}
    for label in sorted(x1 - {left_bell_alias}, key=_label_sort_key):
        vertex_id = _vertex_id(label, Component.VL)
        vertices[vertex_id] = LpuVertex(
            vertex_id,
            Component.VL,
            (label,),
            (label, label.dual(_tm(1, 1))),
            _PROV_TWO_VERTEX,
        )
        alias_to_vertex[label] = vertex_id
    for label in sorted(x7 - {right_bell_alias}, key=_label_sort_key):
        vertex_id = _vertex_id(label, Component.VR)
        vertices[vertex_id] = LpuVertex(
            vertex_id,
            Component.VR,
            (label,),
            (label, label.dual(_tm(1, 1))),
            _PROV_TWO_VERTEX,
        )
        alias_to_vertex[label] = vertex_id

    bell_id = "vBell"
    vertices[bell_id] = LpuVertex(
        bell_id,
        Component.V_BELL,
        (left_bell_alias, right_bell_alias),
        (left_bell_alias, right_bell_alias),
        _PROV_TWO_VERTEX,
    )
    alias_to_vertex[left_bell_alias] = bell_id
    alias_to_vertex[right_bell_alias] = bell_id

    edges = _derive_internal_edges(
        x1,
        Component.EL,
        "el",
        alias_to_vertex,
        provenance=_PROV_TWO_NATURAL_EDGE,
    )
    right_natural = _derive_internal_edges(
        x7,
        Component.ER,
        "er",
        alias_to_vertex,
        provenance=_PROV_TWO_NATURAL_EDGE,
    )
    if len(edges) != 30 or len(right_natural) != 30:
        raise ValueError("two-gross must have thirty natural edges in each half-LPU")
    edges.extend(right_natural)

    expansion_pairs = {
        Component.EL: (
            (_tq(3, 3, QubitRole.LEFT), _tq(7, 11, QubitRole.LEFT)),
            (_tq(1, 9, QubitRole.RIGHT), _tq(8, 5, QubitRole.RIGHT)),
        ),
        Component.ER: (
            (_tq(5, 5, QubitRole.LEFT), _tq(11, 10, QubitRole.RIGHT)),
            (_tq(11, 9, QubitRole.RIGHT), _tq(2, 6, QubitRole.RIGHT)),
        ),
    }
    for component, pairs in expansion_pairs.items():
        prefix = "el" if component is Component.EL else "er"
        for offset, (left, right) in enumerate(pairs, start=30):
            edges.append(
                LpuEdge(
                    id=f"{prefix}:{offset:02d}",
                    component=component,
                    endpoints=(alias_to_vertex[left], alias_to_vertex[right]),
                    endpoint_labels=(left, right),
                    code_check_ports=(),
                    provenance=_PROV_TWO_EXPANSION_EDGE,
                )
            )

    left_path = (
        _tq(7, 4, QubitRole.LEFT),
        _tq(7, 3, QubitRole.RIGHT),
        _tq(8, 6, QubitRole.LEFT),
        _tq(6, 7, QubitRole.RIGHT),
        _tq(7, 11, QubitRole.LEFT),
        _tq(3, 3, QubitRole.LEFT),
        _tq(2, 0, QubitRole.LEFT),
        _tq(4, 3, QubitRole.LEFT),
        _tq(5, 3, QubitRole.RIGHT),
        _tq(6, 7, QubitRole.LEFT),
        _tq(4, 8, QubitRole.RIGHT),
        _tq(1, 9, QubitRole.RIGHT),
        _tq(1, 10, QubitRole.RIGHT),
        _tq(2, 2, QubitRole.LEFT),
        _tq(11, 3, QubitRole.RIGHT),
        _tq(8, 5, QubitRole.RIGHT),
        _tq(8, 4, QubitRole.RIGHT),
    )
    right_path = (
        _tq(8, 8, QubitRole.LEFT),
        _tq(6, 5, QubitRole.LEFT),
        _tq(4, 2, QubitRole.LEFT),
        _tq(5, 5, QubitRole.LEFT),
        _tq(2, 6, QubitRole.RIGHT),
        _tq(11, 9, QubitRole.RIGHT),
        _tq(11, 10, QubitRole.RIGHT),
        _tq(2, 9, QubitRole.RIGHT),
        _tq(5, 8, QubitRole.RIGHT),
        _tq(2, 10, QubitRole.RIGHT),
        _tq(2, 11, QubitRole.LEFT),
        _tq(1, 8, QubitRole.LEFT),
        _tq(0, 5, QubitRole.LEFT),
        _tq(11, 2, QubitRole.LEFT),
        _tq(1, 5, QubitRole.LEFT),
        _tq(11, 6, QubitRole.RIGHT),
        _tq(8, 7, QubitRole.RIGHT),
    )
    for index, (left, right) in enumerate(zip(left_path, right_path)):
        edges.append(
            LpuEdge(
                id=f"b:{index:02d}",
                component=Component.BRIDGE,
                endpoints=(alias_to_vertex[left], alias_to_vertex[right]),
                endpoint_labels=(left, right),
                code_check_ports=(),
                provenance=_PROV_TWO_BRIDGE_EDGE,
            )
        )

    edge_by_pair: dict[frozenset[QubitLabel], LpuEdge] = {}
    for edge in edges:
        pair = frozenset(edge.endpoint_labels)
        if pair in edge_by_pair:
            raise ValueError(f"duplicate two-gross LPU edge pair: {edge.endpoint_labels!r}")
        edge_by_pair[pair] = edge

    ul_walks = (
        (
            _tq(2, 0, QubitRole.LEFT),
            _tq(3, 3, QubitRole.LEFT),
            _tq(4, 3, QubitRole.LEFT),
        ),
        (
            _tq(7, 11, QubitRole.LEFT),
            _tq(8, 2, QubitRole.LEFT),
            _tq(9, 2, QubitRole.LEFT),
        ),
        (
            _tq(1, 10, QubitRole.RIGHT),
            _tq(1, 9, QubitRole.RIGHT),
            _tq(4, 8, QubitRole.RIGHT),
        ),
        (
            _tq(8, 5, QubitRole.RIGHT),
            _tq(8, 4, QubitRole.RIGHT),
            _tq(11, 3, QubitRole.RIGHT),
        ),
        (
            _tq(6, 7, QubitRole.LEFT),
            _tq(5, 3, QubitRole.RIGHT),
            _tq(8, 2, QubitRole.LEFT),
            _tq(7, 11, QubitRole.LEFT),
            _tq(6, 7, QubitRole.RIGHT),
        ),
        (
            _tq(3, 3, QubitRole.LEFT),
            _tq(4, 3, QubitRole.LEFT),
            _tq(5, 3, QubitRole.RIGHT),
            _tq(8, 2, QubitRole.LEFT),
            _tq(7, 11, QubitRole.LEFT),
        ),
        (
            _tq(7, 11, QubitRole.LEFT),
            _tq(6, 7, QubitRole.RIGHT),
            _tq(8, 6, QubitRole.LEFT),
            _tq(7, 3, QubitRole.RIGHT),
            _tq(9, 2, QubitRole.LEFT),
        ),
        (
            _tq(2, 2, QubitRole.LEFT),
            _tq(1, 10, QubitRole.RIGHT),
            _tq(1, 9, QubitRole.RIGHT),
            _tq(8, 5, QubitRole.RIGHT),
            _tq(11, 3, QubitRole.RIGHT),
        ),
        (
            _tq(7, 4, QubitRole.LEFT),
            _tq(7, 3, QubitRole.RIGHT),
            _tq(8, 6, QubitRole.LEFT),
            _tq(8, 5, QubitRole.RIGHT),
            _tq(8, 4, QubitRole.RIGHT),
        ),
        (
            _tq(2, 2, QubitRole.LEFT),
            _tq(11, 3, QubitRole.RIGHT),
            _tq(8, 4, QubitRole.RIGHT),
            _tq(7, 4, QubitRole.LEFT),
            left_bell_alias,
        ),
        (
            _tq(3, 3, QubitRole.LEFT),
            left_bell_alias,
            _tq(7, 4, QubitRole.LEFT),
            _tq(7, 3, QubitRole.RIGHT),
            _tq(9, 2, QubitRole.LEFT),
            _tq(7, 11, QubitRole.LEFT),
        ),
    )
    ur_walks = (
        (
            _tq(11, 2, QubitRole.LEFT),
            _tq(1, 5, QubitRole.LEFT),
            _tq(0, 5, QubitRole.LEFT),
        ),
        (
            _tq(4, 2, QubitRole.LEFT),
            _tq(5, 5, QubitRole.LEFT),
            _tq(6, 5, QubitRole.LEFT),
        ),
        (
            _tq(11, 8, QubitRole.RIGHT),
            _tq(2, 6, QubitRole.RIGHT),
            _tq(11, 9, QubitRole.RIGHT),
        ),
        (
            _tq(11, 8, QubitRole.RIGHT),
            _tq(2, 6, QubitRole.RIGHT),
            _tq(11, 7, QubitRole.RIGHT),
        ),
        (
            _tq(2, 10, QubitRole.RIGHT),
            _tq(2, 9, QubitRole.RIGHT),
            _tq(5, 8, QubitRole.RIGHT),
        ),
        (
            _tq(5, 5, QubitRole.LEFT),
            _tq(2, 6, QubitRole.RIGHT),
            _tq(11, 9, QubitRole.RIGHT),
            _tq(11, 10, QubitRole.RIGHT),
        ),
        (
            _tq(5, 5, QubitRole.LEFT),
            _tq(6, 5, QubitRole.LEFT),
            _tq(8, 8, QubitRole.LEFT),
            right_bell_alias,
            _tq(11, 10, QubitRole.RIGHT),
        ),
        (
            _tq(11, 2, QubitRole.LEFT),
            _tq(1, 5, QubitRole.LEFT),
            _tq(11, 6, QubitRole.RIGHT),
            _tq(8, 7, QubitRole.RIGHT),
            _tq(8, 8, QubitRole.LEFT),
            right_bell_alias,
        ),
        (
            _tq(0, 5, QubitRole.LEFT),
            _tq(1, 8, QubitRole.LEFT),
            _tq(11, 9, QubitRole.RIGHT),
            _tq(11, 10, QubitRole.RIGHT),
            right_bell_alias,
            _tq(11, 2, QubitRole.LEFT),
        ),
    )

    cycles: list[LpuCycle] = []
    for index, walk in enumerate(ul_walks):
        cycles.append(
            _make_cycle(
                f"ul:{index:02d}",
                Component.UL,
                walk,
                alias_to_vertex,
                edge_by_pair,
                _PROV_TWO_UL,
            )
        )
    for index, walk in enumerate(ur_walks):
        cycles.append(
            _make_cycle(
                f"ur:{index:02d}",
                Component.UR,
                walk,
                alias_to_vertex,
                edge_by_pair,
                _PROV_TWO_UR,
            )
        )
    for index in range(16):
        square = (
            left_path[index],
            left_path[index + 1],
            right_path[index + 1],
            right_path[index],
        )
        cycles.append(
            _make_cycle(
                f"ub:{index:02d}",
                Component.UB,
                square,
                alias_to_vertex,
                edge_by_pair,
                _PROV_TWO_UB,
            )
        )
    closing_triangle = (
        left_bell_alias,
        left_path[0],
        right_path[0],
        right_bell_alias,
    )
    cycles.append(
        _make_cycle(
            "ub:16",
            Component.UB,
            closing_triangle,
            alias_to_vertex,
            edge_by_pair,
            _PROV_TWO_UB,
        )
    )

    def make_active(key: str, components: frozenset[Component]) -> ActiveSubset:
        return ActiveSubset(
            key=key,
            vertex_ids=frozenset(
                vertex.id for vertex in vertices.values() if vertex.component in components
            ),
            edge_ids=frozenset(edge.id for edge in edges if edge.component in components),
            cycle_ids=frozenset(
                cycle.id for cycle in cycles if cycle.component in components
            ),
            active_code_ports=None,
            provenance=_PROV_ACTIVE,
        )

    active_subsets = MappingProxyType(
        {
            "half-left": make_active(
                "half-left",
                frozenset((Component.VL, Component.EL, Component.UL, Component.V_BELL)),
            ),
            "half-right": make_active(
                "half-right",
                frozenset((Component.VR, Component.ER, Component.UR, Component.V_BELL)),
            ),
            "full": make_active("full", frozenset(Component)),
        }
    )

    graph = TwoGrossLpuGraph(
        vertices=MappingProxyType(vertices),
        edges=tuple(edges),
        cycles=tuple(cycles),
        logical_supports=supports,
        logical_support_provenance=_PROV_TWO_LOGICAL,
        active_subsets=active_subsets,
        open_specifications=OPEN_SPECIFICATIONS,
    )
    graph.validate_paper_counts()
    return graph


GROSS_LPU = build_gross_lpu()
TWO_GROSS_LPU = build_two_gross_lpu()


__all__ = [
    "ActiveSubset",
    "CheckType",
    "CodeCheckPort",
    "Component",
    "EvidenceClass",
    "GENERATOR_ORDER",
    "GROSS_LPU",
    "GrossLpuGraph",
    "LpuCycle",
    "LpuEdge",
    "LpuVertex",
    "Monomial",
    "OPEN_SPECIFICATIONS",
    "PAPER_GROSS_DEGREE_CENSUS",
    "PAPER_TWO_GROSS_DEGREE_CENSUS",
    "Provenance",
    "QubitLabel",
    "QubitRole",
    "SpecificationGap",
    "TWO_GROSS_LPU",
    "TwoGrossLpuGraph",
    "build_gross_lpu",
    "build_two_gross_lpu",
    "gross_logical_supports",
    "two_gross_logical_supports",
]
