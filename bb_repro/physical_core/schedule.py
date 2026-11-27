"""Open, deterministic reconstruction of the paper's check scheduler.

Appendix A.5 formulates scheduling with integer variables, collision
constraints, Bell-preparation precedence, and consistent ordering at the two
anticommuting overlaps of commuting checks.  The paper used CPLEX.  This
independent implementation uses OR-Tools CP-SAT and records the resulting
schedule instead of claiming the authors' unpublished edge-to-tick solution.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations
import time
from typing import Iterable, Mapping, Sequence

import gcol
import networkx as nx
try:
    from ortools.sat.python import cp_model
except (ImportError, OSError):
    # Some managed Windows hosts block OR-Tools' native DLL.  The paper-named
    # gcol path has only one remaining scalar placement variable after edge
    # coloring, so it can use the exact finite fallback below.  The general
    # CP-SAT scheduler still fails closed when the native solver is absent.
    cp_model = None  # type: ignore[assignment]


_PAULIS = frozenset(("X", "Y", "Z"))


def _anticommutes(left: str, right: str) -> bool:
    return left != right


@dataclass(frozen=True, slots=True)
class CheckTerm:
    data: int
    pauli: str
    ancilla: int
    fixed_time: int | None = None

    def __post_init__(self) -> None:
        if min(self.data, self.ancilla) < 0:
            raise ValueError("qubit ids must be non-negative")
        if self.data == self.ancilla:
            raise ValueError("data and check qubit must differ")
        if self.pauli not in _PAULIS:
            raise ValueError("pauli must be X, Y, or Z")
        if self.fixed_time is not None and self.fixed_time < 1:
            raise ValueError("fixed interaction times start at one")


@dataclass(frozen=True, slots=True)
class SyndromeCheck:
    name: str
    terms: tuple[CheckTerm, ...]
    bell_pair: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("check name must be non-empty")
        if not self.terms:
            raise ValueError("a check must have non-empty support")
        if len({term.data for term in self.terms}) != len(self.terms):
            raise ValueError(f"check {self.name!r} repeats a data qubit")
        term_ancillas = {term.ancilla for term in self.terms}
        if self.bell_pair is None:
            if len(term_ancillas) != 1:
                raise ValueError("a single-ancilla check must use one ancilla")
        else:
            if len(set(self.bell_pair)) != 2 or min(self.bell_pair) < 0:
                raise ValueError("bell_pair must contain two distinct qubits")
            if term_ancillas - set(self.bell_pair):
                raise ValueError("Bell check term uses an ancilla outside its pair")
            # A half-LPU activation can leave one physical half of vBell with
            # no data interaction.  It is still prepared and measured as part
            # of the Bell pair; only the interaction-term set is one-sided.

    @property
    def ancillas(self) -> tuple[int, ...]:
        if self.bell_pair is not None:
            return self.bell_pair
        return (self.terms[0].ancilla,)

    @property
    def support(self) -> Mapping[int, str]:
        return {term.data: term.pauli for term in self.terms}


@dataclass(frozen=True, slots=True)
class ScheduledInteraction:
    check: str
    term_index: int
    data: int
    ancilla: int
    pauli: str
    time: int
    fixed: bool


@dataclass(frozen=True, slots=True)
class ScheduleResult:
    status: str
    coefficient: int
    maximum_interaction_time: int
    interactions: tuple[ScheduledInteraction, ...]
    bell_preparation_times: Mapping[str, int]
    solve_seconds: float
    objective_value: float
    method: str = "integer-programming"
    evidence_class: str = "deterministic-reconstruction"
    solver: str = "OR-Tools CP-SAT (independent replacement for CPLEX)"
    paper_formulation: str = "Appendix A.5 Eqs. (47)-(53)"
    details: Mapping[str, object] | None = None

    @property
    def layers(self) -> Mapping[int, tuple[ScheduledInteraction, ...]]:
        grouped: dict[int, list[ScheduledInteraction]] = defaultdict(list)
        for interaction in self.interactions:
            grouped[interaction.time].append(interaction)
        return {
            time: tuple(
                sorted(items, key=lambda item: (item.ancilla, item.data, item.check))
            )
            for time, items in sorted(grouped.items())
        }

    def validate(self, checks: Sequence[SyndromeCheck]) -> None:
        by_key = {(item.check, item.term_index): item for item in self.interactions}
        expected = {
            (check.name, term_index)
            for check in checks
            for term_index in range(len(check.terms))
        }
        if set(by_key) != expected:
            raise ValueError("schedule interaction set is incomplete")

        occupied: set[tuple[int, int]] = set()
        for item in self.interactions:
            for qubit in (item.data, item.ancilla):
                marker = (item.time, qubit)
                if marker in occupied:
                    raise ValueError(
                        f"collision at time {item.time} on qubit {qubit}"
                    )
                occupied.add(marker)
        lookup = {check.name: check for check in checks}
        time_by_check_data = {
            (item.check, item.data): item.time for item in self.interactions
        }
        for left, right in combinations(checks, 2):
            overlap = sorted(
                data
                for data in set(left.support) & set(right.support)
                if _anticommutes(left.support[data], right.support[data])
            )
            if overlap and len(overlap) != 2:
                raise ValueError(
                    f"checks {left.name}/{right.name} have unsupported "
                    f"anticommuting-overlap size {len(overlap)}"
                )
            if overlap:
                differences = [
                    time_by_check_data[(left.name, data)]
                    - time_by_check_data[(right.name, data)]
                    for data in overlap
                ]
                if differences[0] * differences[1] <= 0:
                    raise ValueError(
                        f"inconsistent overlap order for {left.name}/{right.name}"
                    )
        for name, time in self.bell_preparation_times.items():
            check = lookup[name]
            if any(
                time >= by_key[(name, term_index)].time
                for term_index in range(len(check.terms))
            ):
                raise ValueError(f"Bell pair for {name} is not prepared first")

    def metadata(self) -> dict[str, object]:
        result: dict[str, object] = {
            "evidence_class": self.evidence_class,
            "method": self.method,
            "paper_formulation": self.paper_formulation,
            "solver": self.solver,
            "status": self.status,
            "coefficient": self.coefficient,
            "maximum_interaction_time": self.maximum_interaction_time,
            "solve_seconds": self.solve_seconds,
            "objective_value": self.objective_value,
        }
        if self.details is not None:
            result["details"] = dict(self.details)
        return result


def validate_commuting_checks(checks: Sequence[SyndromeCheck]) -> None:
    names = [check.name for check in checks]
    if len(names) != len(set(names)):
        raise ValueError("check names must be unique")
    all_data = {term.data for check in checks for term in check.terms}
    all_ancillas = {ancilla for check in checks for ancilla in check.ancillas}
    if all_data & all_ancillas:
        raise ValueError("data and check registers must be disjoint")
    for left, right in combinations(checks, 2):
        overlap = [
            data
            for data in set(left.support) & set(right.support)
            if _anticommutes(left.support[data], right.support[data])
        ]
        if len(overlap) % 2:
            raise ValueError(f"checks {left.name!r} and {right.name!r} anticommute")
        if len(overlap) not in (0, 2):
            raise ValueError(
                "the paper schedule reconstruction supports anticommuting "
                "overlaps of size zero or two"
            )


def solve_syndrome_schedule(
    checks: Sequence[SyndromeCheck],
    *,
    maximum_time: int,
    time_limit_seconds: float = 60.0,
) -> ScheduleResult:
    """Solve Appendix A.5's lifetime-minimizing schedule constraints."""

    if maximum_time < 1:
        raise ValueError("maximum_time must be positive")
    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive")
    checks = tuple(checks)
    if not checks:
        raise ValueError("at least one check is required")
    validate_commuting_checks(checks)

    if cp_model is None:
        raise RuntimeError(
            "OR-Tools CP-SAT is unavailable; use the graph-coloring scheduler"
        )

    model = cp_model.CpModel()
    variables: dict[tuple[str, int], cp_model.IntVar] = {}
    by_ancilla: dict[int, list[cp_model.IntVar]] = defaultdict(list)
    by_data: dict[int, list[cp_model.IntVar]] = defaultdict(list)
    for check in checks:
        for term_index, term in enumerate(check.terms):
            variable = model.new_int_var(
                1, maximum_time, f"t_{check.name}_{term_index}"
            )
            if term.fixed_time is not None:
                if term.fixed_time > maximum_time:
                    raise ValueError("fixed_time exceeds maximum_time")
                model.add(variable == term.fixed_time)
            variables[(check.name, term_index)] = variable
            by_ancilla[term.ancilla].append(variable)
            by_data[term.data].append(variable)
    bell_variables: dict[str, cp_model.IntVar] = {}
    for check in checks:
        if check.bell_pair is None:
            continue
        bell_time = model.new_int_var(0, maximum_time - 1, f"bell_{check.name}")
        bell_variables[check.name] = bell_time
        for ancilla in check.bell_pair:
            # Bell preparation is a physical two-qubit gate and therefore
            # contributes to both check-qubit lifetimes/degrees.
            by_ancilla[ancilla].append(bell_time)
        for term_index in range(len(check.terms)):
            model.add(bell_time < variables[(check.name, term_index)])

    for group in (*by_ancilla.values(), *by_data.values()):
        if len(group) > 1:
            model.add_all_different(group)

    term_index_by_data = {
        check.name: {term.data: index for index, term in enumerate(check.terms)}
        for check in checks
    }
    for pair_index, (left, right) in enumerate(combinations(checks, 2)):
        overlap = sorted(
            data
            for data in set(left.support) & set(right.support)
            if _anticommutes(left.support[data], right.support[data])
        )
        if not overlap:
            continue
        if len(overlap) != 2:
            raise AssertionError("validated overlap changed")
        orientation = model.new_bool_var(f"order_{pair_index}")
        for data in overlap:
            left_time = variables[
                (left.name, term_index_by_data[left.name][data])
            ]
            right_time = variables[
                (right.name, term_index_by_data[right.name][data])
            ]
            model.add(left_time < right_time).only_enforce_if(orientation)
            model.add(left_time > right_time).only_enforce_if(orientation.negated())

    coefficient = model.new_int_var(1, maximum_time + 2, "F")
    for ancilla, group in by_ancilla.items():
        minimum = model.new_int_var(1, maximum_time, f"amin_{ancilla}")
        maximum = model.new_int_var(1, maximum_time, f"amax_{ancilla}")
        model.add_min_equality(minimum, group)
        model.add_max_equality(maximum, group)
        model.add(coefficient >= maximum - minimum + 3)
    for data, group in by_data.items():
        minimum = model.new_int_var(1, maximum_time, f"dmin_{data}")
        maximum = model.new_int_var(1, maximum_time, f"dmax_{data}")
        model.add_min_equality(minimum, group)
        model.add_max_equality(maximum, group)
        model.add(coefficient >= maximum - minimum + 1)

    last_time = model.new_int_var(1, maximum_time, "last_time")
    model.add_max_equality(last_time, list(variables.values()))
    # Lexicographically minimize F first, then the absolute schedule span.
    model.minimize(coefficient * (maximum_time + 1) + last_time)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_seconds)
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    status_code = solver.solve(model)
    status = solver.status_name(status_code)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"syndrome schedule is {status}")

    interactions = tuple(
        ScheduledInteraction(
            check=check.name,
            term_index=term_index,
            data=term.data,
            ancilla=term.ancilla,
            pauli=term.pauli,
            time=solver.value(variables[(check.name, term_index)]),
            fixed=term.fixed_time is not None,
        )
        for check in checks
        for term_index, term in enumerate(check.terms)
    )
    result = ScheduleResult(
        status=status,
        coefficient=solver.value(coefficient),
        maximum_interaction_time=solver.value(last_time),
        interactions=interactions,
        bell_preparation_times={
            name: solver.value(variable)
            for name, variable in sorted(bell_variables.items())
        },
        solve_seconds=solver.wall_time,
        objective_value=solver.objective_value,
    )
    result.validate(checks)
    return result


def _solve_gcol_schedule_finite_fallback(
    *,
    checks: Sequence[SyndromeCheck],
    terms: Sequence[tuple[SyndromeCheck, int, CheckTerm, str]],
    colors: Mapping[tuple[str, int], object],
    coefficient: int,
    x_degree: int,
    z_degree: int,
    lpu_to_bb_time: int,
    x_start: int,
    z_start: int,
    bb_to_lpu_time: int,
    started: float,
    coloring_backend: str,
) -> ScheduleResult:
    """Exactly place the frozen BB layers when native CP-SAT is unavailable."""

    if coloring_backend != "gcol-1.4.2":
        raise RuntimeError("finite fallback only supports the gcol backend")
    phase_rank = {
        "lpu_to_bb": 0,
        "bb": 1,
        "lpu_x": 2,
        "lpu_z": 3,
        "bb_to_lpu": 4,
    }

    def time_for(
        item: tuple[SyndromeCheck, int, CheckTerm, str], shift: int
    ) -> int:
        check, term_index, term, phase = item
        key = (check.name, term_index)
        if phase == "lpu_to_bb":
            return lpu_to_bb_time
        if phase == "bb":
            if term.fixed_time is None:
                raise AssertionError("BB interaction lost its fixed layer")
            return shift + term.fixed_time
        if phase == "lpu_x":
            return x_start + int(colors[key])
        if phase == "lpu_z":
            return z_start + int(colors[key])
        if phase == "bb_to_lpu":
            return bb_to_lpu_time
        raise AssertionError(f"unknown schedule phase {phase!r}")

    for shift in range(bb_to_lpu_time + 1):
        times = {
            (check.name, term_index): time_for(item, shift)
            for item in terms
            for check, term_index, _term, _phase in (item,)
        }
        if min(times.values()) < 1 or max(times.values()) >= coefficient:
            continue

        by_qubit: dict[
            tuple[str, int],
            list[tuple[SyndromeCheck, int, CheckTerm, str]],
        ] = defaultdict(list)
        for item in terms:
            check, _term_index, term, _phase = item
            by_qubit[("ancilla", term.ancilla)].append(item)
            by_qubit[("data", term.data)].append(item)

        valid = True
        for group in by_qubit.values():
            group_times = [
                times[(check.name, term_index)]
                for check, term_index, _term, _phase in group
            ]
            if len(group_times) != len(set(group_times)):
                valid = False
                break
            for left, right in combinations(group, 2):
                left_check, left_index, _left_term, left_phase = left
                right_check, right_index, _right_term, right_phase = right
                left_time = times[(left_check.name, left_index)]
                right_time = times[(right_check.name, right_index)]
                if (
                    phase_rank[left_phase] < phase_rank[right_phase]
                    and not left_time < right_time
                ) or (
                    phase_rank[right_phase] < phase_rank[left_phase]
                    and not right_time < left_time
                ):
                    valid = False
                    break
            if not valid:
                break
        if not valid:
            continue

        by_ancilla: dict[int, list[int]] = defaultdict(list)
        by_data: dict[int, list[int]] = defaultdict(list)
        for check, term_index, term, _phase in terms:
            value = times[(check.name, term_index)]
            by_ancilla[term.ancilla].append(value)
            by_data[term.data].append(value)
        for check in checks:
            if check.bell_pair is not None:
                for ancilla in check.bell_pair:
                    by_ancilla[ancilla].append(0)
        if any(max(group) - min(group) + 3 > coefficient for group in by_ancilla.values()):
            continue
        if any(max(group) - min(group) + 1 > coefficient for group in by_data.values()):
            continue

        interactions = tuple(
            ScheduledInteraction(
                check=check.name,
                term_index=term_index,
                data=term.data,
                ancilla=term.ancilla,
                pauli=term.pauli,
                time=times[(check.name, term_index)],
                fixed=term.fixed_time is not None,
            )
            for check, term_index, term, _phase in terms
        )
        layer_counts: dict[int, int] = defaultdict(int)
        for interaction in interactions:
            layer_counts[interaction.time] += 1
        result = ScheduleResult(
            status="OPTIMAL_FINITE_ENUMERATION",
            coefficient=coefficient,
            maximum_interaction_time=max(times.values()),
            interactions=interactions,
            bell_preparation_times={
                check.name: 0 for check in checks if check.bell_pair is not None
            },
            solve_seconds=time.perf_counter() - started,
            objective_value=float(shift),
            method="graph-coloring",
            evidence_class="paper-named-gcol-version-window-inferred",
            solver=(
                "gcol 1.4.2 edge_coloring(strategy=dsatur) + exact finite "
                "BB-layer enumeration (OR-Tools unavailable)"
            ),
            paper_formulation="Appendix A.5 graph-coloring paragraph",
            details={
                "bb_layer_shift": shift,
                "lpu_x_colors": x_degree,
                "lpu_z_colors": z_degree,
                "lpu_to_bb_time": lpu_to_bb_time,
                "lpu_x_time_range": [x_start, z_start - 1],
                "lpu_z_time_range": [z_start, bb_to_lpu_time - 1],
                "bb_to_lpu_time": bb_to_lpu_time,
                "layer_interaction_counts": dict(sorted(layer_counts.items())),
                "coloring_backend": coloring_backend,
                "gcol_runtime_version": version("gcol"),
                "gcol_strategy": "dsatur",
                "native_cp_sat_available": False,
                "fallback_search_space": list(range(bb_to_lpu_time + 1)),
            },
        )
        result.validate(checks)
        return result

    raise RuntimeError("graph-coloring finite fallback found no feasible BB shift")


def solve_graph_coloring_schedule(
    checks: Sequence[SyndromeCheck],
    *,
    bb_data_qubits: Iterable[int],
    bb_ancillas: Iterable[int],
    coefficient: int = 12,
    time_limit_seconds: float = 60.0,
    coloring_backend: str = "gcol-1.4.2",
) -> ScheduleResult:
    """Reconstruct Appendix A.5's reported graph-coloring schedule.

    The paper orders the five edge classes as Bell preparation, LPU-check to
    BB-data, the fixed seven-layer BB circuit, internal LPU X then Z edge
    colorings, and BB-check to LPU-data.  Independent color layers and the BB
    layers are allowed to overlap when their qubits do not collide.  The paper
    explicitly names ``gcol``; version 1.4.2 was the latest PyPI release during
    its June-2025 submission window.  CP-SAT remains available as an explicit
    diagnostic backend, but is not the default paper-reproduction path.
    """

    if coefficient < 1:
        raise ValueError("coefficient must be positive")
    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive")
    if coloring_backend not in {"gcol-1.4.2", "cp-sat"}:
        raise ValueError("coloring_backend must be gcol-1.4.2 or cp-sat")
    checks = tuple(checks)
    if not checks:
        raise ValueError("at least one check is required")
    validate_commuting_checks(checks)
    bb_data = frozenset(bb_data_qubits)
    bb_checks = frozenset(bb_ancillas)
    if not bb_data or not bb_checks:
        raise ValueError("BB data and ancilla registers must be non-empty")
    if bb_data & bb_checks:
        raise ValueError("BB data and ancilla registers must be disjoint")

    terms: list[tuple[SyndromeCheck, int, CheckTerm, str]] = []
    for check in checks:
        for term_index, term in enumerate(check.terms):
            if term.fixed_time is not None:
                if term.data not in bb_data or term.ancilla not in bb_checks:
                    raise ValueError("fixed BB term lies outside the BB registers")
                phase = "bb"
            elif term.data in bb_data and term.ancilla not in bb_checks:
                phase = "lpu_to_bb"
            elif term.data not in bb_data and term.ancilla in bb_checks:
                phase = "bb_to_lpu"
            elif term.data not in bb_data and term.ancilla not in bb_checks:
                if term.pauli not in {"X", "Z"}:
                    raise ValueError(
                        "internal LPU edge coloring only supports X/Z checks"
                    )
                phase = f"lpu_{term.pauli.lower()}"
            else:
                raise ValueError("unclassified graph-coloring interaction")
            terms.append((check, term_index, term, phase))

    if coloring_backend == "cp-sat" and cp_model is None:
        raise RuntimeError("the cp-sat coloring backend requires OR-Tools")
    model = cp_model.CpModel() if cp_model is not None else None
    started = time.perf_counter()
    colors: dict[tuple[str, int], cp_model.IntVar | int] = {}
    color_degrees: dict[str, int] = {}
    for phase in ("lpu_x", "lpu_z"):
        phase_terms = [item for item in terms if item[3] == phase]
        if not phase_terms:
            raise ValueError(f"graph-coloring phase {phase} is empty")
        degrees: dict[tuple[str, int], int] = defaultdict(int)
        for _check, _term_index, term, _phase in phase_terms:
            degrees[("ancilla", term.ancilla)] += 1
            degrees[("data", term.data)] += 1
        degree = max(degrees.values())
        color_degrees[phase] = degree
        if coloring_backend == "cp-sat":
            if model is None:
                raise AssertionError("cp-sat backend lost its solver")
            incident: dict[tuple[str, int], list[cp_model.IntVar]] = defaultdict(list)
            for phase_index, (check, term_index, term, _phase) in enumerate(phase_terms):
                color = model.new_int_var(
                    0, degree - 1, f"color_{phase}_{phase_index}"
                )
                colors[(check.name, term_index)] = color
                incident[("ancilla", term.ancilla)].append(color)
                incident[("data", term.data)].append(color)
            for group in incident.values():
                if len(group) > 1:
                    model.add_all_different(group)
        else:
            graph = nx.Graph()
            edge_keys: dict[frozenset[int], tuple[str, int]] = {}
            for check, term_index, term, _phase in phase_terms:
                # Physical data/check registers are disjoint.  Integer labels
                # make gcol's line-graph traversal independent of Python's
                # randomized string hash seed, unlike tagged tuple labels.
                endpoints = (term.ancilla, term.data)
                normalized = frozenset(endpoints)
                if normalized in edge_keys:
                    raise ValueError("gcol phase contains a parallel physical edge")
                graph.add_edge(*endpoints)
                edge_keys[normalized] = (check.name, term_index)
            coloring = gcol.edge_coloring(graph)
            if not coloring or max(coloring.values()) + 1 != degree:
                raise RuntimeError(
                    f"gcol did not return the optimal bipartite {degree}-coloring"
                )
            for endpoints, color in coloring.items():
                colors[edge_keys[frozenset(endpoints)]] = int(color)

    x_degree = color_degrees["lpu_x"]
    z_degree = color_degrees["lpu_z"]
    lpu_to_bb_time = 1
    x_start = 2
    z_start = x_start + x_degree
    bb_to_lpu_time = z_start + z_degree
    if bb_to_lpu_time >= coefficient:
        raise ValueError(
            "graph-coloring layers do not fit in the requested cycle coefficient"
        )

    if model is None:
        return _solve_gcol_schedule_finite_fallback(
            checks=checks,
            terms=terms,
            colors=colors,
            coefficient=coefficient,
            x_degree=x_degree,
            z_degree=z_degree,
            lpu_to_bb_time=lpu_to_bb_time,
            x_start=x_start,
            z_start=z_start,
            bb_to_lpu_time=bb_to_lpu_time,
            started=started,
            coloring_backend=coloring_backend,
        )

    fixed_shift = model.new_int_var(0, bb_to_lpu_time, "delta_bb")
    times: dict[tuple[str, int], cp_model.LinearExpr | int] = {}
    phase_rank = {
        "lpu_to_bb": 0,
        "bb": 1,
        "lpu_x": 2,
        "lpu_z": 3,
        "bb_to_lpu": 4,
    }
    for check, term_index, term, phase in terms:
        key = (check.name, term_index)
        if phase == "lpu_to_bb":
            times[key] = lpu_to_bb_time
        elif phase == "bb":
            if term.fixed_time is None:
                raise AssertionError("BB interaction lost its fixed layer")
            times[key] = fixed_shift + term.fixed_time
        elif phase == "lpu_x":
            times[key] = x_start + colors[key]
        elif phase == "lpu_z":
            times[key] = z_start + colors[key]
        else:
            times[key] = bb_to_lpu_time

    by_qubit: dict[tuple[str, int], list[tuple[SyndromeCheck, int, CheckTerm, str]]] = defaultdict(list)
    for item in terms:
        check, _term_index, term, _phase = item
        by_qubit[("ancilla", term.ancilla)].append(item)
        by_qubit[("data", term.data)].append(item)
    for group in by_qubit.values():
        expressions = [times[(check.name, term_index)] for check, term_index, _term, _phase in group]
        if len(expressions) > 1:
            model.add_all_different(expressions)
        for left, right in combinations(group, 2):
            left_check, left_index, _left_term, left_phase = left
            right_check, right_index, _right_term, right_phase = right
            left_time = times[(left_check.name, left_index)]
            right_time = times[(right_check.name, right_index)]
            if phase_rank[left_phase] < phase_rank[right_phase]:
                model.add(left_time < right_time)
            elif phase_rank[right_phase] < phase_rank[left_phase]:
                model.add(right_time < left_time)

    term_index_by_data = {
        check.name: {term.data: index for index, term in enumerate(check.terms)}
        for check in checks
    }
    for pair_index, (left, right) in enumerate(combinations(checks, 2)):
        overlap = sorted(
            data
            for data in set(left.support) & set(right.support)
            if _anticommutes(left.support[data], right.support[data])
        )
        if not overlap:
            continue
        if len(overlap) != 2:
            raise AssertionError("validated overlap changed")
        orientation = model.new_bool_var(f"graph_order_{pair_index}")
        for data in overlap:
            left_time = times[(left.name, term_index_by_data[left.name][data])]
            right_time = times[(right.name, term_index_by_data[right.name][data])]
            model.add(left_time < right_time).only_enforce_if(orientation)
            model.add(left_time > right_time).only_enforce_if(
                orientation.negated()
            )

    # Enforce that a schedule repeated every ``coefficient`` moments cannot
    # overlap a check's measurement/reset lifetime with its next cycle.
    by_physical_ancilla: dict[int, list[cp_model.LinearExpr | int]] = defaultdict(list)
    by_physical_data: dict[int, list[cp_model.LinearExpr | int]] = defaultdict(list)
    for check, term_index, term, _phase in terms:
        by_physical_ancilla[term.ancilla].append(times[(check.name, term_index)])
        by_physical_data[term.data].append(times[(check.name, term_index)])
    for check in checks:
        if check.bell_pair is not None:
            for ancilla in check.bell_pair:
                by_physical_ancilla[ancilla].append(0)
    for ancilla, group in by_physical_ancilla.items():
        minimum = model.new_int_var(0, bb_to_lpu_time, f"graph_amin_{ancilla}")
        maximum = model.new_int_var(0, bb_to_lpu_time, f"graph_amax_{ancilla}")
        model.add_min_equality(minimum, group)
        model.add_max_equality(maximum, group)
        model.add(maximum - minimum + 3 <= coefficient)
    for data, group in by_physical_data.items():
        minimum = model.new_int_var(0, bb_to_lpu_time, f"graph_dmin_{data}")
        maximum = model.new_int_var(0, bb_to_lpu_time, f"graph_dmax_{data}")
        model.add_min_equality(minimum, group)
        model.add_max_equality(maximum, group)
        model.add(maximum - minimum + 1 <= coefficient)

    # "As early as possible": minimize the common shift of the frozen BB
    # layers.  Color labels are physical layer labels, so a deterministic
    # single-worker solve fixes one reproducible optimal coloring.
    model.minimize(fixed_shift)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_seconds)
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    status_code = solver.solve(model)
    status = solver.status_name(status_code)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"graph-coloring schedule is {status}")

    interactions = tuple(
        ScheduledInteraction(
            check=check.name,
            term_index=term_index,
            data=term.data,
            ancilla=term.ancilla,
            pauli=term.pauli,
            time=(
                int(value)
                if isinstance(value, int)
                else int(solver.value(value))
            ),
            fixed=term.fixed_time is not None,
        )
        for check, term_index, term, _phase in terms
        for value in (times[(check.name, term_index)],)
    )
    layer_counts: dict[int, int] = defaultdict(int)
    for interaction in interactions:
        layer_counts[interaction.time] += 1
    backend_is_gcol = coloring_backend == "gcol-1.4.2"
    result = ScheduleResult(
        status=status,
        coefficient=coefficient,
        maximum_interaction_time=bb_to_lpu_time,
        interactions=interactions,
        bell_preparation_times={
            check.name: 0 for check in checks if check.bell_pair is not None
        },
        solve_seconds=time.perf_counter() - started,
        objective_value=solver.objective_value,
        method="graph-coloring",
        evidence_class=(
            "paper-named-gcol-version-window-inferred"
            if backend_is_gcol
            else "paper-algorithm-independent-coloring"
        ),
        solver=(
            "gcol 1.4.2 edge_coloring(strategy=dsatur) + OR-Tools CP-SAT overlap"
            if backend_is_gcol
            else "OR-Tools CP-SAT exact bipartite edge coloring"
        ),
        paper_formulation="Appendix A.5 graph-coloring paragraph",
        details={
            "bb_layer_shift": int(solver.value(fixed_shift)),
            "lpu_x_colors": x_degree,
            "lpu_z_colors": z_degree,
            "lpu_to_bb_time": lpu_to_bb_time,
            "lpu_x_time_range": [x_start, z_start - 1],
            "lpu_z_time_range": [z_start, bb_to_lpu_time - 1],
            "bb_to_lpu_time": bb_to_lpu_time,
            "layer_interaction_counts": dict(sorted(layer_counts.items())),
            "coloring_backend": coloring_backend,
            "gcol_runtime_version": version("gcol") if backend_is_gcol else None,
            "gcol_strategy": "dsatur" if backend_is_gcol else None,
            "version_evidence": (
                "1.4.2 was latest on PyPI from 2025-01-31 through 2025-09-09; "
                "paper does not state its installed version"
                if backend_is_gcol
                else None
            ),
            "unpublished_choice": (
                "graph node/edge insertion order and returned color labels remain "
                "unpublished"
                if backend_is_gcol
                else "deterministic CP-SAT coloring diagnostic"
            ),
        },
    )
    result.validate(checks)
    return result


__all__ = [
    "CheckTerm",
    "ScheduleResult",
    "ScheduledInteraction",
    "SyndromeCheck",
    "solve_graph_coloring_schedule",
    "solve_syndrome_schedule",
    "validate_commuting_checks",
]
