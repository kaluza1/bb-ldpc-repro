"""Stim reconstruction of the paper's long-range BB syndrome circuit.

This is the common physical baseline used before adding an LPU or routing to
nearest-neighbour connectivity.  Check supports and logical observables are
generated from :mod:`bb_code`; the seven interaction layers and staggered
check preparation/measurement are transcribed from Figure 4(b).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import stim

from .bb_code import BBCode
from .choi import ChoiBoundary, build_choi_boundary


# Figure 4(b), ordered by physical timestep.  A/B term indices follow
# A=(1,y,x^3 y^-1) and B=(1,x,x^-1 y^-3).
PAPER_SYNDROME_LAYERS = (
    (("Z", "A", 2),),
    (("X", "A", 0), ("Z", "A", 1)),
    (("X", "B", 0), ("Z", "B", 2)),
    (("X", "B", 2), ("Z", "B", 0)),
    (("X", "B", 1), ("Z", "B", 1)),
    (("X", "A", 2), ("Z", "A", 0)),
    (("X", "A", 1),),
)


def _stim_pauli(
    qubits: int, support: tuple[int, ...], pauli: str
) -> stim.PauliString:
    result = stim.PauliString(qubits)
    for data in support:
        result[data] = pauli
    return result


def code_stabilizers(code: BBCode) -> tuple[stim.PauliString, ...]:
    return tuple(
        _stim_pauli(code.n, support, "X") for support in code.x_check_supports
    ) + tuple(
        _stim_pauli(code.n, support, "Z") for support in code.z_check_supports
    )


def code_logicals_x(code: BBCode) -> tuple[stim.PauliString, ...]:
    return tuple(
        _stim_pauli(code.n, support, "X") for support in code.logical_x_supports
    )


def code_logicals_z(code: BBCode) -> tuple[stim.PauliString, ...]:
    return tuple(
        _stim_pauli(code.n, support, "Z") for support in code.logical_z_supports
    )


def build_code_choi_boundary(code: BBCode) -> ChoiBoundary:
    return build_choi_boundary(
        data_qubits=code.n,
        checks=code_stabilizers(code),
        logical_x=code_logicals_x(code),
        logical_z=code_logicals_z(code),
    )


def check_ancilla(code: BBCode, check_index: int) -> int:
    """Physical check-ancilla id after the data and Choi references."""

    if not 0 <= check_index < code.number_of_checks:
        raise IndexError("check index outside code check register")
    return code.n + code.k + check_index


def _term_offsets(code: BBCode, polynomial_name: str) -> tuple[tuple[int, int], ...]:
    polynomial = code.A if polynomial_name == "A" else code.B
    # The terms have a semantic paper order, not lexicographic order.
    if polynomial_name == "A":
        return ((0, 0), (0, 1), (code.a_right, code.a_up))
    if polynomial_name == "B":
        return ((0, 0), (1, 0), (code.b_right, code.b_up))
    raise ValueError("polynomial_name must be A or B")


def syndrome_layer_interactions(
    code: BBCode,
) -> tuple[tuple[tuple[str, int, int], ...], ...]:
    """Return ``(gate, ancilla, data)`` triples for all seven layers."""

    layers: list[tuple[tuple[str, int, int], ...]] = []
    for layer in PAPER_SYNDROME_LAYERS:
        interactions: list[tuple[str, int, int]] = []
        for check_type, polynomial_name, term_index in layer:
            dx, dy = _term_offsets(code, polynomial_name)[term_index]
            for i in range(code.ell):
                for j in range(code.m):
                    if check_type == "X":
                        local_check = i * code.m + j
                        global_check = local_check
                        block = "L" if polynomial_name == "A" else "R"
                        data = code.data_index(block, i + dx, j + dy)
                        gate = "CX"
                    else:
                        local_check = i * code.m + j
                        global_check = code.cells + local_check
                        # Z support is [B^T | A^T].  With a check at (i,j),
                        # a term (dx,dy) therefore reaches (i-dx,j-dy).
                        block = "R" if polynomial_name == "A" else "L"
                        data = code.data_index(block, i - dx, j - dy)
                        gate = "CZ"
                    interactions.append(
                        (gate, check_ancilla(code, global_check), data)
                    )
        layers.append(tuple(interactions))

    flat = [interaction for layer in layers for interaction in layer]
    if len(flat) != 12 * code.cells:
        raise AssertionError("a BB syndrome cycle must contain 12*ell*m gates")
    if len({(ancilla, data) for _, ancilla, data in flat}) != len(flat):
        raise AssertionError("a BB Tanner edge was scheduled more than once")
    for layer in layers:
        touched = [qubit for _, a, d in layer for qubit in (a, d)]
        if len(touched) != len(set(touched)):
            raise AssertionError("paper syndrome layer contains a collision")
    return tuple(layers)


@dataclass(frozen=True)
class SyndromeRoundRecords:
    """Absolute Stim record positions for one syndrome round."""

    by_check: Mapping[int, int]
    parity_by_check: Mapping[int, tuple[int, ...]]


def _append_check_detectors(
    circuit: stim.Circuit,
    current: Mapping[int, tuple[int, ...]],
    previous: Mapping[int, tuple[int, ...]] | None,
) -> None:
    cursor = circuit.num_measurements
    for check_index in sorted(current):
        records = list(current[check_index])
        if previous is not None:
            records.extend(previous[check_index])
        circuit.append(
            "DETECTOR",
            [stim.target_rec(record - cursor) for record in records],
            (check_index, 0, 0),
        )


def append_noiseless_syndrome_round(
    circuit: stim.Circuit,
    code: BBCode,
    *,
    previous_records: Mapping[int, tuple[int, ...]] | None,
    append_detectors: bool = True,
) -> SyndromeRoundRecords:
    """Append one Figure 4(b) round and its temporal detectors."""

    x_checks = range(code.cells)
    z_checks = range(code.cells, 2 * code.cells)
    z_ancillas = [check_ancilla(code, check) for check in z_checks]
    x_ancillas = [check_ancilla(code, check) for check in x_checks]

    circuit.append("R", z_ancillas)
    circuit.append("H", z_ancillas)
    circuit.append("TICK")
    measurements: dict[int, tuple[int, ...]] = {}
    for layer_index, layer in enumerate(syndrome_layer_interactions(code), start=1):
        if layer_index == 1:
            # X checks are initialized while the first Z-only layer runs.
            circuit.append("R", x_ancillas)
            circuit.append("H", x_ancillas)
        for gate in ("CX", "CZ"):
            targets: list[int] = []
            for candidate, ancilla, data in layer:
                if candidate == gate:
                    targets.extend((ancilla, data))
            if targets:
                circuit.append(gate, targets)
        circuit.append("TICK")
        if layer_index == 7:
            circuit.append("H", z_ancillas)
            before = circuit.num_measurements
            circuit.append("M", z_ancillas)
            for offset, check in enumerate(z_checks):
                measurements[check] = (before + offset,)

    circuit.append("H", x_ancillas)
    before = circuit.num_measurements
    circuit.append("M", x_ancillas)
    for offset, check in enumerate(x_checks):
        measurements[check] = (before + offset,)
    circuit.append("TICK")
    if append_detectors:
        _append_check_detectors(circuit, measurements, previous_records)
    return SyndromeRoundRecords(
        by_check={check: records[0] for check, records in measurements.items()},
        parity_by_check=measurements,
    )


@dataclass(frozen=True)
class MemoryExperiment:
    code: BBCode
    rounds: int
    boundary: ChoiBoundary
    circuit: stim.Circuit

    def validate_noiseless(self, *, shots: int = 8) -> None:
        dets, obs = self.circuit.without_noise().compile_detector_sampler(
            seed=0
        ).sample(shots=shots, separate_observables=True)
        if dets.any() or obs.any():
            raise ValueError(
                "memory experiment is not deterministic without physical noise"
            )

    def metadata(self) -> dict[str, object]:
        return {
            "evidence_class": "paper-specified-plus-deterministic-reconstruction",
            "paper_schedule": "Figure 4(b)",
            "choi_boundary": self.boundary.metadata(),
            "code": self.code.key,
            "rounds": self.rounds,
            "qubits": self.circuit.num_qubits,
            "detectors": self.circuit.num_detectors,
            "logical_observables": self.circuit.num_observables,
            "measurements": self.circuit.num_measurements,
        }


def build_noiseless_memory_experiment(
    code: BBCode, *, rounds: int
) -> MemoryExperiment:
    if rounds < 1:
        raise ValueError("rounds must be positive")
    boundary = build_code_choi_boundary(code)
    circuit = stim.Circuit()
    boundary.append_preparation_to(circuit)
    previous: Mapping[int, tuple[int, ...]] | None = None
    last: SyndromeRoundRecords | None = None
    for _ in range(rounds):
        last = append_noiseless_syndrome_round(
            circuit, code, previous_records=previous
        )
        previous = last.parity_by_check
    if last is None:
        raise AssertionError("positive round count produced no syndrome")
    boundary.append_final_readout_to(circuit, last_check_records=last.by_check)
    result = MemoryExperiment(code, rounds, boundary, circuit)
    result.validate_noiseless()
    return result


__all__ = [
    "MemoryExperiment",
    "PAPER_SYNDROME_LAYERS",
    "SyndromeRoundRecords",
    "append_noiseless_syndrome_round",
    "build_code_choi_boundary",
    "build_noiseless_memory_experiment",
    "check_ancilla",
    "code_logicals_x",
    "code_logicals_z",
    "code_stabilizers",
    "syndrome_layer_interactions",
]
