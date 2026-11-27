"""Independent Choi boundaries for stabilizer-code circuit benchmarks.

The paper benchmarks a code by entangling each encoded logical qubit with a
reference qubit and performing a logical Bell measurement after the noisy
instruction.  This module constructs that boundary directly from stabilizer
and logical generators.  It does not import an upstream qLDPC circuit.

The preparation circuit is noiseless by construction, matching the paper's
error-free initial code-state assumption.  Its inverse is also noiseless and
implements the final logical Bell measurement.  The first ``n-k`` inverse
readout bits are syndrome boundary values; the remaining ``2k`` bits are the
logical Choi observables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import stim


def _symplectic_bits(pauli: stim.PauliString, qubits: int) -> int:
    """Pack X then Z components into one Python integer."""

    xs, zs = pauli.to_numpy()
    value = 0
    for index in range(min(len(xs), qubits)):
        if xs[index]:
            value |= 1 << index
        if zs[index]:
            value |= 1 << (qubits + index)
    return value


def _independent_indices(rows: Sequence[int]) -> tuple[int, ...]:
    """Return a deterministic maximum independent subset over GF(2)."""

    pivots: dict[int, int] = {}
    selected: list[int] = []
    for index, raw in enumerate(rows):
        value = raw
        while value:
            pivot = value.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = value
                selected.append(index)
                break
            value ^= pivots[pivot]
    return tuple(selected)


def _row_relations(
    all_rows: Sequence[int], basis_indices: Sequence[int]
) -> tuple[tuple[int, ...], ...]:
    """Express every row as indices into the selected basis rows."""

    # Entries carry both a vector and its coordinates in the selected basis.
    pivots: dict[int, tuple[int, int]] = {}
    for basis_position, source_index in enumerate(basis_indices):
        value = all_rows[source_index]
        coordinates = 1 << basis_position
        while value:
            pivot = value.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = (value, coordinates)
                break
            reduced, reduced_coordinates = pivots[pivot]
            value ^= reduced
            coordinates ^= reduced_coordinates
        else:
            raise ValueError("basis_indices contains a dependent row")

    relations: list[tuple[int, ...]] = []
    for raw in all_rows:
        value = raw
        coordinates = 0
        while value:
            pivot = value.bit_length() - 1
            try:
                reduced, reduced_coordinates = pivots[pivot]
            except KeyError as exc:
                raise ValueError("stabilizer row lies outside selected span") from exc
            value ^= reduced
            coordinates ^= reduced_coordinates
        relations.append(
            tuple(
                position
                for position in range(len(basis_indices))
                if coordinates >> position & 1
            )
        )
    return tuple(relations)


def _pad(pauli: stim.PauliString, qubits: int) -> stim.PauliString:
    if len(pauli) > qubits:
        raise ValueError("Pauli string is longer than the requested register")
    if len(pauli) == qubits:
        return pauli.copy()
    return pauli + stim.PauliString(qubits - len(pauli))


def _with_reference(
    pauli: stim.PauliString,
    *,
    total_qubits: int,
    reference: int,
    reference_pauli: str,
) -> stim.PauliString:
    result = _pad(pauli, total_qubits)
    result[reference] = reference_pauli
    return result


@dataclass(frozen=True)
class ChoiBoundary:
    """A complete, auditable stabilizer boundary for a code benchmark."""

    data_qubits: int
    logical_qubits: int
    check_count: int
    independent_check_indices: tuple[int, ...]
    check_relations: tuple[tuple[int, ...], ...]
    preparation: stim.Circuit
    inverse_preparation: stim.Circuit
    stabilizers: tuple[stim.PauliString, ...]

    @property
    def reference_qubits(self) -> tuple[int, ...]:
        return tuple(
            range(self.data_qubits, self.data_qubits + self.logical_qubits)
        )

    @property
    def total_qubits(self) -> int:
        return self.data_qubits + self.logical_qubits

    @property
    def syndrome_observations(self) -> int:
        return self.data_qubits - self.logical_qubits

    @property
    def logical_observables(self) -> int:
        return 2 * self.logical_qubits

    def metadata(self) -> dict[str, object]:
        return {
            "evidence_class": "deterministic-reconstruction",
            "paper_method": "Appendix A.7 Choi/Bell-reference experiment",
            "boundary_noise": "none",
            "data_qubits": self.data_qubits,
            "reference_qubits": self.logical_qubits,
            "input_checks": self.check_count,
            "independent_checks": self.syndrome_observations,
            "logical_observables": self.logical_observables,
            "synthesis": "stim.Tableau.from_stabilizers(...).to_circuit(elimination)",
        }

    def append_preparation_to(self, circuit: stim.Circuit) -> None:
        circuit += self.preparation

    def append_final_readout_to(
        self,
        circuit: stim.Circuit,
        *,
        last_check_records: Mapping[int, int] | None = None,
    ) -> None:
        """Append noiseless Bell readout, final detectors, and observables.

        ``last_check_records`` maps each original check index to an absolute
        measurement-record index already present in ``circuit``.  When it is
        supplied, each final syndrome detector closes the temporal detector
        chain against the last noisy check outcome.  Otherwise the final
        syndrome boundary is checked directly against its known +1 value.
        """

        measurements_before = circuit.num_measurements
        circuit += self.inverse_preparation
        circuit.append("M", range(self.total_qubits))
        measurements_after = circuit.num_measurements
        if measurements_after - measurements_before != self.total_qubits:
            raise AssertionError("inverse Choi readout has unexpected measurements")

        independent = len(self.independent_check_indices)
        for check_index, relation in enumerate(self.check_relations):
            targets = [
                stim.target_rec(
                    measurements_before + basis_position - measurements_after
                )
                for basis_position in relation
            ]
            if last_check_records is not None:
                try:
                    previous = last_check_records[check_index]
                except KeyError as exc:
                    raise ValueError(
                        f"missing last record for check {check_index}"
                    ) from exc
                targets.append(stim.target_rec(previous - measurements_after))
            # Redundant identity checks have an empty relation and need no
            # detector unless they close a measured temporal chain.
            if targets:
                circuit.append("DETECTOR", targets, (check_index, 0, 1))

        for logical_index in range(self.logical_observables):
            record = measurements_before + independent + logical_index
            circuit.append(
                "OBSERVABLE_INCLUDE",
                [stim.target_rec(record - measurements_after)],
                logical_index,
            )


def build_choi_boundary(
    *,
    data_qubits: int,
    checks: Sequence[stim.PauliString],
    logical_x: Sequence[stim.PauliString],
    logical_z: Sequence[stim.PauliString],
) -> ChoiBoundary:
    """Build a pure encoded-Bell state and its inverse measurement circuit."""

    if data_qubits < 1:
        raise ValueError("data_qubits must be positive")
    if len(logical_x) != len(logical_z):
        raise ValueError("logical_x and logical_z must have the same length")
    logical_qubits = len(logical_x)
    if not 0 <= logical_qubits <= data_qubits:
        raise ValueError("invalid logical-qubit count")
    if not checks and logical_qubits != data_qubits:
        raise ValueError("checks are required for a nontrivial stabilizer code")

    padded_checks = tuple(_pad(check, data_qubits) for check in checks)
    check_rows = tuple(
        _symplectic_bits(check, data_qubits) for check in padded_checks
    )
    basis_indices = _independent_indices(check_rows)
    expected_rank = data_qubits - logical_qubits
    if len(basis_indices) != expected_rank:
        raise ValueError(
            f"check rank is {len(basis_indices)}, expected n-k={expected_rank}"
        )
    relations = _row_relations(check_rows, basis_indices)

    total_qubits = data_qubits + logical_qubits
    stabilizers: list[stim.PauliString] = [
        _pad(padded_checks[index], total_qubits) for index in basis_indices
    ]
    for logical_index, logical in enumerate(logical_x):
        stabilizers.append(
            _with_reference(
                logical,
                total_qubits=total_qubits,
                reference=data_qubits + logical_index,
                reference_pauli="X",
            )
        )
    for logical_index, logical in enumerate(logical_z):
        stabilizers.append(
            _with_reference(
                logical,
                total_qubits=total_qubits,
                reference=data_qubits + logical_index,
                reference_pauli="Z",
            )
        )
    if len(stabilizers) != total_qubits:
        raise AssertionError("Choi stabilizers do not specify a pure state")

    tableau = stim.Tableau.from_stabilizers(stabilizers)
    preparation = tableau.to_circuit("elimination")
    inverse = preparation.inverse()
    return ChoiBoundary(
        data_qubits=data_qubits,
        logical_qubits=logical_qubits,
        check_count=len(checks),
        independent_check_indices=basis_indices,
        check_relations=relations,
        preparation=preparation,
        inverse_preparation=inverse,
        stabilizers=tuple(stabilizers),
    )


__all__ = ["ChoiBoundary", "build_choi_boundary"]
