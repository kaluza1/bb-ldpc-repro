"""Choi boundary specialized to a destructive logical Pauli measurement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import stim

from .bb_code import BBCode
from .bb_stim import code_logicals_x, code_logicals_z, code_stabilizers
from .choi import ChoiBoundary, build_choi_boundary


def hermitian_product(paulis: Sequence[stim.PauliString]) -> stim.PauliString:
    """Multiply Pauli supports while choosing an explicitly positive sign."""

    if not paulis:
        raise ValueError("at least one Pauli is required")
    width = max(map(len, paulis))
    result = stim.PauliString(width)
    for qubit in range(width):
        x = False
        z = False
        for pauli in paulis:
            if qubit >= len(pauli):
                continue
            value = pauli[qubit]
            x ^= value in (1, 2)  # X or Y
            z ^= value in (2, 3)  # Y or Z
        result[qubit] = "Y" if x and z else "X" if x else "Z" if z else "I"
    return result


@dataclass(frozen=True)
class SingleLogicalMeasurementBoundary:
    """Initial +1 eigenstate, 22 preserved Choi values, and one M result."""

    code: BBCode
    logical_index: int
    logical_pauli: str
    measured_logical: stim.PauliString
    base: ChoiBoundary

    @property
    def logical_observables(self) -> int:
        return 2 * (self.code.k - 1) + 1

    def append_preparation_to(self, circuit: stim.Circuit) -> None:
        self.base.append_preparation_to(circuit)

    def append_final_readout_to(
        self,
        circuit: stim.Circuit,
        *,
        last_original_check_records: Mapping[int, Sequence[int]] | None,
        logical_measurement_records: Sequence[int],
    ) -> None:
        """Append the noiseless destructive readout and closing detectors.

        ``last_original_check_records`` maps each original BB check index to
        the absolute measurement-record indices that must be XORed against
        this boundary's own stabilizer reconstruction to keep the detector
        local: typically one record from the pre-correction ``returned``
        syndrome round, plus any Step-4 tracked-correction edge records whose
        parity flips that check.  Without it, each detector depends only on
        ``check_relations``, which reconstructs the stabilizer eigenvalue from
        this boundary's own destructive measurement and is therefore
        deterministically zero on its own -- but its fault sensitivity then
        spans every gate that ever touched the qubits in that stabilizer's
        support, back to their last physical reset, instead of just the gap
        since the last local check measurement.
        """

        if not logical_measurement_records:
            raise ValueError("logical measurement parity cannot be empty")
        before = circuit.num_measurements
        circuit += self.base.inverse_preparation
        circuit.append("M", range(self.base.total_qubits))
        after = circuit.num_measurements
        independent = len(self.base.independent_check_indices)

        # The extra check was appended after all BB checks, so deterministic
        # elimination selects it as the last independent check generator.
        measured_check_index = self.code.number_of_checks
        measured_relation = self.base.check_relations[measured_check_index]
        if measured_relation != (independent - 1,):
            raise AssertionError("measured logical is not the final check basis row")

        for check_index in range(self.code.number_of_checks):
            targets = [
                stim.target_rec(before + position - after)
                for position in self.base.check_relations[check_index]
            ]
            if last_original_check_records is not None:
                targets.extend(
                    stim.target_rec(record - after)
                    for record in last_original_check_records[check_index]
                )
            circuit.append("DETECTOR", targets, (check_index, 0, 2))

        # The projected final eigenvalue must agree with the recorded surgery
        # outcome.  This is a detector; the outcome against the known initial
        # +1 eigenvalue is separately the first logical observable.
        circuit.append(
            "DETECTOR",
            [stim.target_rec(before + independent - 1 - after)]
            + [stim.target_rec(record - after) for record in logical_measurement_records],
            (self.code.number_of_checks, 0, 2),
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
            "paper_method": (
                "Appendix A.7: measured logical initialized in a +1 eigenstate"
            ),
            "code": self.code.key,
            "measured_logical_index": self.logical_index + 1,
            "measured_pauli": self.logical_pauli,
            "reference_qubits": self.code.k - 1,
            "logical_observables": self.logical_observables,
        }


def build_single_logical_measurement_boundary(
    code: BBCode, *, logical_index: int = 0, pauli: str = "Y"
) -> SingleLogicalMeasurementBoundary:
    """Build the paper's 23-logical benchmark boundary for X/Y/Z on one qubit."""

    if not 0 <= logical_index < code.k:
        raise IndexError("logical_index outside encoded register")
    normalized = pauli.upper()
    if normalized not in {"X", "Y", "Z"}:
        raise ValueError("pauli must be X, Y, or Z")
    logical_x = code_logicals_x(code)
    logical_z = code_logicals_z(code)
    factors = (
        (logical_x[logical_index],)
        if normalized == "X"
        else (logical_z[logical_index],)
        if normalized == "Z"
        else (logical_x[logical_index], logical_z[logical_index])
    )
    measured = hermitian_product(factors)
    remaining = tuple(index for index in range(code.k) if index != logical_index)
    base = build_choi_boundary(
        data_qubits=code.n,
        checks=code_stabilizers(code) + (measured,),
        logical_x=tuple(logical_x[index] for index in remaining),
        logical_z=tuple(logical_z[index] for index in remaining),
    )
    return SingleLogicalMeasurementBoundary(
        code=code,
        logical_index=logical_index,
        logical_pauli=normalized,
        measured_logical=measured,
        base=base,
    )


__all__ = [
    "SingleLogicalMeasurementBoundary",
    "build_single_logical_measurement_boundary",
    "hermitian_product",
]
