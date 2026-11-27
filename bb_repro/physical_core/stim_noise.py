"""Auditable Stim noise insertion for the reconstructed physical circuits.

The paper-specified part of this module implements the circuit noise model in
Sec. 2.6: preparation and measurement failure probability ``p``, independent
idle X/Y/Z probabilities ``p/3``, and the 15 non-identity CNOT Pauli outcomes
with probability ``p/15`` each.

The paper does not specify CZ, SWAP, CXSWAP, or CZSWAP fault channels.  The
explicit reconstruction policy used here treats each named macro as one fault
location and inserts one ``DEPOLARIZE2(p)`` after its ideal action.  This is an
extension, not a claim about the unpublished paper circuits.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TypeVar

import stim

from .failure_model import equal_q_probability


class NoiseEvidence(str, Enum):
    PAPER_SPECIFIED = "paper-specified"
    RECONSTRUCTION_EXTENSION = "reconstruction-extension"


@dataclass(frozen=True)
class TwoQubitMacroNoisePolicy:
    """Ideal macro semantics and its post-gate physical noise convention."""

    gate: str
    evidence: NoiseEvidence
    ideal_action: str
    swaps_logical_positions: bool
    noise_instruction: str = "DEPOLARIZE2"
    noise_placement: str = "after-ideal-macro"
    fault_locations_per_pair: int = 1
    channel_description: str = (
        "15 non-identity two-qubit Pauli outcomes, each with probability p/15"
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "gate": self.gate,
            "evidence_class": self.evidence.value,
            "ideal_action": self.ideal_action,
            "swaps_logical_positions": self.swaps_logical_positions,
            "noise_instruction": self.noise_instruction,
            "noise_placement": self.noise_placement,
            "fault_locations_per_pair": self.fault_locations_per_pair,
            "channel_description": self.channel_description,
        }


TWO_QUBIT_MACRO_POLICIES: Mapping[str, TwoQubitMacroNoisePolicy] = (
    MappingProxyType(
        {
            "CX": TwoQubitMacroNoisePolicy(
                gate="CX",
                evidence=NoiseEvidence.PAPER_SPECIFIED,
                ideal_action="CX(first control, second target)",
                swaps_logical_positions=False,
            ),
            "CZ": TwoQubitMacroNoisePolicy(
                gate="CZ",
                evidence=NoiseEvidence.RECONSTRUCTION_EXTENSION,
                ideal_action="CZ(first, second)",
                swaps_logical_positions=False,
            ),
            "SWAP": TwoQubitMacroNoisePolicy(
                gate="SWAP",
                evidence=NoiseEvidence.RECONSTRUCTION_EXTENSION,
                ideal_action="SWAP(first, second)",
                swaps_logical_positions=True,
            ),
            "CXSWAP": TwoQubitMacroNoisePolicy(
                gate="CXSWAP",
                evidence=NoiseEvidence.RECONSTRUCTION_EXTENSION,
                ideal_action=(
                    "CX(first control, second target), then SWAP(first, second)"
                ),
                swaps_logical_positions=True,
            ),
            "CZSWAP": TwoQubitMacroNoisePolicy(
                gate="CZSWAP",
                evidence=NoiseEvidence.RECONSTRUCTION_EXTENSION,
                ideal_action="CZ(first, second), then SWAP(first, second)",
                swaps_logical_positions=True,
            ),
        }
    )
)


_Token = TypeVar("_Token", bound=Hashable)


def update_physical_to_logical_placement(
    placement: Mapping[int, _Token],
    gate: str,
    first_wire: int,
    second_wire: int,
) -> dict[int, _Token]:
    """Return layout after an ideal named macro without mutating ``placement``.

    The mapping convention is explicitly ``physical Stim wire -> logical
    token``.  Stim wire numbers never move.  SWAP-containing macros exchange
    the logical tokens on the two physical wires *after* the entangling part
    of a fused macro.  CX and CZ leave the placement unchanged.
    """

    normalized_gate = str(gate).upper()
    try:
        policy = TWO_QUBIT_MACRO_POLICIES[normalized_gate]
    except KeyError as error:
        raise ValueError(f"unsupported two-qubit macro {gate!r}") from error
    if first_wire == second_wire:
        raise ValueError("a two-qubit macro requires two distinct physical wires")
    if first_wire not in placement or second_wire not in placement:
        raise KeyError("both physical wires must be present in placement")

    updated = dict(placement)
    if policy.swaps_logical_positions:
        updated[first_wire], updated[second_wire] = (
            updated[second_wire],
            updated[first_wire],
        )
    return updated


@dataclass(frozen=True)
class StimNoiseMetadata:
    physical_error_rate: float
    equal_q_pauli_probability: float
    idle_qubits: tuple[int, ...]
    location_counts: Mapping[str, int]
    inserted_instruction_counts: Mapping[str, int]
    tick_delimited_moments: int
    final_unterminated_moment_noised: bool
    input_repeat_blocks_flattened: bool
    noiseless_moments: tuple[int, ...] = ()
    idle_eligible_qubits_by_moment: Mapping[int, tuple[int, ...]] = (
        field(default_factory=lambda: MappingProxyType({}))
    )
    noiseless_idle_moments: tuple[int, ...] = ()

    @property
    def paper_specified_locations(self) -> int:
        return sum(
            self.location_counts.get(name, 0)
            for name in ("preparation", "measurement", "idle", "CX")
        )

    @property
    def reconstruction_extension_locations(self) -> int:
        return sum(
            self.location_counts.get(name, 0)
            for name in ("CZ", "SWAP", "CXSWAP", "CZSWAP")
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "physical_error_rate": self.physical_error_rate,
            "fault_probabilities": {
                "preparation_orthogonal_state": self.physical_error_rate,
                "measurement_outcome_flip": self.physical_error_rate,
                "each_idle_pauli": self.physical_error_rate / 3,
                "each_two_qubit_nonidentity_pauli": (
                    self.equal_q_pauli_probability
                ),
            },
            "idle_qubits": list(self.idle_qubits),
            "idle_eligible_qubits_by_moment": {
                str(moment): list(qubits)
                for moment, qubits in self.idle_eligible_qubits_by_moment.items()
            },
            "noiseless_idle_moments": list(self.noiseless_idle_moments),
            "idle_semantics": (
                "one DEPOLARIZE1(p) on each eligible qubit not targeted by a "
                "physical operation in each TICK-delimited moment; moment "
                "overrides model active preparation-to-measurement lifetimes"
            ),
            "location_counts": dict(self.location_counts),
            "inserted_instruction_counts": dict(self.inserted_instruction_counts),
            "paper_specified_locations": self.paper_specified_locations,
            "reconstruction_extension_locations": (
                self.reconstruction_extension_locations
            ),
            "tick_delimited_moments": self.tick_delimited_moments,
            "final_unterminated_moment_noised": (
                self.final_unterminated_moment_noised
            ),
            "input_repeat_blocks_flattened": self.input_repeat_blocks_flattened,
            "noiseless_moments": list(self.noiseless_moments),
            "placement_convention": "physical Stim wire -> logical token",
            "fused_macro_location_rule": (
                "one post-ideal DEPOLARIZE2(p) location per named macro pair; "
                "no decomposition-level fault locations are added"
            ),
            "two_qubit_macro_policies": {
                name: policy.to_dict()
                for name, policy in TWO_QUBIT_MACRO_POLICIES.items()
            },
        }


@dataclass(frozen=True)
class NoisyStimCircuit:
    circuit: stim.Circuit
    metadata: StimNoiseMetadata


class StimNoiseInsertionError(ValueError):
    """Raised when an input cannot be interpreted as an ideal supported circuit."""


_PREPARATION_ERROR_GATE = {
    "R": "X_ERROR",   # flip |0> to |1>
    "RX": "Z_ERROR",  # flip |+> to |->
    "RY": "Z_ERROR",  # flip |+i> to |-i>
}
_MEASUREMENT_GATES = frozenset({"M", "MX", "MY"})
_MEASURE_RESET_GATES = {
    "MR": "X_ERROR",
    "MRX": "Z_ERROR",
    "MRY": "Z_ERROR",
}
_ANNOTATIONS = frozenset(
    {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
)
_EXPLICIT_IDLE_GATES = frozenset({"I", "II"})
_LOCATION_NAMES = (
    "preparation",
    "measurement",
    "idle",
    "CX",
    "CZ",
    "SWAP",
    "CXSWAP",
    "CZSWAP",
    "classical_feedback",
    "noiseless_single_qubit_unitary",
)


def _has_repeat_block(circuit: stim.Circuit) -> bool:
    for operation in circuit:
        if isinstance(operation, stim.CircuitRepeatBlock):
            return True
    return False


def _plain_qubit_targets(
    targets: Sequence[stim.GateTarget],
) -> list[int]:
    return [target.value for target in targets if target.is_qubit_target]


def _measurement_is_ideal(instruction: stim.CircuitInstruction) -> bool:
    arguments = instruction.gate_args_copy()
    return not arguments or all(argument == 0.0 for argument in arguments)


def _normalize_qubits(
    values: Sequence[int],
    *,
    name: str,
    circuit_qubits: int,
) -> tuple[int, ...]:
    qubits = tuple(values)
    if any(isinstance(qubit, bool) or not isinstance(qubit, int) for qubit in qubits):
        raise TypeError(f"{name} must contain integers")
    if len(set(qubits)) != len(qubits):
        raise ValueError(f"{name} must not contain duplicates")
    normalized = tuple(sorted(qubits))
    if any(qubit < 0 or qubit >= circuit_qubits for qubit in normalized):
        raise ValueError(f"{name} must contain valid circuit qubit indices")
    return normalized


def normalize_idle_eligibility(
    circuit: stim.Circuit,
    *,
    idle_qubits: Sequence[int] | None,
    idle_eligible_qubits_by_moment: Mapping[int, Sequence[int]] | None,
) -> tuple[tuple[int, ...], Mapping[int, tuple[int, ...]]]:
    """Validate the default and moment-specific implicit-idle universes."""

    default = (
        tuple(range(circuit.num_qubits))
        if idle_qubits is None
        else _normalize_qubits(
            idle_qubits,
            name="idle_qubits",
            circuit_qubits=circuit.num_qubits,
        )
    )
    if idle_eligible_qubits_by_moment is None:
        return default, MappingProxyType({})
    if not isinstance(idle_eligible_qubits_by_moment, Mapping):
        raise TypeError("idle_eligible_qubits_by_moment must be a mapping")
    default_set = frozenset(default)
    overrides: dict[int, tuple[int, ...]] = {}
    for moment, values in idle_eligible_qubits_by_moment.items():
        if isinstance(moment, bool) or not isinstance(moment, int):
            raise TypeError("idle eligibility moment indices must be integers")
        if moment < 0:
            raise ValueError("idle eligibility moment indices must be non-negative")
        normalized = _normalize_qubits(
            values,
            name=f"idle eligibility for moment {moment}",
            circuit_qubits=circuit.num_qubits,
        )
        if not frozenset(normalized).issubset(default_set):
            raise ValueError(
                "moment-specific idle eligibility must be a subset of idle_qubits"
            )
        overrides[moment] = normalized
    return default, MappingProxyType(dict(sorted(overrides.items())))


def active_lifetime_idle_eligibility(
    circuit: stim.Circuit,
    *,
    physical_qubits: Sequence[int],
    initially_active_qubits: Sequence[int],
) -> Mapping[int, tuple[int, ...]]:
    """Infer per-moment idle eligibility from reset-to-measure lifetimes.

    Persistent data qubits are supplied in ``initially_active_qubits``.  Other
    physical qubits become eligible when reset and cease being eligible after
    destructive measurement.  The returned mapping has one entry for every
    physical TICK-delimited moment and can be passed directly to either noise
    injector.  This changes only implicit idle locations; gate noise remains
    controlled by the circuit operations themselves.
    """

    if not isinstance(circuit, stim.Circuit):
        raise TypeError("circuit must be a stim.Circuit")
    physical = _normalize_qubits(
        physical_qubits,
        name="physical_qubits",
        circuit_qubits=circuit.num_qubits,
    )
    initially_active = _normalize_qubits(
        initially_active_qubits,
        name="initially_active_qubits",
        circuit_qubits=circuit.num_qubits,
    )
    physical_set = frozenset(physical)
    if not frozenset(initially_active).issubset(physical_set):
        raise ValueError("initially_active_qubits must be a subset of physical_qubits")

    alive = set(initially_active)
    eligible = set(alive)
    by_moment: dict[int, tuple[int, ...]] = {}
    moment = 0
    physical_operation_since_tick = False
    for operation in circuit.flattened():
        if not isinstance(operation, stim.CircuitInstruction):
            raise AssertionError("flattened Stim circuit unexpectedly contains a repeat")
        name = operation.name
        if name == "TICK":
            by_moment[moment] = tuple(sorted(eligible))
            moment += 1
            eligible = set(alive)
            physical_operation_since_tick = False
            continue
        if name in _ANNOTATIONS or name == "MPAD":
            continue
        operation_targets = operation.targets_copy()
        if name in TWO_QUBIT_MACRO_POLICIES:
            physical_targets: set[int] = set()
            for offset in range(0, len(operation_targets), 2):
                first, second = operation_targets[offset : offset + 2]
                if first.is_qubit_target and second.is_qubit_target:
                    physical_targets.update((first.value, second.value))
            targets = physical_targets & physical_set
        else:
            targets = set(_plain_qubit_targets(operation_targets)) & physical_set
        if not targets:
            continue
        physical_operation_since_tick = True
        eligible.update(targets)
        if name in _PREPARATION_ERROR_GATE:
            alive.update(targets)
        elif name in _MEASUREMENT_GATES:
            inactive = targets - alive
            if inactive:
                raise ValueError(
                    f"measurement targets inactive physical qubits {sorted(inactive)}"
                )
            alive.difference_update(targets)
        elif name in _MEASURE_RESET_GATES:
            alive.update(targets)
        else:
            inactive = targets - alive
            if inactive:
                raise ValueError(
                    f"{name} targets inactive physical qubits {sorted(inactive)}"
                )
    if physical_operation_since_tick:
        by_moment[moment] = tuple(sorted(eligible))
    return MappingProxyType(by_moment)


def inject_stim_noise(
    circuit: stim.Circuit,
    physical_error_rate: float,
    *,
    idle_qubits: Sequence[int] | None = None,
    idle_eligible_qubits_by_moment: Mapping[int, Sequence[int]] | None = None,
    noiseless_idle_moments: Sequence[int] = (),
    noiseless_moments: Sequence[int] = (),
) -> NoisyStimCircuit:
    """Insert paper noise and explicitly classified macro-extension noise.

    Time is inferred from ``TICK``.  Before each TICK, every configured idle
    qubit not targeted in that moment receives ``DEPOLARIZE1(p)``.  A final
    moment containing physical operations is also flushed when the input does
    not end in TICK.  Annotations do not create activity or time.

    Repeat blocks are flattened before insertion so activity at iteration
    boundaries is unambiguous.  At ``p=0`` the original circuit structure is
    returned byte-for-byte equivalent, while metadata still counts candidate
    fault locations.
    """

    if not isinstance(circuit, stim.Circuit):
        raise TypeError("circuit must be a stim.Circuit")
    q = equal_q_probability(physical_error_rate)
    p = q * 15

    normalized_idle_qubits, normalized_idle_eligibility = (
        normalize_idle_eligibility(
            circuit,
            idle_qubits=idle_qubits,
            idle_eligible_qubits_by_moment=idle_eligible_qubits_by_moment,
        )
    )

    had_repeat_blocks = _has_repeat_block(circuit)
    flattened = circuit.flattened()
    noiseless_values = tuple(noiseless_moments)
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in noiseless_values
    ):
        raise TypeError("noiseless_moments must contain integers")
    if len(set(noiseless_values)) != len(noiseless_values):
        raise ValueError("noiseless_moments must not contain duplicates")
    if any(value < 0 for value in noiseless_values):
        raise ValueError("noiseless_moments must be non-negative")
    normalized_noiseless = tuple(sorted(noiseless_values))
    noiseless_set = frozenset(normalized_noiseless)
    noiseless_idle_values = tuple(noiseless_idle_moments)
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in noiseless_idle_values
    ):
        raise TypeError("noiseless_idle_moments must contain integers")
    if len(set(noiseless_idle_values)) != len(noiseless_idle_values):
        raise ValueError("noiseless_idle_moments must not contain duplicates")
    if any(value < 0 for value in noiseless_idle_values):
        raise ValueError("noiseless_idle_moments must be non-negative")
    normalized_noiseless_idle = tuple(sorted(noiseless_idle_values))
    noiseless_idle_set = frozenset(normalized_noiseless_idle)
    output = stim.Circuit()
    active_qubits: set[int] = set()
    physical_operation_since_tick = False
    locations: Counter[str] = Counter()
    inserted: Counter[str] = Counter()
    tick_moments = 0
    moment_index = 0

    def append_noise(name: str, targets: Sequence[int], probability: float) -> None:
        if p == 0.0 or not targets:
            return
        output.append(name, targets, probability)
        inserted[name] += 1

    def flush_idle_moment() -> None:
        eligible = normalized_idle_eligibility.get(
            moment_index, normalized_idle_qubits
        )
        idle = [
            qubit
            for qubit in eligible
            if qubit not in active_qubits
        ]
        locations["idle"] += len(idle)
        append_noise("DEPOLARIZE1", idle, p)

    for operation in flattened:
        if not isinstance(operation, stim.CircuitInstruction):
            raise AssertionError("flattened Stim circuit unexpectedly contains a repeat")
        name = operation.name
        targets = operation.targets_copy()

        if name == "TICK":
            if (
                moment_index not in noiseless_set
                and moment_index not in noiseless_idle_set
            ):
                flush_idle_moment()
            output.append(operation)
            tick_moments += 1
            moment_index += 1
            active_qubits.clear()
            physical_operation_since_tick = False
            continue

        if name in _ANNOTATIONS:
            output.append(operation)
            continue
        if name == "MPAD":
            # A synthetic record bit is not a physical measurement location.
            output.append(operation)
            continue

        gate_data = stim.gate_data(name)
        physical_pair_targets: list[int] | None = None
        feedback_pairs = 0
        if name in TWO_QUBIT_MACRO_POLICIES:
            if len(targets) % 2:
                raise StimNoiseInsertionError(f"{name} has an odd target count")
            physical_pair_targets = []
            for offset in range(0, len(targets), 2):
                first, second = targets[offset : offset + 2]
                if first.is_qubit_target and second.is_qubit_target:
                    physical_pair_targets.extend((first.value, second.value))
                else:
                    if name not in {"CX", "CZ"}:
                        raise StimNoiseInsertionError(
                            f"non-qubit targets are unsupported for {name}"
                        )
                    feedback_pairs += 1
            locations["classical_feedback"] += feedback_pairs
            qubit_targets = physical_pair_targets
            if not physical_pair_targets:
                # A record/sweep-controlled Pauli is a software-frame update.
                # It consumes neither a physical fault location nor a moment.
                output.append(operation)
                continue
        else:
            qubit_targets = _plain_qubit_targets(targets)
        active_qubits.update(qubit_targets)
        physical_operation_since_tick = True

        if moment_index in noiseless_set:
            output.append(operation)
            continue

        if name in _PREPARATION_ERROR_GATE:
            if operation.gate_args_copy():
                raise StimNoiseInsertionError(f"unexpected arguments on reset {name}")
            output.append(operation)
            locations["preparation"] += len(qubit_targets)
            append_noise(_PREPARATION_ERROR_GATE[name], qubit_targets, p)
            continue

        if name in _MEASUREMENT_GATES:
            if not _measurement_is_ideal(operation):
                raise StimNoiseInsertionError(
                    f"input measurement {name} already has nonzero noise"
                )
            locations["measurement"] += len(qubit_targets)
            if p == 0.0:
                output.append(operation)
            else:
                output.append(name, targets, p)
                inserted["measurement_probability_argument"] += 1
            continue

        if name in _MEASURE_RESET_GATES:
            if not _measurement_is_ideal(operation):
                raise StimNoiseInsertionError(
                    f"input measure-reset {name} already has nonzero noise"
                )
            locations["measurement"] += len(qubit_targets)
            locations["preparation"] += len(qubit_targets)
            if p == 0.0:
                output.append(operation)
            else:
                output.append(name, targets, p)
                inserted["measurement_probability_argument"] += 1
            append_noise(_MEASURE_RESET_GATES[name], qubit_targets, p)
            continue

        # Stim classifies ideal M/MR as noisy-capable gates because they accept
        # a parenthesized flip probability.  They were validated above; all
        # remaining noisy gates represent pre-existing noise and are rejected.
        if gate_data.is_noisy_gate:
            raise StimNoiseInsertionError(
                f"input must be ideal; existing noisy instruction {name!r} found"
            )

        if name in _EXPLICIT_IDLE_GATES:
            output.append(operation)
            locations["idle"] += len(qubit_targets)
            append_noise("DEPOLARIZE1", qubit_targets, p)
            continue

        if name in TWO_QUBIT_MACRO_POLICIES:
            output.append(operation)
            if physical_pair_targets is None:
                raise AssertionError("two-qubit targets were not classified")
            locations[name] += len(physical_pair_targets) // 2
            append_noise("DEPOLARIZE2", physical_pair_targets, p)
            continue

        if gate_data.produces_measurements or gate_data.is_reset:
            raise StimNoiseInsertionError(
                f"physical preparation/measurement gate {name!r} is unsupported"
            )
        if gate_data.is_two_qubit_gate:
            raise StimNoiseInsertionError(
                f"two-qubit gate {name!r} has no declared noise policy"
            )
        if gate_data.is_unitary:
            output.append(operation)
            locations["noiseless_single_qubit_unitary"] += len(qubit_targets)
            continue

        raise StimNoiseInsertionError(
            f"instruction {name!r} is neither an annotation nor a supported physical gate"
        )

    final_moment_noised = (
        physical_operation_since_tick and moment_index not in noiseless_set
    )
    if final_moment_noised and moment_index not in noiseless_idle_set:
        flush_idle_moment()
    if normalized_noiseless and normalized_noiseless[-1] > moment_index:
        raise ValueError("noiseless_moments references a moment outside circuit")
    if normalized_noiseless_idle and normalized_noiseless_idle[-1] > moment_index:
        raise ValueError(
            "noiseless_idle_moments references a moment outside circuit"
        )
    if normalized_idle_eligibility and max(normalized_idle_eligibility) > moment_index:
        raise ValueError(
            "idle_eligible_qubits_by_moment references a moment outside circuit"
        )

    complete_locations = MappingProxyType(
        {name: int(locations[name]) for name in _LOCATION_NAMES}
    )
    complete_inserted = MappingProxyType(
        {name: int(count) for name, count in sorted(inserted.items())}
    )
    metadata = StimNoiseMetadata(
        physical_error_rate=p,
        equal_q_pauli_probability=q,
        idle_qubits=normalized_idle_qubits,
        location_counts=complete_locations,
        inserted_instruction_counts=complete_inserted,
        tick_delimited_moments=tick_moments,
        final_unterminated_moment_noised=final_moment_noised,
        input_repeat_blocks_flattened=had_repeat_blocks and p != 0.0,
        noiseless_moments=normalized_noiseless,
        idle_eligible_qubits_by_moment=normalized_idle_eligibility,
        noiseless_idle_moments=normalized_noiseless_idle,
    )
    if p == 0.0:
        return NoisyStimCircuit(circuit=circuit.copy(), metadata=metadata)
    return NoisyStimCircuit(circuit=output, metadata=metadata)


def retarget_physical_noise_probability(
    circuit: stim.Circuit, physical_error_rate: float
) -> stim.Circuit:
    """Retarget a materialized physical-noise template to another ``p``.

    This operates only on the channels emitted by :func:`inject_stim_noise`:
    preparation ``X/Y/Z_ERROR``, measurement flip arguments, and
    ``DEPOLARIZE1/2``.  Boundary measurements without a probability argument
    remain noiseless, so an expensive routed body can be reused at several
    physical error rates without rerunning the router.
    """

    p = float(physical_error_rate)
    if not 0.0 <= p <= 1.0:
        raise ValueError("physical_error_rate must be in [0, 1]")
    output = stim.Circuit()
    error_gates = frozenset(
        {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"}
    )
    measurement_gates = frozenset({"M", "MX", "MY", "MR", "MRX", "MRY"})
    for operation in circuit:
        if isinstance(operation, stim.CircuitRepeatBlock):
            raise StimNoiseInsertionError(
                "retargeting requires a flattened materialized circuit"
            )
        if not isinstance(operation, stim.CircuitInstruction):
            raise AssertionError("unexpected Stim circuit operation")
        name = operation.name
        arguments = operation.gate_args_copy()
        if name in error_gates:
            if len(arguments) != 1:
                raise StimNoiseInsertionError(
                    f"physical noise gate {name} must have one probability"
                )
            output.append(
                name,
                operation.targets_copy(),
                p,
                tag=operation.tag,
            )
        elif name in measurement_gates and arguments:
            if len(arguments) != 1:
                raise StimNoiseInsertionError(
                    f"measurement gate {name} has unsupported arguments"
                )
            output.append(
                name,
                operation.targets_copy(),
                p,
                tag=operation.tag,
            )
        else:
            output.append(operation)
    return output


__all__ = [
    "active_lifetime_idle_eligibility",
    "NoiseEvidence",
    "NoisyStimCircuit",
    "StimNoiseInsertionError",
    "StimNoiseMetadata",
    "TWO_QUBIT_MACRO_POLICIES",
    "TwoQubitMacroNoisePolicy",
    "inject_stim_noise",
    "normalize_idle_eligibility",
    "retarget_physical_noise_probability",
    "update_physical_to_logical_placement",
]
