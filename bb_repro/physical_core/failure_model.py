"""Failure model transcribed from Tour de Gross, arXiv:2506.03094v1.

This module contains only quantities fixed by Sec. 2.6, App. A.7, and
Table 6 of the paper.  In particular, it does not invent failure-spectrum
fits for the two-gross in-module (M) or inter-module (C) measurements.

The paper first specifies a circuit-level noise model whose elementary
faults occur with probabilities that are integer multiples of ``p / 15``.
For failure-spectrum sampling it replaces an event of probability
``m * p / 15`` by ``m`` independent, identical binary fault columns, each
with probability ``q = p / 15``.  This replacement agrees with the original
event to first order in ``p``; it is not an exact finite-p channel identity.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import math
from types import MappingProxyType
from typing import TypeAlias


PAPER_DENOMINATOR = 15
SINGLE_QUBIT_PAULIS = ("X", "Y", "Z")
TWO_QUBIT_PAULIS = tuple(
    left + right
    for left in "IXYZ"
    for right in "IXYZ"
    if left + right != "II"
)


def _as_probability(value: float, *, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real probability, not bool")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
    return result


def _as_nonnegative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class PaperFaultEvent:
    """One elementary outcome in the paper's physical noise model.

    ``rate_in_p`` is exact.  For example, each idle Pauli has rate ``p/3``
    and therefore has five copies in the equal-q model.
    """

    operation: str
    effect: str
    rate_in_p: Fraction

    def __post_init__(self) -> None:
        if not self.operation or not self.effect:
            raise ValueError("operation and effect must be non-empty")
        if self.rate_in_p <= 0:
            raise ValueError("rate_in_p must be positive")
        copies = self.rate_in_p * PAPER_DENOMINATOR
        if copies.denominator != 1:
            raise ValueError(
                "the paper equal-q expansion requires an integer multiple "
                f"of p/{PAPER_DENOMINATOR}, got {self.rate_in_p} * p"
            )

    @property
    def label(self) -> str:
        return f"{self.operation}:{self.effect}"

    @property
    def equal_q_copies(self) -> int:
        return int(self.rate_in_p * PAPER_DENOMINATOR)

    def probability(self, physical_error_rate: float) -> float:
        p = _as_probability(physical_error_rate, name="physical_error_rate")
        return float(self.rate_in_p) * p


PAPER_PHYSICAL_FAULT_EVENTS = (
    PaperFaultEvent("PREPARATION", "orthogonal_state", Fraction(1, 1)),
    PaperFaultEvent("MEASUREMENT", "flipped_outcome", Fraction(1, 1)),
    *(
        PaperFaultEvent("IDLE", pauli, Fraction(1, 3))
        for pauli in SINGLE_QUBIT_PAULIS
    ),
    *(
        PaperFaultEvent("CNOT", pauli, Fraction(1, 15))
        for pauli in TWO_QUBIT_PAULIS
    ),
)


def equal_q_probability(physical_error_rate: float) -> float:
    """Return ``q = p / 15`` used by the paper's failure-spectrum model."""

    p = _as_probability(physical_error_rate, name="physical_error_rate")
    return p / PAPER_DENOMINATOR


def physical_fault_probabilities(
    physical_error_rate: float,
) -> dict[str, float]:
    """Return every elementary paper-model fault outcome and its probability.

    The returned CNOT entries are the 15 non-identity two-qubit Paulis.  The
    three idle entries are X, Y, and Z.  Preparation and measurement each
    have one binary failure outcome.
    """

    p = _as_probability(physical_error_rate, name="physical_error_rate")
    return {event.label: event.probability(p) for event in PAPER_PHYSICAL_FAULT_EVENTS}


@dataclass(frozen=True)
class EqualQFault:
    """One duplicated binary column in the equal-q fault model."""

    source: PaperFaultEvent
    copy_index: int

    def __post_init__(self) -> None:
        if not 0 <= self.copy_index < self.source.equal_q_copies:
            raise ValueError(
                f"copy_index must be in [0, {self.source.equal_q_copies}), "
                f"got {self.copy_index}"
            )

    @property
    def label(self) -> str:
        return f"{self.source.label}#{self.copy_index}"

    def probability(self, physical_error_rate: float) -> float:
        return equal_q_probability(physical_error_rate)


def expand_equal_q_faults(
    events: Iterable[PaperFaultEvent],
) -> tuple[EqualQFault, ...]:
    """Duplicate physical events into independent ``q=p/15`` fault columns."""

    return tuple(
        EqualQFault(source=event, copy_index=copy_index)
        for event in events
        for copy_index in range(event.equal_q_copies)
    )


class SpectrumEvidence(str, Enum):
    """Provenance that prevents assumed rates from masquerading as fits."""

    FITTED_FAILURE_SPECTRUM = "fitted-failure-spectrum"
    UNAVAILABLE = "unavailable"
    ASSUMED_WITHOUT_DATA = "assumed-without-data"


def failure_spectrum_ansatz(
    weight: int,
    *,
    f0: float,
    gamma: float,
    w0: int,
    logical_rank: int,
) -> float:
    r"""Evaluate the App. A.7 failure-spectrum ansatz.

    .. math::

       f(w)=a\left[1-\exp\left(-\frac{f_0}{a}
       (w/w_0)^\gamma\right)\right],\quad a=1-2^{-K}.

    The paper defines ``f(w)=0`` below ``w0``.
    """

    weight = _as_nonnegative_int(weight, name="weight")
    w0 = _as_nonnegative_int(w0, name="w0")
    logical_rank = _as_nonnegative_int(logical_rank, name="logical_rank")
    if w0 == 0:
        raise ValueError("w0 must be positive")
    if logical_rank == 0:
        raise ValueError("logical_rank K must be positive")
    f0 = float(f0)
    gamma = float(gamma)
    if not math.isfinite(f0) or f0 < 0.0:
        raise ValueError("f0 must be finite and non-negative")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive")
    if weight < w0 or f0 == 0.0:
        return 0.0

    saturation = 1.0 - math.ldexp(1.0, -logical_rank)
    try:
        exponent = (f0 / saturation) * (weight / w0) ** gamma
    except OverflowError:
        exponent = math.inf
    # -expm1(-x) accurately evaluates 1-exp(-x) for very small x.
    return -saturation * math.expm1(-exponent)


Spectrum: TypeAlias = Callable[[int], float] | Mapping[int, float]


def _failure_fraction(spectrum: Spectrum, weight: int) -> float:
    value = spectrum(weight) if callable(spectrum) else spectrum.get(weight, 0.0)
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(
            f"failure spectrum must be finite and in [0, 1]; f({weight})={value!r}"
        )
    return result


def _binomial_probability(total: int, weight: int, q: float) -> float:
    if q == 0.0:
        return 1.0 if weight == 0 else 0.0
    if q == 1.0:
        return 1.0 if weight == total else 0.0
    log_probability = (
        math.lgamma(total + 1)
        - math.lgamma(weight + 1)
        - math.lgamma(total - weight + 1)
        + weight * math.log(q)
        + (total - weight) * math.log1p(-q)
    )
    return math.exp(log_probability)


def aggregate_failure_spectrum(
    *,
    total_faults: int,
    fault_probability: float,
    spectrum: Spectrum,
    min_weight: int = 0,
    max_weight: int | None = None,
) -> float:
    r"""Compute ``sum_w f(w) Binom(N,w) q**w (1-q)**(N-w)``.

    Evaluation begins at the binomial mode and recurs toward both tails.  It
    therefore remains practical and numerically stable for the million-column
    Table 6 models; terms stop only once their double-precision probability
    underflows to zero.  A mapping is interpreted as zero at missing weights.
    """

    total_faults = _as_nonnegative_int(total_faults, name="total_faults")
    q = _as_probability(fault_probability, name="fault_probability")
    min_weight = _as_nonnegative_int(min_weight, name="min_weight")
    if max_weight is None:
        max_weight = total_faults
    else:
        max_weight = _as_nonnegative_int(max_weight, name="max_weight")
    if min_weight > max_weight:
        raise ValueError("min_weight cannot exceed max_weight")
    if max_weight > total_faults:
        raise ValueError("max_weight cannot exceed total_faults")

    if q == 0.0:
        return _failure_fraction(spectrum, 0) if min_weight == 0 else 0.0
    if q == 1.0:
        return (
            _failure_fraction(spectrum, total_faults)
            if min_weight <= total_faults <= max_weight
            else 0.0
        )

    global_mode = min(total_faults, math.floor((total_faults + 1) * q))
    start = min(max(global_mode, min_weight), max_weight)
    start_probability = _binomial_probability(total_faults, start, q)
    if start_probability == 0.0:
        # start is the most likely weight inside the requested interval.
        return 0.0

    terms = [_failure_fraction(spectrum, start) * start_probability]

    weight = start
    probability = start_probability
    while weight > min_weight:
        probability *= (
            weight
            / (total_faults - weight + 1)
            * ((1.0 - q) / q)
        )
        weight -= 1
        if probability == 0.0:
            break
        terms.append(_failure_fraction(spectrum, weight) * probability)

    weight = start
    probability = start_probability
    while weight < max_weight:
        probability *= (
            (total_faults - weight)
            / (weight + 1)
            * (q / (1.0 - q))
        )
        weight += 1
        if probability == 0.0:
            break
        terms.append(_failure_fraction(spectrum, weight) * probability)

    result = math.fsum(terms)
    # Recurrence roundoff can exceed one by a few ulps for f(w)=1.
    return min(1.0, max(0.0, result))


@dataclass(frozen=True)
class FailureSpectrumFit:
    """One fitted row transcribed from paper Table 6."""

    key: str
    series: str
    code: str
    instruction: str
    representative: str
    log_f0: float
    gamma: float
    w0: int
    logical_rank: int
    total_faults: int
    evidence: SpectrumEvidence = field(
        default=SpectrumEvidence.FITTED_FAILURE_SPECTRUM,
        init=False,
    )

    def __post_init__(self) -> None:
        if self.code not in {"gross", "two-gross"}:
            raise ValueError(f"unknown code {self.code!r}")
        if not math.isfinite(self.log_f0):
            raise ValueError("log_f0 must be finite")
        if not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        if self.w0 <= 0 or self.logical_rank <= 0:
            raise ValueError("w0 and logical_rank must be positive")
        if self.total_faults < self.w0:
            raise ValueError("total_faults must be at least w0")

    @property
    def f0(self) -> float:
        return math.exp(self.log_f0)

    @property
    def saturation(self) -> float:
        return 1.0 - math.ldexp(1.0, -self.logical_rank)

    def failure_fraction(self, weight: int) -> float:
        return failure_spectrum_ansatz(
            weight,
            f0=self.f0,
            gamma=self.gamma,
            w0=self.w0,
            logical_rank=self.logical_rank,
        )

    def logical_failure_probability(self, physical_error_rate: float) -> float:
        """Aggregate the fitted iid spectrum at ``q=p/15``."""

        return aggregate_failure_spectrum(
            total_faults=self.total_faults,
            fault_probability=equal_q_probability(physical_error_rate),
            spectrum=self.failure_fraction,
            min_weight=self.w0,
        )


TABLE6_FITS: Mapping[str, FailureSpectrumFit] = MappingProxyType(
    {
        "gross_idle": FailureSpectrumFit(
            "gross_idle", "gross idle", "gross", "I", "idle", -31.02, 8.66, 5, 24, 210_960
        ),
        "gross_automorphism": FailureSpectrumFit(
            "gross_automorphism", "gross automorphism", "gross", "U", "shift automorphism", -28.63, 7.13, 5, 24, 483_840
        ),
        "gross_m_x": FailureSpectrumFit(
            "gross_m_x", "gross X", "gross", "M", "X", -23.97, 6.31, 5, 23, 324_526
        ),
        "gross_m_xx_prime": FailureSpectrumFit(
            "gross_m_xx_prime", "gross XX'", "gross", "M", "XX'", -22.06, 5.87, 5, 23, 398_717
        ),
        "gross_m_y": FailureSpectrumFit(
            "gross_m_y", "gross Y", "gross", "M", "Y", -19.49, 4.65, 5, 23, 400_117
        ),
        "gross_c_x_tensor_x": FailureSpectrumFit(
            "gross_c_x_tensor_x", "gross X⊗X", "gross", "C", "X⊗X", -18.32, 5.19, 5, 23, 743_456
        ),
        "two_gross_idle": FailureSpectrumFit(
            "two_gross_idle", "two-gross idle", "two-gross", "I", "idle", -95.83, 25.78, 9, 24, 762_912
        ),
        "two_gross_automorphism": FailureSpectrumFit(
            "two_gross_automorphism", "two-gross automorphism", "two-gross", "U", "shift automorphism", -108.53, 28.22, 9, 24, 1_748_736
        ),
    }
)


@dataclass(frozen=True)
class AssumedLogicalRate:
    """A bracketed Table 2 value explicitly stated to have no data."""

    physical_error_rate: float
    logical_failure_probability: float
    evidence: SpectrumEvidence = field(
        default=SpectrumEvidence.ASSUMED_WITHOUT_DATA,
        init=False,
    )

    def __post_init__(self) -> None:
        _as_probability(self.physical_error_rate, name="physical_error_rate")
        _as_probability(
            self.logical_failure_probability,
            name="logical_failure_probability",
        )


@dataclass(frozen=True)
class UnavailableFailureSpectrum:
    """Explicit absence of a Table 6 fit, optionally accompanied by assumptions."""

    code: str
    instruction: str
    reason: str
    assumed_rates: tuple[AssumedLogicalRate, ...]
    evidence: SpectrumEvidence = field(
        default=SpectrumEvidence.UNAVAILABLE,
        init=False,
    )

    def assumed_rate_at(self, physical_error_rate: float) -> AssumedLogicalRate:
        p = _as_probability(physical_error_rate, name="physical_error_rate")
        for rate in self.assumed_rates:
            if rate.physical_error_rate == p:
                return rate
        raise KeyError(f"no paper assumption for p={p:g}")


_TWO_GROSS_MISSING_REASON = (
    "No two-gross M/C failure-spectrum fit is present in Table 6; the "
    "bracketed Table 2 logical rates are explicitly assumed without data."
)

TWO_GROSS_M_C_SPECTRA: Mapping[str, UnavailableFailureSpectrum] = MappingProxyType(
    {
        "M": UnavailableFailureSpectrum(
            code="two-gross",
            instruction="M",
            reason=_TWO_GROSS_MISSING_REASON,
            assumed_rates=(
                AssumedLogicalRate(1e-3, 1e-11),
                AssumedLogicalRate(1e-4, 1e-20),
            ),
        ),
        "C": UnavailableFailureSpectrum(
            code="two-gross",
            instruction="C",
            reason=_TWO_GROSS_MISSING_REASON,
            assumed_rates=(
                AssumedLogicalRate(1e-3, 1e-9),
                AssumedLogicalRate(1e-4, 1e-18),
            ),
        ),
    }
)


@dataclass(frozen=True)
class RelayBPPaperParameters:
    """Relay-BP parameter names and values exactly as printed in Table 7.

    These field names deliberately preserve the paper nomenclature.  They are
    not silently translated to the differently named relay-bp v0.2.2 Python
    wrapper arguments.
    """

    group: str
    gamma: float
    rng_width: float
    ewainit_discount_factor: float = 0.875
    num_sets: int = 600
    pre_iter: int = 80
    set_num_iters: int = 60
    stop_nconv: int = 5
    max_iter: int = 60
    ms_scaling_factor: float = 1.0

    def as_paper_dict(self) -> dict[str, float | int]:
        return {
            "gamma": self.gamma,
            "rng_width": self.rng_width,
            "ewainit_discount_factor": self.ewainit_discount_factor,
            "num_sets": self.num_sets,
            "pre_iter": self.pre_iter,
            "set_num_iters": self.set_num_iters,
            "stop_nconv": self.stop_nconv,
            "max_iter": self.max_iter,
            "ms_scaling_factor": self.ms_scaling_factor,
        }


RELAY_BP_PAPER_PARAMETERS: Mapping[str, RelayBPPaperParameters] = MappingProxyType(
    {
        "gross_x_tensor_x": RelayBPPaperParameters(
            group="gross X⊗X",
            gamma=0.75,
            rng_width=0.41,
        ),
        "gross_other": RelayBPPaperParameters(
            group="other gross",
            gamma=0.79,
            rng_width=0.45,
        ),
        "two_gross_all": RelayBPPaperParameters(
            group="all two-gross",
            gamma=0.673,
            rng_width=0.488,
        ),
    }
)


def relay_bp_parameters_for_fit(fit: FailureSpectrumFit) -> RelayBPPaperParameters:
    """Select the Table 7 decoder group for a fitted Table 6 series."""

    if fit.code == "two-gross":
        return RELAY_BP_PAPER_PARAMETERS["two_gross_all"]
    if fit.code == "gross" and fit.representative == "X⊗X":
        return RELAY_BP_PAPER_PARAMETERS["gross_x_tensor_x"]
    if fit.code == "gross":
        return RELAY_BP_PAPER_PARAMETERS["gross_other"]
    raise ValueError(f"no paper Relay-BP parameter group for {fit.code!r}")


__all__ = [
    "AssumedLogicalRate",
    "EqualQFault",
    "FailureSpectrumFit",
    "PAPER_DENOMINATOR",
    "PAPER_PHYSICAL_FAULT_EVENTS",
    "RELAY_BP_PAPER_PARAMETERS",
    "RelayBPPaperParameters",
    "SINGLE_QUBIT_PAULIS",
    "SpectrumEvidence",
    "TABLE6_FITS",
    "TWO_GROSS_M_C_SPECTRA",
    "TWO_QUBIT_PAULIS",
    "UnavailableFailureSpectrum",
    "aggregate_failure_spectrum",
    "equal_q_probability",
    "expand_equal_q_faults",
    "failure_spectrum_ansatz",
    "physical_fault_probabilities",
    "relay_bp_parameters_for_fit",
]
