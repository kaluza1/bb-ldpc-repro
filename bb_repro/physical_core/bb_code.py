"""Machine-readable Gross and Two-gross bivariate-bicycle codes.

The polynomial and logical-basis data in this module are transcribed from
Eq. (A/B) and Appendix A.1 of Tour de Gross, arXiv:2506.03094v1.  Polynomial
terms are pairs ``(i, j)`` representing ``x**i * y**j`` in
``GF(2)[x,y]/(x**ell-1, y**m-1)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Iterable, Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


Monomial = tuple[int, int]
Polynomial = frozenset[Monomial]
DataBlock = Literal["L", "R"]
CheckType = Literal["X", "Z"]
BinaryMatrix = NDArray[np.uint8]


def polynomial(
    terms: Iterable[Monomial], ell: int, m: int
) -> Polynomial:
    """Canonicalize a GF(2) polynomial on an ``ell`` by ``m`` torus.

    Repeated terms cancel, as required by arithmetic over GF(2).
    """

    if ell <= 0 or m <= 0:
        raise ValueError("ell and m must be positive")
    result: set[Monomial] = set()
    for i, j in terms:
        term = (int(i) % ell, int(j) % m)
        if term in result:
            result.remove(term)
        else:
            result.add(term)
    return frozenset(result)


def polynomial_add(*polynomials: Polynomial) -> Polynomial:
    """Add canonical polynomials over GF(2)."""

    result: set[Monomial] = set()
    for value in polynomials:
        result.symmetric_difference_update(value)
    return frozenset(result)


def polynomial_shift(
    value: Polynomial, shift: Monomial, ell: int, m: int
) -> Polynomial:
    """Multiply a polynomial by one monomial, with torus reduction."""

    di, dj = shift
    return polynomial(((i + di, j + dj) for i, j in value), ell, m)


def polynomial_transpose(value: Polynomial, ell: int, m: int) -> Polynomial:
    """Apply ``(x**i y**j)^T = x**(-i) y**(-j)``."""

    return polynomial(((-i, -j) for i, j in value), ell, m)


def polynomial_multiply(
    left: Polynomial, right: Polynomial, ell: int, m: int
) -> Polynomial:
    """Multiply two torus polynomials over GF(2)."""

    return polynomial(
        ((i + u, j + v) for i, j in left for u, v in right), ell, m
    )


def gf2_rank(matrix: ArrayLike) -> int:
    """Return matrix rank over GF(2) using deterministic elimination."""

    work = np.asarray(matrix, dtype=np.uint8)
    if work.ndim != 2:
        raise ValueError("GF(2) rank requires a two-dimensional matrix")
    work = np.array(work & 1, dtype=np.uint8, copy=True)
    pivot_row = 0
    for column in range(work.shape[1]):
        candidates = np.flatnonzero(work[pivot_row:, column])
        if not candidates.size:
            continue
        selected = pivot_row + int(candidates[0])
        if selected != pivot_row:
            work[[pivot_row, selected]] = work[[selected, pivot_row]]
        rows_below = np.flatnonzero(work[pivot_row + 1 :, column])
        if rows_below.size:
            work[pivot_row + 1 + rows_below] ^= work[pivot_row]
        pivot_row += 1
        if pivot_row == work.shape[0]:
            break
    return pivot_row


def css_pairing(x_supports: ArrayLike, z_supports: ArrayLike) -> BinaryMatrix:
    """Return the X/Z commutation matrix over GF(2)."""

    x = _as_binary_rows(x_supports, "x_supports")
    z = _as_binary_rows(z_supports, "z_supports")
    if x.shape[1] != z.shape[1]:
        raise ValueError("X and Z support widths must agree")
    return np.asarray((x @ z.T) & 1, dtype=np.uint8)


def symplectic_product(paulis: ArrayLike, other: ArrayLike) -> BinaryMatrix:
    """Return pairwise binary symplectic products.

    Each Pauli row is represented as ``[x | z]`` and therefore has even
    width.  The result has one row per input Pauli and one column per Pauli in
    ``other``.
    """

    left = _as_binary_rows(paulis, "paulis")
    right = _as_binary_rows(other, "other")
    if left.shape[1] != right.shape[1] or left.shape[1] % 2:
        raise ValueError("symplectic rows must have equal, even width")
    n = left.shape[1] // 2
    return np.asarray(
        ((left[:, :n] @ right[:, n:].T) + (left[:, n:] @ right[:, :n].T))
        & 1,
        dtype=np.uint8,
    )


def _as_binary_rows(values: ArrayLike, name: str) -> BinaryMatrix:
    result = np.asarray(values, dtype=np.uint8)
    if result.ndim == 1:
        result = result.reshape(1, -1)
    if result.ndim != 2:
        raise ValueError(f"{name} must be one- or two-dimensional")
    return np.asarray(result & 1, dtype=np.uint8)


def _readonly(matrix: BinaryMatrix) -> BinaryMatrix:
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class BBCode:
    """A toric-layout bivariate-bicycle CSS code and its logical basis."""

    key: str
    ell: int
    m: int
    k: int
    distance: int
    a_right: int
    a_up: int
    b_right: int
    b_up: int
    p: Polynomial
    q: Polynomial
    r: Polynomial
    s: Polynomial
    alpha: tuple[Monomial, ...]
    beta: tuple[Monomial, ...]
    mu: Monomial = (1, 1)
    nu: Monomial = (1, 1)

    def __post_init__(self) -> None:
        if self.ell <= 0 or self.m <= 0:
            raise ValueError("ell and m must be positive")
        if self.k <= 0 or self.distance <= 0:
            raise ValueError("k and distance must be positive")
        if len(self.alpha) != 6 or len(self.beta) != 6:
            raise ValueError("the paper basis requires six alpha and beta shifts")
        for name in ("p", "q", "r", "s"):
            value = getattr(self, name)
            if value != polynomial(value, self.ell, self.m):
                raise ValueError(f"{name} must contain canonical torus terms")

    @property
    def cells(self) -> int:
        return self.ell * self.m

    @property
    def n(self) -> int:
        """Number of data qubits: one L and one R qubit per cell."""

        return 2 * self.cells

    @property
    def number_of_checks(self) -> int:
        """Number of listed checks before removing dependencies."""

        return 2 * self.cells

    @cached_property
    def A(self) -> Polynomial:
        """Eq. A: ``1 + y + x**a_right y**a_up``."""

        return polynomial(
            ((0, 0), (0, 1), (self.a_right, self.a_up)), self.ell, self.m
        )

    @cached_property
    def B(self) -> Polynomial:
        """Eq. B: ``1 + x + x**b_right y**b_up``."""

        return polynomial(
            ((0, 0), (1, 0), (self.b_right, self.b_up)), self.ell, self.m
        )

    @cached_property
    def A_transpose(self) -> Polynomial:
        return polynomial_transpose(self.A, self.ell, self.m)

    @cached_property
    def B_transpose(self) -> Polynomial:
        return polynomial_transpose(self.B, self.ell, self.m)

    def data_index(self, block: DataBlock, i: int, j: int) -> int:
        """Map a labeled data qubit to the row-major ``[L | R]`` index."""

        if block not in {"L", "R"}:
            raise ValueError("data block must be 'L' or 'R'")
        cell = (int(i) % self.ell) * self.m + (int(j) % self.m)
        return cell + (self.cells if block == "R" else 0)

    def decode_data_index(self, index: int) -> tuple[DataBlock, int, int]:
        """Invert :meth:`data_index`."""

        if not 0 <= int(index) < self.n:
            raise IndexError(f"data index outside [0, {self.n})")
        block: DataBlock = "R" if index >= self.cells else "L"
        cell = int(index) % self.cells
        i, j = divmod(cell, self.m)
        return block, i, j

    def check_index(self, check_type: CheckType, i: int, j: int) -> int:
        """Map a check to the row-major ``[X | Z]`` global check index."""

        if check_type not in {"X", "Z"}:
            raise ValueError("check type must be 'X' or 'Z'")
        cell = (int(i) % self.ell) * self.m + (int(j) % self.m)
        return cell + (self.cells if check_type == "Z" else 0)

    def decode_check_index(self, index: int) -> tuple[CheckType, int, int]:
        """Invert :meth:`check_index`."""

        if not 0 <= int(index) < self.number_of_checks:
            raise IndexError(
                f"check index outside [0, {self.number_of_checks})"
            )
        check_type: CheckType = "Z" if index >= self.cells else "X"
        cell = int(index) % self.cells
        i, j = divmod(cell, self.m)
        return check_type, i, j

    def x_check_support(self, i: int, j: int) -> tuple[int, ...]:
        """Data support ``[x**i y**j A | x**i y**j B]``."""

        shift = (i, j)
        left = polynomial_shift(self.A, shift, self.ell, self.m)
        right = polynomial_shift(self.B, shift, self.ell, self.m)
        return self._data_support(left, right)

    def z_check_support(self, i: int, j: int) -> tuple[int, ...]:
        """Data support ``[x**i y**j B^T | x**i y**j A^T]``."""

        shift = (i, j)
        left = polynomial_shift(self.B_transpose, shift, self.ell, self.m)
        right = polynomial_shift(self.A_transpose, shift, self.ell, self.m)
        return self._data_support(left, right)

    def check_support(
        self, check_type: CheckType, i: int, j: int
    ) -> tuple[int, ...]:
        if check_type == "X":
            return self.x_check_support(i, j)
        if check_type == "Z":
            return self.z_check_support(i, j)
        raise ValueError("check type must be 'X' or 'Z'")

    @cached_property
    def x_check_supports(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            self.x_check_support(i, j)
            for i in range(self.ell)
            for j in range(self.m)
        )

    @cached_property
    def z_check_supports(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            self.z_check_support(i, j)
            for i in range(self.ell)
            for j in range(self.m)
        )

    @cached_property
    def data_check_supports(self) -> tuple[tuple[int, ...], ...]:
        """For each data qubit, list incident global ``[X | Z]`` checks."""

        incident: list[list[int]] = [[] for _ in range(self.n)]
        for local_check, support in enumerate(self.x_check_supports):
            for data in support:
                incident[data].append(local_check)
        for local_check, support in enumerate(self.z_check_supports):
            global_check = self.cells + local_check
            for data in support:
                incident[data].append(global_check)
        return tuple(tuple(sorted(checks)) for checks in incident)

    @cached_property
    def x_check_matrix(self) -> BinaryMatrix:
        return _readonly(_supports_to_matrix(self.x_check_supports, self.n))

    @cached_property
    def z_check_matrix(self) -> BinaryMatrix:
        return _readonly(_supports_to_matrix(self.z_check_supports, self.n))

    @cached_property
    def logical_x_polynomials(
        self,
    ) -> tuple[tuple[Polynomial, Polynomial], ...]:
        """Appendix A.1 logical X basis, ordered X_1 through X_12."""

        first_six = tuple(
            (
                polynomial_shift(self.p, shift, self.ell, self.m),
                polynomial_shift(self.q, shift, self.ell, self.m),
            )
            for shift in self.alpha
        )
        second_six = tuple(
            (
                polynomial_shift(
                    self.r,
                    _transpose_monomial(shift, self.ell, self.m),
                    self.ell,
                    self.m,
                ),
                polynomial_shift(
                    self.s,
                    _transpose_monomial(shift, self.ell, self.m),
                    self.ell,
                    self.m,
                ),
            )
            for shift in self.beta
        )
        return first_six + second_six

    @cached_property
    def logical_z_polynomials(
        self,
    ) -> tuple[tuple[Polynomial, Polynomial], ...]:
        """Appendix A.1 logical Z basis, ordered Z_1 through Z_12."""

        s_t = polynomial_transpose(self.s, self.ell, self.m)
        r_t = polynomial_transpose(self.r, self.ell, self.m)
        q_t = polynomial_transpose(self.q, self.ell, self.m)
        p_t = polynomial_transpose(self.p, self.ell, self.m)
        first_six = tuple(
            (
                polynomial_shift(
                    s_t, _multiply_monomials(shift, self.nu, self.ell, self.m),
                    self.ell, self.m
                ),
                polynomial_shift(
                    r_t, _multiply_monomials(shift, self.nu, self.ell, self.m),
                    self.ell, self.m
                ),
            )
            for shift in self.beta
        )
        second_six = tuple(
            (
                polynomial_shift(
                    q_t,
                    _multiply_monomials(
                        _transpose_monomial(shift, self.ell, self.m),
                        self.mu,
                        self.ell,
                        self.m,
                    ),
                    self.ell,
                    self.m,
                ),
                polynomial_shift(
                    p_t,
                    _multiply_monomials(
                        _transpose_monomial(shift, self.ell, self.m),
                        self.mu,
                        self.ell,
                        self.m,
                    ),
                    self.ell,
                    self.m,
                ),
            )
            for shift in self.alpha
        )
        return first_six + second_six

    @cached_property
    def logical_x_supports(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self._data_support(left, right) for left, right in self.logical_x_polynomials)

    @cached_property
    def logical_z_supports(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self._data_support(left, right) for left, right in self.logical_z_polynomials)

    @cached_property
    def logical_x_matrix(self) -> BinaryMatrix:
        return _readonly(_supports_to_matrix(self.logical_x_supports, self.n))

    @cached_property
    def logical_z_matrix(self) -> BinaryMatrix:
        return _readonly(_supports_to_matrix(self.logical_z_supports, self.n))

    @cached_property
    def stabilizer_symplectic_matrix(self) -> BinaryMatrix:
        zeros = np.zeros_like(self.x_check_matrix)
        result = np.block(
            [
                [self.x_check_matrix, zeros],
                [zeros, self.z_check_matrix],
            ]
        ).astype(np.uint8, copy=False)
        return _readonly(result)

    @cached_property
    def logical_symplectic_matrix(self) -> BinaryMatrix:
        zeros = np.zeros_like(self.logical_x_matrix)
        result = np.block(
            [
                [self.logical_x_matrix, zeros],
                [zeros, self.logical_z_matrix],
            ]
        ).astype(np.uint8, copy=False)
        return _readonly(result)

    def _data_support(
        self, left: Polynomial, right: Polynomial
    ) -> tuple[int, ...]:
        return tuple(
            sorted(
                [self.data_index("L", i, j) for i, j in left]
                + [self.data_index("R", i, j) for i, j in right]
            )
        )


@dataclass(frozen=True, slots=True)
class BBValidation:
    """Algebraic validation report for a :class:`BBCode`."""

    code_key: str
    n: int
    declared_k: int
    encoded_k: int
    x_check_rank: int
    z_check_rank: int
    stabilizer_rank: int
    expected_stabilizer_rank: int
    checks_commute: bool
    logicals_commute_with_checks: bool
    canonical_logical_pairing: bool
    logical_basis_independent_mod_stabilizers: bool

    @property
    def valid(self) -> bool:
        return all(
            (
                self.encoded_k == self.declared_k,
                self.stabilizer_rank == self.expected_stabilizer_rank,
                self.checks_commute,
                self.logicals_commute_with_checks,
                self.canonical_logical_pairing,
                self.logical_basis_independent_mod_stabilizers,
            )
        )

    def assert_valid(self) -> None:
        if not self.valid:
            raise AssertionError(f"invalid BB code algebra: {self}")


def validate_bb_code(code: BBCode, *, raise_on_failure: bool = True) -> BBValidation:
    """Validate ranks, CSS commutation, and the canonical 12-logical basis."""

    rank_x = gf2_rank(code.x_check_matrix)
    rank_z = gf2_rank(code.z_check_matrix)
    stabilizer_rank = rank_x + rank_z
    checks_commute = not np.any(
        css_pairing(code.x_check_matrix, code.z_check_matrix)
    )
    logicals_commute = not np.any(
        css_pairing(code.logical_x_matrix, code.z_check_matrix)
    ) and not np.any(css_pairing(code.x_check_matrix, code.logical_z_matrix))
    logical_pairing = css_pairing(code.logical_x_matrix, code.logical_z_matrix)
    canonical_pairing = np.array_equal(
        logical_pairing, np.eye(code.k, dtype=np.uint8)
    )
    independent = (
        gf2_rank(np.vstack((code.x_check_matrix, code.logical_x_matrix)))
        == rank_x + code.k
        and gf2_rank(np.vstack((code.z_check_matrix, code.logical_z_matrix)))
        == rank_z + code.k
    )
    report = BBValidation(
        code_key=code.key,
        n=code.n,
        declared_k=code.k,
        encoded_k=code.n - stabilizer_rank,
        x_check_rank=rank_x,
        z_check_rank=rank_z,
        stabilizer_rank=stabilizer_rank,
        expected_stabilizer_rank=code.n - code.k,
        checks_commute=checks_commute,
        logicals_commute_with_checks=logicals_commute,
        canonical_logical_pairing=canonical_pairing,
        logical_basis_independent_mod_stabilizers=independent,
    )
    if raise_on_failure:
        report.assert_valid()
    return report


def _supports_to_matrix(
    supports: tuple[tuple[int, ...], ...], width: int
) -> BinaryMatrix:
    result = np.zeros((len(supports), width), dtype=np.uint8)
    for row, support in enumerate(supports):
        result[row, list(support)] = 1
    return result


def _transpose_monomial(value: Monomial, ell: int, m: int) -> Monomial:
    return (-value[0] % ell, -value[1] % m)


def _multiply_monomials(
    left: Monomial, right: Monomial, ell: int, m: int
) -> Monomial:
    return ((left[0] + right[0]) % ell, (left[1] + right[1]) % m)


_COMMON_CONNECTIONS = {
    "a_right": 3,
    "a_up": -1,
    "b_right": -1,
    "b_up": -3,
}


GROSS_CODE = BBCode(
    key="gross",
    ell=12,
    m=6,
    k=12,
    distance=12,
    **_COMMON_CONNECTIONS,
    p=frozenset(
        {(4, 0), (5, 0), (6, 1), (4, 2), (5, 4), (6, 5)}
    ),
    q=frozenset(
        {(3, 0), (4, 0), (3, 1), (3, 2), (4, 2), (3, 5)}
    ),
    r=frozenset(
        {(0, 0), (8, 0), (1, 1), (9, 1), (3, 4), (11, 4)}
    ),
    s=frozenset(
        {(1, 0), (9, 0), (4, 4), (8, 4), (0, 5), (8, 5)}
    ),
    alpha=((0, 0), (3, 5), (11, 5), (10, 1), (5, 4), (4, 2)),
    beta=((0, 0), (2, 4), (1, 2), (2, 5), (1, 1), (3, 1)),
)


TWO_GROSS_CODE = BBCode(
    key="two-gross",
    ell=12,
    m=12,
    k=12,
    distance=18,
    **_COMMON_CONNECTIONS,
    p=frozenset(
        {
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
        }
    ),
    q=frozenset(
        {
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
        }
    ),
    r=frozenset(
        {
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
        }
    ),
    s=frozenset(
        {
            (2, 6),
            (11, 6),
            (8, 7),
            (11, 7),
            (5, 8),
            (11, 8),
            (2, 9),
            (11, 9),
            (2, 10),
            (11, 10),
        }
    ),
    alpha=((0, 0), (0, 3), (3, 7), (11, 11), (2, 9), (7, 4)),
    beta=((0, 0), (1, 1), (4, 0), (5, 4), (4, 3), (3, 5)),
)


BB_CODES: Mapping[str, BBCode] = MappingProxyType(
    {GROSS_CODE.key: GROSS_CODE, TWO_GROSS_CODE.key: TWO_GROSS_CODE}
)


BB_CODE_METADATA = MappingProxyType(
    {
        "paper_arxiv": "2506.03094v1",
        "paper_locations": (
            "Eq. (toric_layout_BB)",
            "Appendix A.1 Eqs. (x_logical)--(twogrossbasis)",
        ),
        "polynomial_ring": "GF(2)[x,y]/(x^ell-1,y^m-1)",
        "data_order": "row-major [L | R]",
        "check_order": "row-major [X | Z]",
        "evidence_class": "paper-specified",
    }
)
