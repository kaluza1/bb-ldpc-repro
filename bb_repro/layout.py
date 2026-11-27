"""Periodic BB code supports from Tour de gross, v1, §2.1 and Eq. (27–28)."""

from dataclasses import dataclass
from typing import NamedTuple

# Coordinates are east, north. These offsets place the cell as in Fig. 3(a).
CELL = {"R": (0, 1), "X": (1, 1), "Z": (0, 0), "L": (1, 0)}
STENCIL = {
    "X": {"L": ((0, 0), (0, 1), (3, -1)), "R": ((0, 0), (1, 0), (-1, -3))},
    "Z": {"L": ((0, 0), (-1, 0), (1, 3)), "R": ((0, 0), (0, -1), (-3, 1))},
}


@dataclass(frozen=True)
class Code:
    name: str
    ell: int
    m: int
    cited_distance: int


CODES = (Code("Gross", 12, 6, 12), Code("Two-Gross", 12, 12, 18))


class Site(NamedTuple):
    kind: str
    x: int
    y: int

    @property
    def position(self):
        u, v = CELL[self.kind]
        return (2 * self.x + u, 2 * self.y + v)


class Edge(NamedTuple):
    check: Site
    data: Site
    offset: tuple[int, int]

    @property
    def distant(self):
        return sum(map(abs, self.offset)) > 1


def tanner_edges(code):
    for y in range(code.m):
        for x in range(code.ell):
            for check, supports in STENCIL.items():
                for data, shifts in supports.items():
                    for dx, dy in shifts:
                        yield Edge(Site(check, x, y),
                                   Site(data, (x + dx) % code.ell, (y + dy) % code.m),
                                   (dx, dy))


def binary_rank(rows):
    pivots = {}
    for row in rows:
        while row:
            key = row.bit_length()
            if key not in pivots:
                pivots[key] = row
                break
            row ^= pivots[key]
    return len(pivots)


def describe(code):
    """Check weights and CSS commutation and compute k; d is only cited."""
    from collections import Counter

    n = 2 * code.ell * code.m
    rows = {"X": [0] * (n // 2), "Z": [0] * (n // 2)}
    data_degree, distant_degree = Counter(), Counter()
    for edge in tanner_edges(code):
        a, b = edge.check, edge.data
        i = a.y * code.ell + a.x
        j = (b.y * code.ell + b.x) * 2 + (b.kind == "R")
        rows[a.kind][i] ^= 1 << j
        data_degree[b] += 1
        distant_degree[a] += int(edge.distant)
    if len(data_degree) != n or set(data_degree.values()) != {6}:
        raise ValueError("Data degree is not six throughout the graph")
    if len(distant_degree) != n or set(distant_degree.values()) != {2}:
        raise ValueError("Expected two distant couplings per check")
    if any(row.bit_count() != 6 for block in rows.values() for row in block):
        raise ValueError("Check weight is not six")
    if any((x & z).bit_count() % 2 for x in rows["X"] for z in rows["Z"]):
        raise ValueError("X and Z supports do not commute")
    rx, rz = (binary_rank(rows[key]) for key in ("X", "Z"))
    return {"code": code.name, "cell_dimensions": [code.ell, code.m], "n": n,
            "k": n - rx - rz, "cited_distance": code.cited_distance,
            "rank_Hx": rx, "rank_Hz": rz, "check_weight": 6,
            "distant_edges_per_check": 2}
