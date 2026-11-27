"""The deterministic row-major, open nearest-neighbour site graph."""

from dataclasses import dataclass
from math import ceil, sqrt
import networkx as nx


@dataclass(frozen=True)
class GridShape:
    rows: int
    columns: int
    occupied_sites: int


def near_square_open_grid(number_of_sites: int) -> tuple[nx.Graph, GridShape]:
    """Return a connected row-major open grid with exactly ``number_of_sites`` nodes."""

    if number_of_sites < 1:
        raise ValueError("number_of_sites must be positive")
    columns = ceil(sqrt(number_of_sites))
    rows = ceil(number_of_sites / columns)
    graph = nx.Graph()
    graph.add_nodes_from(range(number_of_sites))
    for site in range(number_of_sites):
        row, column = divmod(site, columns)
        if column and site - 1 < number_of_sites:
            graph.add_edge(site, site - 1)
        below = site + columns
        if below < number_of_sites:
            graph.add_edge(site, below)
    if not nx.is_connected(graph):
        raise AssertionError("constructed grid is disconnected")
    return graph, GridShape(rows, columns, number_of_sites)
