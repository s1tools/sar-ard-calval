"""Graph of connected products (nodes) and of the pairs to coregister (edges)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from coregistration.params import GSLCProductInputPath


def track_to_name(track: int) -> str:
    return f"T{track:03d}"


@dataclass(frozen=True)
class Node:
    """
    A node in the graph.
    Corresponds to a product.
    """

    product_id: str
    start_time: datetime
    track: int
    product_path: GSLCProductInputPath
    burst_id: str = ""
    """Burst id (e.g. T071_151216_IW1), empty if not set."""

    @property
    def short_id(self) -> str:
        """Track (or burst id, if set) and date: one product per short id."""
        prefix = self.burst_id or track_to_name(self.track)
        return f"{prefix}_{self.start_time.date().strftime('%Y%m%d')}"


@dataclass(frozen=True)
class Edge:
    """
    Edge between nodes i and j.
    i and j are indices in a list[Node] instance.
    """

    i: int
    j: int


def build_redundant_edges(n_nodes: int, K: int) -> list[Edge]:
    """
    Connect each node i to its K following neighbors i+1, ..., i+K.
    Gives M = K*N - K*(K+1)/2 edges.
    """
    assert 1 <= K < n_nodes, f"K must satisfy 1 <= K < N, got K={K}, N={n_nodes}"
    return [
        Edge(i, j)
        for i in range(n_nodes)
        for j in range(i + 1, min(i + K, n_nodes - 1) + 1)
    ]


@dataclass(frozen=True)
class Graph:
    nodes: list[Node]
    edges: list[Edge]

    @property
    def unique_nodes(self) -> list[Node]:
        """
        The nodes involved in at least one edge, in the order of the graph (all the
        nodes, for a connected graph).
        """
        used_indices = {idx for edge in self.edges for idx in (edge.i, edge.j)}
        return [self.nodes[idx] for idx in sorted(used_indices)]


def compute_consec_temporal_separation(list_nodes: list[Node]) -> list[timedelta]:
    """Temporal separation (timedelta) between consecutive nodes of a date-sorted list."""
    return [
        (list_nodes[i + 1].start_time.date() - list_nodes[i].start_time.date())
        for i in range(len(list_nodes) - 1)
    ]
