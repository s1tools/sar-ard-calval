"""Tests of the redundant graph."""

import pytest

from coregistration.graph import Edge, build_redundant_edges


@pytest.mark.parametrize("n_nodes, K", [(3, 1), (3, 2), (7, 2), (10, 3), (27, 3), (5, 4)])
def test_number_of_edges(n_nodes, K):
    edges = build_redundant_edges(n_nodes, K)
    assert len(edges) == K * n_nodes - K * (K + 1) // 2


def test_each_node_is_connected_to_its_K_following_neighbours():
    edges = build_redundant_edges(5, 2)
    assert edges == [
        Edge(0, 1), Edge(0, 2), Edge(1, 2), Edge(1, 3), Edge(2, 3), Edge(2, 4), Edge(3, 4),
    ]
    assert all(e.i < e.j for e in edges)


def test_K_1_is_a_chain():
    assert build_redundant_edges(4, 1) == [Edge(0, 1), Edge(1, 2), Edge(2, 3)]


@pytest.mark.parametrize("n_nodes, K", [(3, 0), (3, 3), (3, 5), (1, 1)])
def test_invalid_K_raises(n_nodes, K):
    with pytest.raises(AssertionError, match="K must satisfy"):
        build_redundant_edges(n_nodes, K)
