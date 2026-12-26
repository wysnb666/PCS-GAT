from itertools import permutations

import networkx as nx
import pytest

from MPC4plus.experiments.evaluation.end_to_end_metrics import (
    extract_covered_vertices,
)
from MPC4plus.phase5.exact_solver import (
    brute_force_best_feasible_solution,
)


@pytest.mark.parametrize(
    "G",
    [
        graph
        for graph in nx.graph_atlas_g()
        if len(graph) <= 5
    ],
    ids=lambda graph: graph.name,
)
def test_small_packing(G):
    """
    Independently verify the exact solver on all non-isomorphic
    simple graphs with at most five vertices.

    Since each feasible path must contain at least four vertices,
    a graph with at most five vertices can contain at most one
    nonempty feasible path in a vertex-disjoint packing.
    """

    expected = max(
        (
            k
            for k in range(4, len(G) + 1)
            if any(
                nx.is_path(G, path)
                for path in permutations(G, k)
            )
        ),
        default=0,
    )

    solution = brute_force_best_feasible_solution(G)

    # Every selected vertex must belong to the input graph.
    assert set(solution) <= set(G)

    # Every selected edge must belong to the input graph.
    assert all(
        G.has_edge(u, v)
        for u, v in solution.edges()
    )

    # The objective value must equal the independently computed optimum.
    assert solution.number_of_nodes() == expected

    # Every nonempty solution must be a simple path.
    if expected:
        assert nx.is_tree(solution)

        assert max(
            dict(solution.degree()).values()
        ) <= 2

    # The evaluation layer must report the same covered vertices.
    covered_vertices = extract_covered_vertices(
        {"solution_graph": solution}
    )

    assert covered_vertices == set(solution)
