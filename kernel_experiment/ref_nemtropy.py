"""NEMtropy (https://github.com/nicoloval/NEMtropy) as an outside reference.

Only the fit of the configuration model is used. NEMtropy does not work on
all pairs of nodes: it groups the nodes that have the same out- and in-degree
and solves for one pair of parameters per group, on one CPU thread.
"""

import numpy as np
from NEMtropy import DirectedGraph

# Starting point for each solver: the one of the NEMtropy README for Newton,
# and the one that converged on every network for the fixed-point iteration.
INITIAL_GUESS = {"newton": "random", "fixed-point": "degrees"}


def fit_degrees(k_out, k_in, method="newton"):
    """Find x and y such that the expected degrees equal k_out and k_in.

    Also returns the largest difference left between an expected and an
    observed degree, as computed by NEMtropy.
    """
    graph = DirectedGraph(degree_sequence=np.concatenate([k_out, k_in]).astype(int))
    graph.solve_tool(
        model="dcm_exp",
        method=method,
        initial_guess=INITIAL_GUESS[method],
        max_steps=1000,
    )
    return graph.x, graph.y, graph.error
