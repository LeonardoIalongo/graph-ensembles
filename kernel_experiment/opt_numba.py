"""Numba option: explicit loops over pairs, parallel over rows, CPU only.

Nothing but the result is stored, so no blocks are needed except in sample,
where one block of rows holds the outcome of every draw.
"""

import numpy as np
from numba import njit, prange

# Memory of one block of draws (one byte per pair). The threads share the rows
# of a block, so it must hold many rows.
DRAW_BYTES = 2**27


@njit
def _edges_row(delta, x_i, y, i):
    """Sum of p_ij over j != i, and its derivative with respect to delta."""
    edges = 0.0
    slope = 0.0
    for j in range(len(y)):
        if i != j:
            xy = x_i * y[j]
            edges += delta * xy / (1 + delta * xy)
            slope += xy / (1 + delta * xy) ** 2
    return edges, slope


@njit(parallel=True)
def expected_edges(delta, x, y):
    """Expected number of edges and its derivative with respect to delta."""
    edges = 0.0
    slope = 0.0
    for i in prange(len(x)):
        # Each row is summed on its own first: adding billions of small terms
        # to one large total loses too many digits for the fit to converge.
        row_edges, row_slope = _edges_row(delta, x[i], y, i)
        edges += row_edges
        slope += row_slope
    return edges, slope


@njit(parallel=True)
def _row_sums(delta, x, y):
    """Sum of p_ij over j != i, for every i."""
    sums = np.zeros(len(x))
    for i in prange(len(x)):
        total = 0.0
        for j in range(len(y)):
            if i != j:
                xy = x[i] * y[j]
                total += delta * xy / (1 + delta * xy)
        sums[i] = total
    return sums


def expected_degrees(delta, x, y):
    """Expected out-degree and in-degree of every node."""
    # The in-degrees are the row sums of the transposed matrix, which is the
    # same model with x and y swapped.
    return _row_sums(delta, x, y), _row_sums(delta, y, x)


@njit(parallel=True)
def _draw_block(delta, x, y, a, b, row_seeds):
    """True where an edge i -> j is drawn, for rows a..b."""
    drawn = np.zeros((b - a, len(y)), dtype=np.bool_)
    for i in prange(a, b):
        np.random.seed(row_seeds[i - a])  # each row has its own random stream
        for j in range(len(y)):
            if i != j:
                xy = x[i] * y[j]
                drawn[i - a, j] = np.random.random() < delta * xy / (1 + delta * xy)
    return drawn


@njit(parallel=True)
def _edges_block(drawn, a):
    """Sources and targets of the edges drawn in a block starting at row a.

    Same result as np.nonzero, but in parallel: count the edges of every row,
    then let each row write its own edges at the right place.
    """
    start = np.zeros(len(drawn) + 1, dtype=np.int64)
    for r in prange(len(drawn)):
        start[r + 1] = drawn[r].sum()
    start = np.cumsum(start)
    sources = np.empty(start[-1], dtype=np.int64)
    targets = np.empty(start[-1], dtype=np.int64)
    for r in prange(len(drawn)):
        k = start[r]
        for j in range(drawn.shape[1]):
            if drawn[r, j]:
                sources[k] = a + r
                targets[k] = j
                k += 1
    return sources, targets


def sample(delta, x, y, seed):
    """Draw one graph; returns the sources and targets of its edges."""
    # Distinct seeds, so that no two rows share a random stream.
    row_seeds = np.random.default_rng(seed).choice(2**32, size=len(x), replace=False)
    rows = max(1, DRAW_BYTES // len(x))
    sources, targets = [], []
    for a in range(0, len(x), rows):
        b = min(a + rows, len(x))
        i, j = _edges_block(_draw_block(delta, x, y, a, b, row_seeds[a:b]), a)
        sources.append(i)
        targets.append(j)
    return np.concatenate(sources), np.concatenate(targets)
