"""Reference kernel: plain NumPy, one block of rows at a time.

Model: p_ij = delta x_i y_j / (1 + delta x_i y_j) for i != j, and p_ii = 0.
The full N x N matrix is never stored: only blocks of rows a..b.
"""

import numpy as np

from common import row_chunks


def _xy_block(x, y, a, b):
    """x_i y_j for rows a..b, with the diagonal (self-loops) set to zero."""
    xy = np.outer(x[a:b], y)
    np.fill_diagonal(xy[:, a:], 0)
    return xy


def expected_edges(delta, x, y):
    """Expected number of edges and its derivative with respect to delta."""
    edges = slope = 0.0
    for a, b in row_chunks(len(x)):
        xy = _xy_block(x, y, a, b)
        edges += (delta * xy / (1 + delta * xy)).sum()
        slope += (xy / (1 + delta * xy) ** 2).sum()
    return edges, slope


def expected_degrees(delta, x, y):
    """Expected out-degree and in-degree of every node."""
    k_out = np.zeros(len(x))
    k_in = np.zeros(len(x))
    for a, b in row_chunks(len(x)):
        xy = _xy_block(x, y, a, b)
        p = delta * xy / (1 + delta * xy)
        k_out[a:b] = p.sum(axis=1)
        k_in += p.sum(axis=0)
    return k_out, k_in


def sample(delta, x, y, seed):
    """Draw one graph; returns the sources and targets of its edges."""
    rng = np.random.default_rng(seed)
    sources, targets = [], []
    for a, b in row_chunks(len(x)):
        xy = _xy_block(x, y, a, b)
        p = delta * xy / (1 + delta * xy)
        i, j = np.nonzero(rng.random(p.shape) < p)
        sources.append(i + a)
        targets.append(j)
    return np.concatenate(sources), np.concatenate(targets)
