"""Pieces shared by every option: row chunking and the fit of delta."""

import os

# Memory allowed for one (rows x N) block of float64. On a CPU, blocks that
# fit in the cache (about 1 MB) are several times faster than large ones; on a
# GPU larger blocks are expected to be better.
CHUNK_BYTES = int(os.environ.get("KERNEL_CHUNK_BYTES", 2**20))
DENSE = os.environ.get("KERNEL_DENSE") == "1"  # store the whole N x N matrix


def row_chunks(n):
    """Split the rows 0..n into (start, stop) blocks that fit in CHUNK_BYTES.

    In dense mode there is a single block holding the full matrix.
    """
    rows = n if DENSE else max(1, CHUNK_BYTES // (8 * n))
    return [(a, min(a + rows, n)) for a in range(0, n, rows)]


def fit(expected_edges, x, y, num_edges, rtol=1e-9, max_iter=100):
    """Find delta such that the expected number of edges equals num_edges.

    Newton's method. The expected number of edges is increasing and concave in
    delta, and the starting point (the sparse limit p_ij = delta x_i y_j) is
    never above the solution, so the iterates increase monotonically to it.
    """
    delta = num_edges / (x.sum() * y.sum() - x @ y)
    for _ in range(max_iter):
        edges, slope = expected_edges(delta, x, y)
        if abs(edges - num_edges) <= rtol * num_edges:
            return delta
        delta += (num_edges - edges) / slope
    raise RuntimeError("fit did not converge")
