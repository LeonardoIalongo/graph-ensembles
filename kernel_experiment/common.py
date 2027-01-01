"""Pieces shared by every option: row chunking and the two fits."""

import os

import numpy as np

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


def fit_degrees(expected_degrees, k_out, k_in, rtol=1e-8, max_iter=1000, memory=5):
    """Find x and y such that the expected degrees equal k_out and k_in.

    This is the configuration model: p_ij = x_i y_j / (1 + x_i y_j), which is
    the fitness kernel with delta = 1 and one free parameter per degree.
    Returns x, y and the number of calls to expected_degrees.

    The plain iteration multiplies every parameter by observed / expected
    degree. It converges, but needs hundreds of steps. Anderson acceleration
    combines the last few steps (of the logarithms) into a better one, and
    needs about twenty. It only handles vectors of 2N numbers, so it is the
    same for every option.
    """
    k = np.concatenate([k_out, k_in])
    n, used = len(k_out), k > 0  # nodes with degree zero keep a parameter of 0
    param = k / np.sqrt(k_out.sum())  # the sparse limit p_ij = k_i k_j / edges
    history = []  # the last few (step, target) pairs
    for iteration in range(max_iter):
        expected = np.concatenate(expected_degrees(1.0, param[:n], param[n:]))
        if np.all(np.abs(expected - k) <= rtol * k):
            return param[:n], param[n:], iteration + 1
        step = np.log(k[used] / expected[used])
        target = np.log(param[used]) + step  # where the plain iteration goes
        history = (history + [(step, target)])[-memory - 1 :]
        if len(history) > 1:
            # How steps and targets changed, and the combination of those
            # changes that best cancels the current step.
            d_steps, d_targets = (np.diff(v, axis=0).T for v in zip(*history))
            weights = np.linalg.lstsq(d_steps, step, rcond=None)[0]
            target = target - d_targets @ weights
        param[used] = np.exp(target)
    raise RuntimeError("fit did not converge")
