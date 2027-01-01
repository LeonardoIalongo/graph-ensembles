"""JAX option: each block of rows is one compiled function, on CPU or GPU.

JAX picks the GPU by itself when installed with GPU support. Blocks are given
as an array of row indices, not as (start, stop), because JAX compiles once
per array shape: this way all blocks of the same size share one compilation.
"""

import jax
import jax.numpy as jnp
import numpy as np

from common import row_chunks

jax.config.update("jax_enable_x64", True)


def _xy_block(x, y, rows):
    """x_i y_j for the given rows, with the diagonal (self-loops) set to zero."""
    return jnp.outer(x[rows], y).at[jnp.arange(len(rows)), rows].set(0)


@jax.jit
def _edges_block(delta, x, y, rows):
    """Sum of p_ij over the block, and its derivative with respect to delta."""
    xy = _xy_block(x, y, rows)
    return (delta * xy / (1 + delta * xy)).sum(), (xy / (1 + delta * xy) ** 2).sum()


@jax.jit
def _degrees_block(delta, x, y, rows):
    """Row sums and column sums of p_ij over the block."""
    xy = _xy_block(x, y, rows)
    p = delta * xy / (1 + delta * xy)
    return p.sum(axis=1), p.sum(axis=0)


@jax.jit
def _sample_block(delta, x, y, rows, key):
    """True where an edge i -> j is drawn, for the given rows."""
    xy = _xy_block(x, y, rows)
    p = delta * xy / (1 + delta * xy)
    return jax.random.uniform(key, p.shape, dtype=jnp.float64) < p


def expected_edges(delta, x, y):
    """Expected number of edges and its derivative with respect to delta."""
    x, y = jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64)
    edges = slope = 0.0
    for a, b in row_chunks(len(x)):
        e, s = _edges_block(delta, x, y, jnp.arange(a, b))
        edges += float(e)
        slope += float(s)
    return edges, slope


def expected_degrees(delta, x, y):
    """Expected out-degree and in-degree of every node."""
    x, y = jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64)
    k_out, k_in = np.zeros(len(x)), jnp.zeros(len(x))
    for a, b in row_chunks(len(x)):
        row_sums, column_sums = _degrees_block(delta, x, y, jnp.arange(a, b))
        k_out[a:b] = row_sums
        k_in += column_sums
    return k_out, np.asarray(k_in)


def sample(delta, x, y, seed):
    """Draw one graph; returns the sources and targets of its edges."""
    x, y = jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64)
    key = jax.random.key(seed)
    sources, targets = [], []
    for a, b in row_chunks(len(x)):
        key, block_key = jax.random.split(key)
        # The number of edges is not known in advance, which compiled JAX
        # code cannot handle, so the edges are extracted with NumPy.
        i, j = np.nonzero(_sample_block(delta, x, y, jnp.arange(a, b), block_key))
        sources.append(i + a)
        targets.append(j)
    return np.concatenate(sources), np.concatenate(targets)
