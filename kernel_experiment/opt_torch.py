"""PyTorch option: the reference kernel with tensors, on CPU or GPU.

The device is the GPU when one is available; set KERNEL_DEVICE to override.
"""

import os

import torch

from common import row_chunks

DEVICE = os.environ.get("KERNEL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


def _tensors(x, y):
    """Copy the fitnesses to the device."""
    return [torch.as_tensor(v, dtype=torch.float64, device=DEVICE) for v in (x, y)]


def _xy_block(x, y, a, b):
    """x_i y_j for rows a..b, with the diagonal (self-loops) set to zero."""
    xy = torch.outer(x[a:b], y)
    xy.diagonal(a).zero_()
    return xy


def expected_edges(delta, x, y):
    """Expected number of edges and its derivative with respect to delta."""
    x, y = _tensors(x, y)
    edges = slope = 0.0
    for a, b in row_chunks(len(x)):
        xy = _xy_block(x, y, a, b)
        edges += (delta * xy / (1 + delta * xy)).sum().item()
        slope += (xy / (1 + delta * xy) ** 2).sum().item()
    return edges, slope


def expected_degrees(delta, x, y):
    """Expected out-degree and in-degree of every node."""
    x, y = _tensors(x, y)
    k_out = torch.zeros_like(x)
    k_in = torch.zeros_like(x)
    for a, b in row_chunks(len(x)):
        xy = _xy_block(x, y, a, b)
        p = delta * xy / (1 + delta * xy)
        k_out[a:b] = p.sum(dim=1)
        k_in += p.sum(dim=0)
    return k_out.cpu().numpy(), k_in.cpu().numpy()


def sample(delta, x, y, seed):
    """Draw one graph; returns the sources and targets of its edges."""
    x, y = _tensors(x, y)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    sources, targets = [], []
    for a, b in row_chunks(len(x)):
        xy = _xy_block(x, y, a, b)
        p = delta * xy / (1 + delta * xy)
        u = torch.rand(p.shape, generator=rng, dtype=torch.float64, device=DEVICE)
        i, j = torch.nonzero(u < p, as_tuple=True)
        sources.append(i + a)
        targets.append(j)
    return torch.cat(sources).cpu().numpy(), torch.cat(targets).cpu().numpy()
