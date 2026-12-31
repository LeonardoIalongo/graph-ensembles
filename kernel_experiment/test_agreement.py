"""Every option must agree with the NumPy reference and with release 0.3.5."""

import numpy as np
import pytest

import common
import graph_ensembles.sparse as ge
import networks
import opt_jax
import opt_numba
import opt_torch
import ref_numpy
from common import fit

OPTIONS = [ref_numpy, opt_numba, opt_torch, opt_jax]
SMALL_NETWORKS = networks.NETWORKS[:4]


@pytest.fixture(scope="module", params=SMALL_NETWORKS)
def case(request):
    """A network with the reference fit and the 0.3.5 model fitted on it."""
    x, y, num_edges = networks.load(request.param)
    delta = fit(ref_numpy.expected_edges, x, y, num_edges)
    old = ge.FitnessModel(
        num_vertices=len(x), prop_out=x, prop_in=y, num_edges=num_edges
    )
    old.fit()
    return x, y, num_edges, delta, old


def test_reference_fit_matches_old_release(case):
    x, y, num_edges, delta, old = case
    assert delta == pytest.approx(old.param[0], rel=1e-6)


@pytest.mark.parametrize("option", OPTIONS, ids=lambda m: m.__name__)
def test_fit(option, case):
    x, y, num_edges, delta, old = case
    assert fit(option.expected_edges, x, y, num_edges) == pytest.approx(delta, rel=1e-8)


@pytest.mark.parametrize("option", OPTIONS, ids=lambda m: m.__name__)
def test_expected_degrees(option, case):
    x, y, num_edges, delta, old = case
    k_out, k_in = option.expected_degrees(delta, x, y)
    assert k_out.sum() == pytest.approx(num_edges, rel=1e-8)
    assert k_in.sum() == pytest.approx(num_edges, rel=1e-8)
    np.testing.assert_allclose(k_out, old.expected_out_degree(), rtol=1e-6)
    np.testing.assert_allclose(k_in, old.expected_in_degree(), rtol=1e-6)


@pytest.mark.parametrize("option", OPTIONS, ids=lambda m: m.__name__)
def test_sample(option):
    """The average degrees over many samples match the expected degrees."""
    x, y, num_edges = networks.load(networks.NETWORKS[0])
    delta = fit(ref_numpy.expected_edges, x, y, num_edges)
    k_out, k_in = ref_numpy.expected_degrees(delta, x, y)

    num_samples = 400
    mean_out = np.zeros(len(x))
    mean_in = np.zeros(len(x))
    for seed in range(num_samples):
        sources, targets = option.sample(delta, x, y, seed)
        assert np.all(sources != targets)
        mean_out += np.bincount(sources, minlength=len(x)) / num_samples
        mean_in += np.bincount(targets, minlength=len(x)) / num_samples

    # A degree is a sum of independent draws, so its variance is at most its
    # mean; allow six standard errors.
    assert np.all(np.abs(mean_out - k_out) <= 6 * np.sqrt(k_out / num_samples))
    assert np.all(np.abs(mean_in - k_in) <= 6 * np.sqrt(k_in / num_samples))


@pytest.mark.parametrize("option", OPTIONS, ids=lambda m: m.__name__)
def test_many_blocks(option, monkeypatch):
    """Results do not depend on how the rows are split into blocks."""
    x, y, num_edges = networks.load(networks.NETWORKS[1])
    delta = fit(ref_numpy.expected_edges, x, y, num_edges)
    edges = ref_numpy.expected_edges(delta, x, y)
    k_out, k_in = ref_numpy.expected_degrees(delta, x, y)

    monkeypatch.setattr(common, "CHUNK_BYTES", 8 * len(x) * 50)  # 50 rows per block
    monkeypatch.setattr(opt_numba, "DRAW_BYTES", len(x) * 50)
    assert len(common.row_chunks(len(x))) > 2
    assert option.expected_edges(delta, x, y) == pytest.approx(edges, rel=1e-10)
    np.testing.assert_allclose(option.expected_degrees(delta, x, y)[0], k_out)
    np.testing.assert_allclose(option.expected_degrees(delta, x, y)[1], k_in)
    sources, targets = option.sample(delta, x, y, 0)
    assert np.all(sources != targets)
    assert len(sources) == pytest.approx(num_edges, abs=6 * np.sqrt(num_edges))
