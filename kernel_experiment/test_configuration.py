"""The configuration model: every option reproduces the observed degrees and
agrees with the NumPy reference and with NEMtropy."""

import numpy as np
import pytest

import networks
import opt_jax
import opt_numba
import opt_torch
import ref_nemtropy
import ref_numpy
from common import fit_degrees

OPTIONS = [ref_numpy, opt_numba, opt_torch, opt_jax]
SMALL_NETWORKS = networks.NETWORKS[:4]


def scaled(x, y):
    """Parameters in a form that can be compared between two fits.

    Multiplying every x and dividing every y by the same number changes no
    probability, so only x_i sum(y) and y_j sum(x) are determined.
    """
    return np.concatenate([x * y.sum(), y * x.sum()])


@pytest.fixture(scope="module", params=SMALL_NETWORKS)
def case(request):
    """A network with the reference fit of its degrees."""
    k_out, k_in, _ = networks.load(request.param)
    x, y, _ = fit_degrees(ref_numpy.expected_degrees, k_out, k_in)
    return k_out, k_in, x, y


def test_reference_matches_nemtropy(case):
    k_out, k_in, x, y = case
    nem_x, nem_y, _ = ref_nemtropy.fit_degrees(k_out, k_in)
    np.testing.assert_allclose(scaled(nem_x, nem_y), scaled(x, y), rtol=1e-5)
    nem_out, nem_in = ref_numpy.expected_degrees(1.0, nem_x, nem_y)
    np.testing.assert_allclose(nem_out, k_out, atol=1e-6)
    np.testing.assert_allclose(nem_in, k_in, atol=1e-6)


@pytest.mark.parametrize("option", OPTIONS, ids=lambda m: m.__name__)
def test_fit(option, case):
    k_out, k_in, x, y = case
    fit_x, fit_y, _ = fit_degrees(option.expected_degrees, k_out, k_in)
    np.testing.assert_allclose(scaled(fit_x, fit_y), scaled(x, y), rtol=1e-6)
    expected_out, expected_in = option.expected_degrees(1.0, fit_x, fit_y)
    np.testing.assert_allclose(expected_out, k_out, rtol=1e-7)
    np.testing.assert_allclose(expected_in, k_in, rtol=1e-7)


@pytest.mark.parametrize("option", OPTIONS, ids=lambda m: m.__name__)
def test_sample(option):
    """The average degrees over many samples match the observed degrees."""
    k_out, k_in, _ = networks.load(networks.NETWORKS[0])
    x, y, _ = fit_degrees(ref_numpy.expected_degrees, k_out, k_in)

    num_samples = 400
    mean_out = np.zeros(len(x))
    mean_in = np.zeros(len(x))
    for seed in range(num_samples):
        sources, targets = option.sample(1.0, x, y, seed)
        assert np.all(sources != targets)
        mean_out += np.bincount(sources, minlength=len(x)) / num_samples
        mean_in += np.bincount(targets, minlength=len(x)) / num_samples

    # A degree is a sum of independent draws, so its variance is at most its
    # mean; allow six standard errors.
    assert np.all(np.abs(mean_out - k_out) <= 6 * np.sqrt(k_out / num_samples))
    assert np.all(np.abs(mean_in - k_in) <= 6 * np.sqrt(k_in / num_samples))
