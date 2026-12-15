import numpy as np
import pytest

from phase_discontinuities.discontinuity import centered_phase, coherent_mask, phase_discontinuity
from phase_discontinuities.params import DiscontinuityParams, WeightingScheme


def params(scheme, n_min=10):
    return DiscontinuityParams(weighting_scheme=scheme, n_min=n_min)


def test_coherent_mask_needs_both_coherences_and_ignores_nan():
    c1 = np.array([0.9, 0.9, 0.5, np.nan, 0.7])
    c2 = np.array([0.9, 0.5, 0.9, 0.9, 0.9])
    assert coherent_mask(c1, c2, 0.7).tolist() == [True, False, False, False, False]  # > not >=


@pytest.mark.parametrize("scheme", list(WeightingScheme))
def test_constant_phase_is_recovered(scheme):
    rng = np.random.default_rng(0)
    amp = rng.uniform(0.5, 2, 100)
    d = amp * np.exp(1j * 0.3)
    coh = rng.uniform(0.7, 1, 100)
    result = phase_discontinuity(d, np.ones(100, bool), coh, coh, params(scheme))
    assert result.phi_disc == pytest.approx(0.3)
    assert result.z_abs == pytest.approx(1)
    assert result.n_pixels == 100 and result.valid


def test_weights_and_mask():
    # two pixels: phase 0.0 (weak, amplitude 1, coherence 0.1) and 1.0 (strong, 3, 0.9); the
    # third, phase 2.0, is out of the mask
    d = np.array([1.0, 3.0 * np.exp(1j), 5.0 * np.exp(2j)])
    mask = np.array([True, True, False])
    coh = np.array([0.1, 0.9, 0.9])
    uniform = phase_discontinuity(d, mask, coh, coh, params(WeightingScheme.UNIFORM))
    amplitude = phase_discontinuity(d, mask, coh, coh, params(WeightingScheme.AMPLITUDE))
    coherence = phase_discontinuity(d, mask, coh, coh, params(WeightingScheme.COHERENCE))
    assert uniform.phi_disc == pytest.approx(0.5)  # mean of the unit complex numbers 1, e^{j}
    assert amplitude.phi_disc == pytest.approx(np.angle(1 + 3 * np.exp(1j)))
    assert 0.5 < amplitude.phi_disc < coherence.phi_disc < 1.0  # more weight to the strong pixel
    assert uniform.z_abs < 1


def test_wrapping_does_not_bias_the_average():
    # phases around pi: the mean of the unit complex numbers is near pi, not near 0
    d = np.exp(1j * np.array([np.pi - 0.1, -np.pi + 0.1]))
    coh = np.ones(2)
    result = phase_discontinuity(d, np.ones(2, bool), coh, coh, params(WeightingScheme.UNIFORM, 1))
    assert abs(abs(result.phi_disc) - np.pi) < 1e-9


def test_too_few_pixels_is_not_valid():
    d = np.exp(1j * np.zeros(5))
    coh = np.ones(5)
    assert not phase_discontinuity(d, np.ones(5, bool), coh, coh, params(WeightingScheme.UNIFORM, 10)).valid
    empty = phase_discontinuity(d, np.zeros(5, bool), coh, coh, params(WeightingScheme.UNIFORM))
    assert empty.n_pixels == 0 and not empty.valid and np.isnan(empty.phi_disc)


def test_centered_phase_removes_the_discontinuity():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.2, 5000)
    d = np.exp(1j * (3.0 + noise))  # around pi: the centered phase must not wrap to +-pi
    mask = np.ones(d.shape, bool)
    coh = np.ones(d.shape)
    result = phase_discontinuity(d, mask, coh, coh, params(WeightingScheme.UNIFORM))
    centered, sigma = centered_phase(d, mask, result.z)
    assert abs(centered.mean()) < 0.01
    assert sigma == pytest.approx(0.2, rel=0.05)


def test_centered_phase_is_nan_outside_the_mask():
    d = np.exp(1j * np.array([0.1, 0.2, 5.0]))
    mask = np.array([True, True, False])
    centered, sigma = centered_phase(d, mask, np.exp(0.15j))
    assert np.isnan(centered[2]) and sigma == pytest.approx(0.05)
    assert np.isnan(centered_phase(d, np.zeros(3, bool), 1.0)[1])
