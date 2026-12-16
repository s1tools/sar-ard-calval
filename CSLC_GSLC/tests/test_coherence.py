import numpy as np

from phase_discontinuities.coherence import coherence


def noise(shape, seed):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


def test_identical_images_and_constant_phase_are_coherent():
    im = noise((40, 50), 0)
    assert np.allclose(coherence(im, im, (5, 5)), 1, atol=1e-4)
    assert np.allclose(coherence(im, im * np.exp(1j * 0.7), (5, 5)), 1, atol=1e-4)


def test_independent_images_have_low_coherence():
    # expected value ~ sqrt(pi) / (2 sqrt(N)) ~ 0.09 for N = 81 samples
    c = coherence(noise((200, 200), 1), noise((200, 200), 2), (9, 9))
    assert 0.03 < c[10:-10, 10:-10].mean() < 0.2


def test_nan_are_excluded_without_bias():
    im = noise((40, 50), 3)
    other = im.copy()
    im[:, 25:] = np.nan  # half of the image is nodata
    c = coherence(im, other, (5, 5))
    assert np.isnan(c[:, 25:]).all()
    assert np.allclose(c[:, :25], 1, atol=1e-4)  # also next to the nodata
