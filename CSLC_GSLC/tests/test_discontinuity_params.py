from math import pi

import pytest

from phase_discontinuities.params import DiscontinuityParams, WeightingScheme


def test_default_thresholds():
    params = DiscontinuityParams()
    assert params.discontinuity_bias_max == pi / 5
    assert params.discontinuity_std_max == pi / 2
    assert params.weighting_scheme is WeightingScheme.COHERENCE
    assert {s.value for s in WeightingScheme} == {"uniform", "amplitude", "coherence"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"coher_min": 1.5},
        {"coher_win": (8, 19)},
        {"coher_win": (9,)},
        {"n_min": 0},
        {"discontinuity_bias_max": 0.0},
        {"discontinuity_std_max": -1.0},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        DiscontinuityParams(**kwargs)
