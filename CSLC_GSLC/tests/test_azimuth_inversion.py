import numpy as np
import pandas as pd
import pytest

from coregistration.inversion import GraphNotConnectedError, L1LinprogEstimator, L2Estimator
from coregistration.params import RedundantGraphParams
from phase_discontinuities.inversion import invert_azimuth_offsets

DATES = ["2026-08-03", "2026-08-09", "2026-08-15", "2026-08-21"]
TRUE = np.array([0.0, 0.2, -0.1, 0.35])


def make_pairs(k_pairs, noise=None, sigma=0.05):
    rows = [(r, s) for r, s in k_pairs]
    t = [TRUE[DATES.index(s)] - TRUE[DATES.index(r)] for r, s in rows]
    if noise is not None:
        t = np.asarray(t) + noise
    return pd.DataFrame(
        {"refdate": [r for r, _ in rows], "secdate": [s for _, s in rows], "offset_m": t, "sigma_m": sigma}
    )


ALL = [(DATES[i], DATES[j]) for i in range(4) for j in range(i + 1, 4)]


@pytest.mark.parametrize("estimator,weighting", [(L2Estimator(), "Inverse_Variance"), (L1LinprogEstimator(), "Inverse_Std"), (L2Estimator(), "Uniform")])
def test_recovers_offsets_without_noise(estimator, weighting):
    params = RedundantGraphParams(estimator=estimator, weighting=weighting)
    offsets, residuals = invert_azimuth_offsets(make_pairs(ALL), params)
    assert list(offsets.date) == DATES
    np.testing.assert_allclose(offsets.offset_m, TRUE, atol=1e-8)
    np.testing.assert_allclose(residuals.residual_m, 0, atol=1e-8)


def test_reference_index_sets_the_zero():
    params = RedundantGraphParams(reference_index=2, estimator=L2Estimator(), weighting="Uniform")
    offsets, _ = invert_azimuth_offsets(make_pairs(ALL), params)
    np.testing.assert_allclose(offsets.offset_m, TRUE - TRUE[2], atol=1e-8)


def test_weighting_downweights_noisy_pair():
    pairs = make_pairs(ALL)
    pairs.loc[0, "offset_m"] += 1.0  # outlier on the pair (0, 1)
    pairs.loc[0, "sigma_m"] = 100.0
    params = RedundantGraphParams(estimator=L2Estimator(), weighting="Inverse_Variance")
    weighted, _ = invert_azimuth_offsets(pairs, params)
    unweighted, _ = invert_azimuth_offsets(
        pairs, RedundantGraphParams(estimator=L2Estimator(), weighting="Uniform")
    )
    assert np.abs(weighted.offset_m - TRUE).max() < np.abs(unweighted.offset_m - TRUE).max()


def test_not_connected_graph():
    pairs = make_pairs([(DATES[0], DATES[1]), (DATES[2], DATES[3])])
    with pytest.raises(GraphNotConnectedError):
        invert_azimuth_offsets(pairs, RedundantGraphParams(estimator=L2Estimator(), weighting="Uniform"))


def test_zero_sigma_is_rejected_with_a_weighting():
    pairs = make_pairs(ALL)
    pairs.loc[0, "sigma_m"] = 0.0
    with pytest.raises(ValueError):
        invert_azimuth_offsets(pairs, RedundantGraphParams(estimator=L2Estimator(), weighting="Inverse_Std"))
