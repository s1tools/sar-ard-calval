"""Tests of the arc residuals reported by the inversion."""

import numpy as np

from coregistration.analysis import rms_over_columns


def test_rms_over_columns_does_not_cancel_signs():
    # arc 0: +r and -r in two blocks, a signed mean would be 0
    res = np.array(
        [
            [[0.03, -0.01], [-0.03, 0.01]],
            [[np.nan, np.nan], [0.02, 0.0]],  # arc 1: only one block
        ]
    )
    out = rms_over_columns(res)

    np.testing.assert_allclose(out[0], [0.03, 0.01])
    np.testing.assert_allclose(out[1], [0.02, 0.0])


def test_rms_over_columns_arc_without_residual_is_nan_without_warning(recwarn):
    res = np.full((2, 3, 2), np.nan)
    res[0] = 0.1

    out = rms_over_columns(res)

    np.testing.assert_allclose(out[0], [0.1, 0.1])
    assert np.isnan(out[1]).all()
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
