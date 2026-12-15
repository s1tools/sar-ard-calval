"""Tests of the handling of degenerate weights and of failures of the estimators."""

import numpy as np
import pytest
from scipy import optimize

from coregistration.analysis import arc_weights
from coregistration.graph import Edge
from coregistration.inversion import (
    EstimationFailedError,
    Estimator,
    GraphNotConnectedError,
    L1LinprogEstimator,
    L2Estimator,
    invert_offsets_blocks,
)

EDGES = [Edge(0, 1), Edge(0, 2), Edge(1, 2)]


# --- weights ----------------------------------------------------------------------


def test_arc_weights_inverse_variance():
    n_points = np.array([100.0, 50.0])
    std = np.array([[0.1, 0.2], [0.1, 0.2]])
    w = arc_weights("Inverse_Variance", n_points, std)
    np.testing.assert_allclose(w, [[1e4, 2.5e3], [5e3, 1.25e3]])


def test_arc_weights_inverse_std():
    n_points = np.array([100.0, 50.0])
    std = np.array([[0.1, 0.2], [0.1, 0.2]])
    w = arc_weights("Inverse_Std", n_points, std)
    np.testing.assert_allclose(w, [[100.0, 50.0], [np.sqrt(50) / 0.1, np.sqrt(50) / 0.2]])


def test_arc_weights_inverse_std_is_the_inverse_of_the_std_of_the_mean():
    # sigma_mean = sigma / sqrt(n): the weights are 1 / sigma_mean (Inverse_Std) and
    # 1 / sigma_mean^2 (Inverse_Variance)
    n_points = np.array([4.0, 25.0, 9.0])
    std = np.array([[0.1, 0.3], [0.2, 0.5], [0.4, 0.6]])
    sigma_mean = std / np.sqrt(n_points)[:, None]
    np.testing.assert_allclose(arc_weights("Inverse_Std", n_points, std), 1 / sigma_mean)
    np.testing.assert_allclose(
        arc_weights("Inverse_Variance", n_points, std), 1 / sigma_mean**2
    )


@pytest.mark.parametrize("weighting", ["Inverse_Variance", "Inverse_Std"])
@pytest.mark.parametrize("bad_std", [0.0, np.nan, np.inf])
def test_arc_weights_degenerate_std_raises(weighting, bad_std):
    std = np.array([[0.1, 0.1], [0.1, bad_std], [0.1, 0.1]])
    with pytest.raises(ValueError, match=r"pairs \(rows of agg_df\) \[1\]"):
        arc_weights(weighting, np.array([10.0, 10.0, 10.0]), std)


def test_arc_weights_uniform_ignores_the_std():
    std = np.zeros((3, 2))
    assert arc_weights("Uniform", np.array([10.0, 10.0, 10.0]), std) is None


# --- failures of the estimators on a block ---------------------------------------


class FailsOnMarker(Estimator):
    """L2, but fails (EstimationFailedError) if an arc offset is the marker 999."""

    def invert_offsets(self, n_nodes, edges, t, reference_index=0, weights=None):
        if np.any(t == 999.0):
            raise EstimationFailedError("marker")
        return L2Estimator().invert_offsets(n_nodes, edges, t, reference_index, weights)


class RaisesValueError(Estimator):
    def invert_offsets(self, n_nodes, edges, t, reference_index=0, weights=None):
        raise ValueError("unrelated problem")


def make_t(n_blocks=4):
    # o = (0, 0.1, 0.3): t01 = 0.1, t02 = 0.3, t12 = 0.2, same in each block
    return np.tile(np.array([[0.1], [0.3], [0.2]]), (1, n_blocks))


def test_a_failed_block_is_nan_and_the_others_are_inverted_with_a_warning():
    t = make_t()
    t[0, 2] = 999.0

    with pytest.warns(RuntimeWarning, match=r"failed on 1 of 4 columns.*column 2"):
        o, residuals = invert_offsets_blocks(3, EDGES, t, estimator=FailsOnMarker())

    assert np.isnan(o[:, 2]).all() and np.isnan(residuals[:, 2]).all()
    for b in (0, 1, 3):
        np.testing.assert_allclose(o[:, b], [0.0, 0.1, 0.3])


def test_a_disconnected_block_is_nan_without_warning(recwarn):
    t = make_t()
    t[:, 1] = np.nan  # no arc in block 1
    t[1:, 3] = np.nan  # only the arc 0-1 in block 3: image 2 not reached

    o, _ = invert_offsets_blocks(3, EDGES, t)

    assert np.isnan(o[:, 1]).all() and np.isnan(o[:, 3]).all()
    np.testing.assert_allclose(o[:, 0], [0.0, 0.1, 0.3])
    assert not recwarn.list


def test_an_unrelated_value_error_is_not_hidden():
    with pytest.raises(ValueError, match="unrelated problem"):
        invert_offsets_blocks(3, EDGES, make_t(), estimator=RaisesValueError())


def test_graph_not_connected_is_a_value_error():
    assert issubclass(GraphNotConnectedError, ValueError)


def test_linprog_failure_raises_estimation_failed(monkeypatch):
    class Failed:
        success = False
        message = "numerical difficulties"

    monkeypatch.setattr(optimize, "linprog", lambda *a, **k: Failed())

    with pytest.raises(EstimationFailedError, match="numerical difficulties"):
        L1LinprogEstimator().invert_offsets(3, EDGES, make_t(1)[:, 0])
