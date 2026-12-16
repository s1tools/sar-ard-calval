"""Unit tests of the Estimator classes, on simulated offsets of a redundant graph."""

import warnings

import numpy as np
import pytest

from coregistration.graph import Edge, build_redundant_edges
from coregistration.inversion import (
    Estimator,
    L1IRLSEstimator,
    L1LinprogEstimator,
    L2Estimator,
    incidence_matrix,
    invert_offsets_blocks,
)

N = 8
K = 3
ESTIMATORS = [
    pytest.param(L2Estimator(), id="L2"),
    pytest.param(L1IRLSEstimator(), id="L1_IRLS"),
    pytest.param(L1LinprogEstimator(), id="L1_linprog"),
]


@pytest.fixture
def edges() -> list[Edge]:
    return build_redundant_edges(N, K)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def simulate(edges, rng, n_cols=None, noise=0.0):
    """
    True offsets of the images (the first one is the reference, 0) and the
    corresponding arc offsets t_ij = o_j - o_i + noise.
    """
    shape = (N,) if n_cols is None else (N, n_cols)
    o_true = rng.normal(0, 0.05, shape)
    o_true[0] = 0.0
    t = incidence_matrix(N, edges) @ o_true
    t = t + rng.normal(0, noise, t.shape) if noise else t
    return o_true, t


def test_estimators_are_estimators():
    assert isinstance(L2Estimator(), Estimator)
    assert isinstance(L1IRLSEstimator(), Estimator)
    assert isinstance(L1LinprogEstimator(), Estimator)
    with pytest.raises(TypeError):
        Estimator()  # abstract


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("weighted", [False, True])
def test_exact_recovery_without_noise(estimator, weighted, edges, rng):
    o_true, t = simulate(edges, rng)
    weights = rng.uniform(1, 5, len(edges)) if weighted else None

    o, residuals = estimator.invert_offsets(N, edges, t, weights=weights)

    np.testing.assert_allclose(o, o_true, atol=1e-10)
    np.testing.assert_allclose(residuals, 0, atol=1e-10)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("reference_index", [0, 3, N - 1])
def test_reference_image_offset_is_zero(estimator, reference_index, edges, rng):
    o_true, t = simulate(edges, rng)

    o, _ = estimator.invert_offsets(N, edges, t, reference_index=reference_index)

    assert o[reference_index] == 0.0
    # another reference only adds a constant to the offsets
    np.testing.assert_allclose(o, o_true - o_true[reference_index], atol=1e-10)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_two_columns_are_independent(estimator, edges, rng):
    """x and y share the system matrix but are solved independently."""
    _, t = simulate(edges, rng, n_cols=2, noise=0.01)
    weights = rng.uniform(1, 5, t.shape)

    o, residuals = estimator.invert_offsets(N, edges, t, weights=weights)

    assert o.shape == (N, 2) and residuals.shape == t.shape
    for k in range(2):
        o_k, res_k = estimator.invert_offsets(N, edges, t[:, k], weights=weights[:, k])
        np.testing.assert_allclose(o[:, k], o_k, atol=1e-10)
        np.testing.assert_allclose(residuals[:, k], res_k, atol=1e-10)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_residuals_are_arc_offsets_minus_fitted(estimator, edges, rng):
    _, t = simulate(edges, rng, noise=0.01)

    o, residuals = estimator.invert_offsets(N, edges, t)

    np.testing.assert_allclose(residuals, t - incidence_matrix(N, edges) @ o)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_disconnected_graph_raises(estimator):
    # two components: {0, 1, 2} and {3, 4, 5}
    edges = [Edge(0, 1), Edge(1, 2), Edge(0, 2), Edge(3, 4), Edge(4, 5), Edge(3, 5)]
    t = np.zeros(len(edges))
    with pytest.raises(ValueError, match="not connected"):
        estimator.invert_offsets(6, edges, t)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_invalid_weights_raise(estimator, edges, rng):
    _, t = simulate(edges, rng)
    with pytest.raises(AssertionError):
        estimator.invert_offsets(N, edges, t, weights=np.zeros(len(edges)))
    with pytest.raises(AssertionError):
        estimator.invert_offsets(N, edges, t, weights=np.ones(len(edges) - 1))


# --- L2 -------------------------------------------------------------------------


def test_l2_matches_normal_equations(edges, rng):
    """Equation 3: o = (A^T W A)^-1 A^T W t."""
    _, t = simulate(edges, rng, noise=0.02)
    w = rng.uniform(1, 5, len(edges))
    A = np.delete(incidence_matrix(N, edges), 0, axis=1)
    expected = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * t))

    o, _ = L2Estimator().invert_offsets(N, edges, t, weights=w)

    np.testing.assert_allclose(o[1:], expected, atol=1e-12)


def test_l2_uniform_weights_equal_unweighted(edges, rng):
    _, t = simulate(edges, rng, noise=0.02)
    o_unweighted, _ = L2Estimator().invert_offsets(N, edges, t)
    o_uniform, _ = L2Estimator().invert_offsets(N, edges, t, weights=np.full(len(edges), 7.0))
    np.testing.assert_allclose(o_uniform, o_unweighted, atol=1e-12)


def test_l2_weights_downweight_a_bad_arc(edges, rng):
    o_true, t = simulate(edges, rng, noise=0.002)
    t[2] += 0.4  # corrupted arc
    w = np.ones(len(edges))
    w[2] = 1e-4

    err_unweighted = np.abs(L2Estimator().invert_offsets(N, edges, t)[0] - o_true).max()
    err_weighted = np.abs(L2Estimator().invert_offsets(N, edges, t, weights=w)[0] - o_true).max()

    assert err_weighted < err_unweighted / 10


def test_l2_is_optimal_on_gaussian_noise_with_known_variances(edges, rng):
    """Inverse variance weights beat uniform weights when arcs have unequal noise."""
    sigma = rng.uniform(0.002, 0.05, len(edges))
    errors = {"uniform": [], "inverse_variance": []}
    for _ in range(200):
        o_true, t = simulate(edges, rng)
        t = t + rng.normal(0, sigma)
        for name, w in (("uniform", None), ("inverse_variance", 1 / sigma**2)):
            o, _ = L2Estimator().invert_offsets(N, edges, t, weights=w)
            errors[name].append(np.mean((o - o_true) ** 2))
    assert np.mean(errors["inverse_variance"]) < np.mean(errors["uniform"])


# --- L1 IRLS --------------------------------------------------------------------


L1_ESTIMATORS = [L1IRLSEstimator(), L1LinprogEstimator()]


@pytest.mark.parametrize("estimator", L1_ESTIMATORS)
def test_l1_is_robust_to_an_outlier_arc(estimator, edges, rng):
    o_true, t = simulate(edges, rng, noise=0.005)
    t[2] += 0.4  # outlier arc

    err_l2 = np.abs(L2Estimator().invert_offsets(N, edges, t)[0] - o_true).max()
    err_l1 = np.abs(estimator.invert_offsets(N, edges, t)[0] - o_true).max()

    assert err_l1 < 0.02
    assert err_l1 < err_l2 / 10


@pytest.mark.parametrize("weighted", [False, True])
def test_irls_reaches_the_linprog_objective(weighted, edges, rng):
    """The linear programming solution is the exact minimum of the weighted L1 norm."""
    _, t = simulate(edges, rng, noise=0.01)
    t[2] += 0.4
    w = rng.uniform(1, 3, len(edges)) if weighted else np.ones(len(edges))
    A = incidence_matrix(N, edges)

    irls = L1IRLSEstimator(max_iterations=500, tolerance=1e-10, delta=1e-8)
    o_irls, _ = irls.invert_offsets(N, edges, t, weights=w)
    o_lp, _ = L1LinprogEstimator().invert_offsets(N, edges, t, weights=w)

    objective = lambda o: np.sum(w * np.abs(t - A @ o))  # noqa: E731
    assert objective(o_irls) == pytest.approx(objective(o_lp), rel=1e-6)
    assert objective(o_lp) <= objective(o_irls) + 1e-12


def test_linprog_is_optimal_against_random_perturbations(edges, rng):
    _, t = simulate(edges, rng, noise=0.01)
    t[5] -= 0.3
    w = rng.uniform(1, 3, len(edges))
    A = incidence_matrix(N, edges)
    o, _ = L1LinprogEstimator().invert_offsets(N, edges, t, weights=w)
    best = np.sum(w * np.abs(t - A @ o))
    for _ in range(200):
        o_other = o + np.r_[0, rng.normal(0, 0.01, N - 1)]
        assert np.sum(w * np.abs(t - A @ o_other)) >= best - 1e-12


@pytest.mark.parametrize("estimator", L1_ESTIMATORS)
def test_l1_is_not_worse_than_l2_in_l1_norm(estimator, edges, rng):
    _, t = simulate(edges, rng, noise=0.01)
    t[5] -= 0.3
    A = incidence_matrix(N, edges)
    o_l2, _ = L2Estimator().invert_offsets(N, edges, t)
    o_l1, _ = estimator.invert_offsets(N, edges, t)
    assert np.abs(t - A @ o_l1).sum() <= np.abs(t - A @ o_l2).sum() + 1e-12


def test_l1_converges_in_few_iterations_without_noise(edges, rng):
    o_true, t = simulate(edges, rng)
    o, _ = L1IRLSEstimator(max_iterations=1).invert_offsets(N, edges, t)
    np.testing.assert_allclose(o, o_true, atol=1e-10)


def test_l1_warns_when_it_does_not_converge(edges, rng):
    _, t = simulate(edges, rng, noise=0.01)
    t[2] += 0.4
    with pytest.warns(RuntimeWarning, match="did not converge"):
        L1IRLSEstimator(max_iterations=2, tolerance=1e-12).invert_offsets(N, edges, t)


def test_l1_does_not_warn_when_it_converges(edges, rng):
    _, t = simulate(edges, rng, noise=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        L1IRLSEstimator(max_iterations=1000).invert_offsets(N, edges, t)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_iterations": 0}, {"tolerance": 0}, {"delta": 0}, {"delta": -1e-3}],
)
def test_l1_invalid_parameters(kwargs):
    with pytest.raises(AssertionError):
        L1IRLSEstimator(**kwargs)


@pytest.mark.parametrize("method", ["highs", "highs-ds", "highs-ipm"])
def test_linprog_methods_reach_the_same_objective(method, edges, rng):
    """
    With uniform weights the L1 solution is not unique (ties between arcs), so the
    solvers can return different offsets with the same minimal objective.
    """
    _, t = simulate(edges, rng, noise=0.01)
    t[2] += 0.4
    A = incidence_matrix(N, edges)
    o_ref, _ = L1LinprogEstimator().invert_offsets(N, edges, t)
    o, _ = L1LinprogEstimator(method=method).invert_offsets(N, edges, t)
    assert np.abs(t - A @ o).sum() == pytest.approx(np.abs(t - A @ o_ref).sum(), rel=1e-9)


def test_estimators_are_frozen_dataclasses():
    est = L1IRLSEstimator(max_iterations=10)
    assert est == L1IRLSEstimator(max_iterations=10)
    assert est != L1IRLSEstimator(max_iterations=11)
    with pytest.raises(AttributeError):
        est.delta = 1.0  # frozen
    assert L2Estimator() == L2Estimator()
    assert L1LinprogEstimator() == L1LinprogEstimator()


# --- blocks ---------------------------------------------------------------------


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_blocks_match_independent_inversions(estimator, edges, rng):
    n_blocks = 5
    o_true, t = simulate(edges, rng, n_cols=n_blocks, noise=0.01)
    w = rng.uniform(1, 5, t.shape)

    o, residuals = invert_offsets_blocks(N, edges, t, weights=w, estimator=estimator)

    assert o.shape == (N, n_blocks) and residuals.shape == t.shape
    for b in range(n_blocks):
        o_b, res_b = estimator.invert_offsets(N, edges, t[:, b], weights=w[:, b])
        np.testing.assert_allclose(o[:, b], o_b, atol=1e-10)
        np.testing.assert_allclose(residuals[:, b], res_b, atol=1e-10)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_blocks_ignore_missing_arcs(estimator, edges, rng):
    """NaN arcs are left out; the other arcs still determine the offsets."""
    o_true, t = simulate(edges, rng, n_cols=2)
    t[[0, 4], 1] = np.nan  # redundant graph: two arcs missing in block 1

    o, residuals = invert_offsets_blocks(N, edges, t, estimator=estimator)

    np.testing.assert_allclose(o, o_true, atol=1e-10)
    assert np.isnan(residuals[[0, 4], 1]).all()
    assert not np.isnan(residuals[[0, 4], 0]).any()


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_blocks_disconnected_block_is_nan(estimator, rng):
    edges = build_redundant_edges(N, 1)  # a chain: any missing arc disconnects it
    _, t = simulate(edges, rng, n_cols=2)
    t[3, 1] = np.nan

    o, residuals = invert_offsets_blocks(N, edges, t, estimator=estimator)

    assert not np.isnan(o[:, 0]).any()
    assert np.isnan(o[:, 1]).all()
    assert np.isnan(residuals[:, 1]).all()
