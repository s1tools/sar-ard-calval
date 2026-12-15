"""Inversion of the redundant graph of pair offsets (ATBD section 2.1.2)."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import optimize, sparse

if TYPE_CHECKING:
    from coregistration.graph import Edge


class GraphNotConnectedError(ValueError):
    """The available arcs do not connect all the images: the offsets are undetermined."""


class EstimationFailedError(RuntimeError):
    """The estimator failed to solve the problem (numerical failure of the solver)."""


def incidence_matrix(n_nodes: int, edges: list[Edge]) -> np.ndarray:
    """
    Full M x N incidence matrix of the graph: +1 at the column of image j and -1 at
    the column of image i, for each arc (i, j).
    """
    A_full = np.zeros((len(edges), n_nodes))
    for row, edge in enumerate(edges):
        A_full[row, edge.j] = 1.0
        A_full[row, edge.i] = -1.0
    return A_full


def _system_matrices(
    n_nodes: int, edges: list[Edge], reference_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Full M x N incidence matrix, and the M x (N-1) matrix A without the column of the
    reference image. Raises GraphNotConnectedError (a ValueError) if the graph is not
    connected (A is rank deficient).
    """
    assert 0 <= reference_index < n_nodes
    A_full = incidence_matrix(n_nodes, edges)
    A = np.delete(A_full, reference_index, axis=1)
    # at least N-1 arcs are needed to connect N images (this also covers no arc at all)
    if len(edges) < n_nodes - 1 or np.linalg.matrix_rank(A) < n_nodes - 1:
        raise GraphNotConnectedError("The graph is not connected (A is rank deficient)")
    return A_full, A


def invert_offsets_l2(
    n_nodes: int,
    edges: list[Edge],
    t: np.ndarray,
    reference_index: int = 0,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Global L2 inversion of the redundant graph (ATBD section 2.1.2), unweighted or
    weighted.

    Solves A o + eps = t, with t_ij = o_j - o_i + eps_ij (Equation 1), where A is the
    M x (N-1) incidence matrix (+1 at the column of image j, -1 at the column of
    image i, the column of the reference image removed). The reference offset is 0.

    Without weights, the solution minimizes ||A o - t||^2. With weights w_ij > 0 it is
    the weighted least squares solution o = (A^T W A)^-1 A^T W t, W = diag(w_ij)
    (Equation 3), computed by solving the least-squares problem of the rows scaled by
    sqrt(w_ij), which is better conditioned than the normal equations.

    Args:
        n_nodes: number of images N.
        edges: the M arcs (i, j).
        t: arc offset estimates, shape (M,) or (M, 2) (e.g. x and y columns, which are
            independent and share the same system matrix).
        reference_index: index of the reference image, whose offset is 0.
        weights: optional arc weights w_ij > 0, same shape as t (so x and y can have
            different weights). Only the relative values matter.

    Returns:
        o: offsets of the N images w.r.t. the reference, shape (N,) or (N, 2).
        residuals: r_ij = t_ij - (o_j - o_i), shape (M,) or (M, 2). They are not
            weighted.
    """
    t = np.asarray(t, dtype=float)
    assert t.shape[0] == len(edges), "t must have one row per edge"
    A_full, A = _system_matrices(n_nodes, edges, reference_index)

    if weights is None:
        o_unknown, *_ = np.linalg.lstsq(A, t, rcond=None)
    else:
        weights = np.asarray(weights, dtype=float)
        assert weights.shape == t.shape, "weights must have the same shape as t"
        assert np.all(np.isfinite(weights)) and np.all(weights > 0), "weights must be > 0"
        sqrt_w = np.sqrt(weights)
        if t.ndim == 1:
            o_unknown, *_ = np.linalg.lstsq(sqrt_w[:, None] * A, sqrt_w * t, rcond=None)
        else:  # the weights of each column are different: one solve per column
            o_unknown = np.column_stack(
                [
                    np.linalg.lstsq(sqrt_w[:, k, None] * A, sqrt_w[:, k] * t[:, k], rcond=None)[0]
                    for k in range(t.shape[1])
                ]
            )

    o = np.insert(o_unknown, reference_index, 0.0, axis=0)
    residuals = t - A_full @ o
    return o, residuals


class Estimator(ABC):
    """
    Estimator of the offsets of the images from the arc offsets of the redundant graph
    (ATBD section 2.1.2). All the estimators rely on the same system matrix and differ
    by the loss function.
    """

    @abstractmethod
    def invert_offsets(
        self,
        n_nodes: int,
        edges: list[Edge],
        t: np.ndarray,
        reference_index: int = 0,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Solve A o + eps = t, with t_ij = o_j - o_i + eps_ij (see invert_offsets_l2 for
        the arguments).

        Returns:
            o: offsets of the N images w.r.t. the reference, shape (N,) or (N, 2).
            residuals: r_ij = t_ij - (o_j - o_i), same shape as t, not weighted.
        """


@dataclass(frozen=True)
class L2Estimator(Estimator):
    """
    Least squares, unweighted or weighted (Equation 3), see invert_offsets_l2.
    """

    def invert_offsets(self, n_nodes, edges, t, reference_index=0, weights=None):
        return invert_offsets_l2(n_nodes, edges, t, reference_index, weights)


@dataclass(frozen=True)
class L1IRLSEstimator(Estimator):
    """
    L1 inversion of the redundant graph (ATBD section 2.1.2, Equation 4): minimizes
    sum_ij w_ij |o_j - o_i - t_ij|, which is much less sensitive to outlier arcs than
    least squares and keeps all the arcs (so the graph connectivity is preserved).

    It is solved by iteratively reweighted least squares (IRLS, Equation 5): starting
    from the (weighted) L2 solution, the weights are updated as
    w_ij^(k+1) = w_ij / max(|r_ij^(k)|, delta) and the weighted L2 problem is solved
    again, until the offsets change by less than tolerance.

    Prefer L1LinprogEstimator for the L1 norm: it gives the exact solution, has no
    convergence parameters, and is faster than the IRLS on large graphs (about 5x for
    60 images in simulations). The IRLS is approximate (delta and tolerance), and can
    stop at max_iterations without converging (a RuntimeWarning is then raised).
    """

    max_iterations: int = 300
    """
    Maximum number of IRLS iterations.
    """
    tolerance: float = 1e-5
    """
    Convergence threshold on the max change of the offsets between two iterations (same
    unit as t, pixels).
    """
    delta: float = 1e-6
    """
    Small positive constant (same unit as t, pixels) avoiding a division by zero in the
    weights.
    """

    def __post_init__(self):
        assert self.max_iterations >= 1, "max_iterations must be >= 1"
        assert self.tolerance > 0 and self.delta > 0, "tolerance and delta must be > 0"

    def invert_offsets(self, n_nodes, edges, t, reference_index=0, weights=None):
        """
        t can have several columns (e.g. x and y): they are independent and each one has
        its own weights during the iterations.
        """
        t = np.asarray(t, dtype=float)
        if t.ndim == 2:
            if weights is not None:
                weights = np.asarray(weights, dtype=float)
                assert weights.shape == t.shape, "weights must have the same shape as t"
            results = [
                self.invert_offsets(
                    n_nodes,
                    edges,
                    t[:, k],
                    reference_index,
                    None if weights is None else weights[:, k],
                )
                for k in range(t.shape[1])
            ]
            return (
                np.column_stack([o for o, _ in results]),
                np.column_stack([r for _, r in results]),
            )

        base_weights = (
            np.ones_like(t) if weights is None else np.asarray(weights, dtype=float)
        )
        o, residuals = invert_offsets_l2(
            n_nodes, edges, t, reference_index, base_weights
        )
        for _ in range(self.max_iterations):
            w = base_weights / np.maximum(np.abs(residuals), self.delta)
            o_new, residuals = invert_offsets_l2(n_nodes, edges, t, reference_index, w)
            change = np.max(np.abs(o_new - o))
            o = o_new
            if change < self.tolerance:
                break
        else:
            warnings.warn(
                f"IRLS did not converge in {self.max_iterations} iterations "
                f"(last change of the offsets {change:.2e}, tolerance "
                f"{self.tolerance:.2e}): the L1 solution is approximate",
                RuntimeWarning,
                stacklevel=2,
            )
        return o, residuals


@dataclass(frozen=True)
class L1LinprogEstimator(Estimator):
    """
    L1 inversion of the redundant graph (ATBD section 2.1.2, Equation 4), solved
    exactly by linear programming: minimize sum_ij w_ij s_ij over the offsets o and the
    slack variables s_ij >= 0, with -s_ij <= o_j - o_i - t_ij <= s_ij. The constraint
    matrix is sparse and is solved with the HiGHS solvers of scipy.

    This is the preferred L1 estimator. Unlike the IRLS (L1IRLSEstimator), it is exact,
    does not need iterations or a tolerance, and is faster on large graphs. The
    solution is not unique when the data are degenerate (any solution is returned).

    References for this linear programming formulation of the L1 norm (one slack per
    residual). They do not include the weights w_ij, which are an extension here:
    - L. Vandenberghe, "Piecewise-linear optimization", EE236A lecture notes, UCLA,
      slides "l1-Norm approximation":
      https://www.seas.ucla.edu/~vandenbe/ee236a/lectures/pwl.pdf
    - R. Vanderbei, "ORF 522, Lecture 9: Regression", Princeton, slide "Least Absolute
      Deviation Regression via Linear Programming":
      https://vanderbei.princeton.edu/522/Fall12/lectures/lec9.pdf
    - Wikipedia, "Least absolute deviations", section "Solution using linear
      programming": https://en.wikipedia.org/wiki/Least_absolute_deviations
    """

    method: Literal["highs", "highs-ds", "highs-ipm"] = "highs"
    """
    HiGHS solver of scipy.optimize.linprog (automatic choice, dual simplex, or
    interior point).
    """

    def invert_offsets(self, n_nodes, edges, t, reference_index=0, weights=None):
        """
        t can have several columns (e.g. x and y): they are independent and solved
        separately.
        """
        t = np.asarray(t, dtype=float)
        assert t.shape[0] == len(edges), "t must have one row per edge"
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            assert weights.shape == t.shape, "weights must have the same shape as t"
            assert np.all(np.isfinite(weights)) and np.all(weights > 0), (
                "weights must be > 0"
            )

        A_full, A = _system_matrices(n_nodes, edges, reference_index)
        n_unknowns, n_arcs = A.shape[1], A.shape[0]

        # variables [o (N-1), s (M)]; constraints A o - s <= t and -A o - s <= -t
        A_sparse = sparse.csr_matrix(A)
        identity = sparse.identity(n_arcs, format="csr")
        A_ub = sparse.vstack(
            [
                sparse.hstack([A_sparse, -identity]),
                sparse.hstack([-A_sparse, -identity]),
            ],
            format="csr",
        )
        bounds = [(None, None)] * n_unknowns + [(0, None)] * n_arcs

        columns = [t] if t.ndim == 1 else [t[:, k] for k in range(t.shape[1])]
        weight_columns = (
            [None] * len(columns)
            if weights is None
            else ([weights] if t.ndim == 1 else [weights[:, k] for k in range(t.shape[1])])
        )

        o_columns = []
        for t_k, w_k in zip(columns, weight_columns):
            cost = np.r_[
                np.zeros(n_unknowns), np.ones(n_arcs) if w_k is None else w_k
            ]
            result = optimize.linprog(
                cost,
                A_ub=A_ub,
                b_ub=np.r_[t_k, -t_k],
                bounds=bounds,
                method=self.method,
            )
            if not result.success:
                raise EstimationFailedError(
                    f"Linear programming failed: {result.message}"
                )
            o_columns.append(np.insert(result.x[:n_unknowns], reference_index, 0.0))

        o = o_columns[0] if t.ndim == 1 else np.column_stack(o_columns)
        return o, t - A_full @ o


def connected_columns(
    n_nodes: int, edges: list[Edge], valid: np.ndarray
) -> np.ndarray:
    """
    For each column (block or pixel), whether the arcs available in it connect all the
    images, so that the inversion is possible. The arcs are not oriented here: an arc
    i -> j links the images i and j in both directions (a measure t_ij = o_j - o_i
    can be used to get either offset from the other).

    Args:
        valid: boolean array of shape (M, B), True where the arc has an estimate.

    Returns:
        boolean array of shape (B,).
    """
    valid = np.asarray(valid, dtype=bool)
    assert valid.shape[0] == len(edges)
    # the connectivity only depends on the set of available arcs: test each distinct
    # set once
    patterns, inverse = np.unique(valid, axis=1, return_inverse=True)
    connected = np.zeros(patterns.shape[1], dtype=bool)
    for p in range(patterns.shape[1]):
        parent = list(range(n_nodes))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for edge, ok in zip(edges, patterns[:, p]):
            if ok:
                parent[find(edge.i)] = find(edge.j)
        connected[p] = len({find(a) for a in range(n_nodes)}) == 1
    return connected[inverse.ravel()]


def invert_offsets_blocks(
    n_nodes: int,
    edges: list[Edge],
    t: np.ndarray,
    reference_index: int = 0,
    weights: np.ndarray | None = None,
    estimator: Estimator = L2Estimator(),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Global inversion (see Estimator) done independently on each block (or, more
    generally, on each column: it is also used for pixels).
    Arcs without an estimate (NaN) in a block are left out of its inversion. A block
    whose remaining arcs do not connect all the images gets NaN (expected, silent). A
    block where the estimator fails (EstimationFailedError) also gets NaN, and a
    RuntimeWarning reports the number of failed blocks, so that one failure does not
    abort the others. Any other exception is not caught.

    Args:
        n_nodes: number of images N.
        edges: the M arcs (i, j).
        t: arc offsets, shape (M, B) for B blocks (one component, x or y), NaN where
            missing.
        reference_index: index of the reference image, whose offset is 0.
        weights: optional arc weights, shape (M, B), for the weighted estimator. They
            must be > 0 where t is not NaN.
        estimator: estimator used on each block.

    Returns:
        o: offsets of the N images w.r.t. the reference, shape (N, B).
        residuals: r_ij = t_ij - (o_j - o_i), shape (M, B), NaN where t is NaN.
    """
    t = np.asarray(t, dtype=float)
    assert t.ndim == 2 and t.shape[0] == len(edges), "t must have shape (M, B)"
    if weights is not None:
        assert weights.shape == t.shape, "weights must have the same shape as t"

    o = np.full((n_nodes, t.shape[1]), np.nan)
    residuals = np.full(t.shape, np.nan)
    failures = []

    for b in range(t.shape[1]):
        valid = ~np.isnan(t[:, b])
        valid_edges = [edge for edge, ok in zip(edges, valid) if ok]
        try:
            o[:, b], residuals[valid, b] = estimator.invert_offsets(
                n_nodes,
                valid_edges,
                t[valid, b],
                reference_index,
                weights=None if weights is None else weights[valid, b],
            )
        except GraphNotConnectedError:  # the valid arcs do not connect all the images
            pass
        except EstimationFailedError as error:
            failures.append((b, error))
    if failures:
        warnings.warn(
            f"The estimator failed on {len(failures)} of {t.shape[1]} columns (set to "
            f"NaN), first failure at column {failures[0][0]}: {failures[0][1]}",
            RuntimeWarning,
            stacklevel=2,
        )
    return o, residuals
