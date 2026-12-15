"""
Inversion of the azimuth offsets of the pairs of dates, estimated from the phase discontinuities
at the burst edges, to get the offset of each date with respect to a single reference date.

Same model and estimators as the inversion of the image offsets of the coregistration package
(ATBD 2.1.2): t_ij = o_j - o_i + eps_ij for each pair (i, j), solved with the estimator, the
reference index and the weighting of RedundantGraphParams. The pairs are those of the table
(not built from K): the graph must be connected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from coregistration.analysis import arc_weights
from coregistration.graph import Edge
from coregistration.params import RedundantGraphParams


def invert_azimuth_offsets(
    pairs: pd.DataFrame, graph_params: RedundantGraphParams
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Offsets of the dates with respect to the reference date (graph_params.reference_index, in
    the sorted dates of the pairs), from the offsets of the pairs.

    Args:
        pairs: one row per pair, columns refdate, secdate (ISO dates), offset_m (offset of the
            second date with respect to the first one, in meters) and sigma_m (in meters, used
            by the weighting). sigma_m is the dispersion of the pixels of the pair (sigma_c
            converted to meters), not the std of the estimate of the pair offset, which would
            be about sigma_c / sqrt(N_eff), with N_eff the number of independent pixels of
            Omega (unknown: the pixels are correlated). The weights only rank the pairs by the
            quality of their phase, they are not the inverse variances of the offsets.
        graph_params: reference_index, estimator and weighting ("Uniform", "Inverse_Variance"
            with w = 1 / sigma^2 for the L2 norm, or "Inverse_Std" with w = 1 / sigma for the
            L1 norm, as in the coregistration package). K and the scope are not used.

    Returns:
        offsets: columns date, offset_m (0 for the reference date).
        residuals: one row per pair (order of pairs): refdate, secdate, offset_m,
            residual_m = offset_m - (o_j - o_i).

    Raises:
        GraphNotConnectedError: if the pairs do not connect all the dates.
        ValueError: with a weighting other than Uniform, if a sigma is zero or not finite.
    """
    dates = sorted(set(pairs.refdate) | set(pairs.secdate))
    if graph_params.reference_index >= len(dates):
        raise ValueError("reference_index out of range")
    index = {date: k for k, date in enumerate(dates)}
    edges = [Edge(index[r], index[s]) for r, s in zip(pairs.refdate, pairs.secdate)]
    t = pairs.offset_m.to_numpy(dtype=float)

    # arc_weights standardizes by the std of a mean of n points: here a single estimate per pair
    sigma = pairs.sigma_m.to_numpy(dtype=float)
    weights = arc_weights(graph_params.weighting, np.ones(len(pairs)), np.column_stack([sigma, sigma]))
    offsets, residuals = graph_params.estimator.invert_offsets(
        len(dates),
        edges,
        t,
        graph_params.reference_index,
        None if weights is None else weights[:, 0],
    )
    offsets_df = pd.DataFrame({"date": dates, "offset_m": offsets})
    residuals_df = pd.DataFrame(
        {
            "refdate": pairs.refdate.to_numpy(),
            "secdate": pairs.secdate.to_numpy(),
            "offset_m": t,
            "residual_m": residuals,
        }
    )
    return offsets_df, residuals_df
