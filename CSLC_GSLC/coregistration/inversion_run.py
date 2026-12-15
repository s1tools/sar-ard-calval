"""Inversion of the redundant graph with one set of graph parameters, and its outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd

from coregistration.analysis import add_per_image_test, invert_graph, summarize_stack
from coregistration.completion import to_plain
from coregistration.graph import Graph
from coregistration.grid import Grid
from coregistration.karios_run import aggregate_karios_results, check_karios_done
from coregistration.params import (
    InversionPaths,
    IntermediatePaths,
    KariosParams,
    OutputPaths,
    PassFailParams,
    RedundantGraphParams,
)
from coregistration.plotting import (
    plot_offset_maps,
    plot_offset_pixels,
    plot_offsets,
    plot_offsets_per_image,
)


@dataclass
class InversionRun:
    graph_params: RedundantGraphParams
    paths: InversionPaths
    agg_df: pd.DataFrame
    """Statistics and pass/fail test of each pair (one row per edge)."""
    offsets_df: pd.DataFrame
    """Offsets of each image, with the per-image test."""
    summary_df: pd.DataFrame
    """Stack-level summary."""

    def failure_message(self) -> str | None:
        """What does not pass (pairs, stack), None if everything passes."""
        messages = []
        failed_pairs = self.agg_df[~self.agg_df["Pass"]]
        if not failed_pairs.empty:
            messages.append(
                f"{len(failed_pairs)} pairs do not pass: "
                + ", ".join(
                    f"{r.refdate.date()}-{r.secdate.date()}"
                    for r in failed_pairs.itertuples()
                )
            )
        if not self.summary_df["Pass"].all():
            messages.append("the stack does not pass: see offsets_per_image.csv")
        if not messages:
            return None
        return f"{self.paths.inversion_dir.name}: " + "; ".join(messages)


def run_inversion(
    graph: Graph,
    graph_params: RedundantGraphParams,
    grid: Grid,
    intermediate_paths: IntermediatePaths,
    output_paths: OutputPaths,
    pass_fail_params: PassFailParams,
    karios_params: KariosParams,
    stack_name: str,  # track or burst id, used in the titles of the plots
    show: bool = True,
    image_zoom: int = 1,
) -> InversionRun:
    """
    Invert the graph (built with graph_params.K, see graph.build_redundant_edges) and write
    everything in output_paths.get_inversion_paths(graph_params): graph_params.json, the
    statistics of the pairs, the offsets of the images and the arc residuals (csv), the
    offset maps, the plots and the stack-level summary. Several runs with different
    graph parameters do not overwrite each other.

    The KARIOS results of all the pairs of the graph must exist (StaleOutputsError
    otherwise). The pass/fail checks are not asserted here, so that the other inversions
    and the outputs are written anyway: see InversionRun.failure_message.
    image_zoom: zoom of the images on which KARIOS was run with respect to the grid (see
    preprocessing.image_zoom): the matching points are converted to pixels of the grid.
    """
    # must not read KARIOS results that are missing, unfinished or made with other parameters
    check_karios_done(graph, karios_params, intermediate_paths, output_paths)
    paths = output_paths.get_inversion_paths(graph_params)
    paths.graph_params_json.write_text(
        json.dumps(to_plain(graph_params), indent=2, sort_keys=True)
    )

    agg_df = aggregate_karios_results(
        graph, output_paths, pass_fail_params, karios_params, image_zoom
    )
    agg_df.to_csv(paths.stats_per_pair_csv, index=False)

    inversion = invert_graph(
        graph,
        agg_df,
        graph_params,
        grid,
        output_paths,
        karios_params.confidence_threshold,
        inversion_paths=paths,
        image_zoom=image_zoom,
    )
    inversion.residuals_df.to_csv(paths.residuals_per_pair_csv, index=False)

    # offset maps per image (block and pixel scopes)
    dates = [n.start_time.date().isoformat() for n in graph.nodes]
    pol = graph.nodes[0].product_path.polarization
    reference_date = dates[graph_params.reference_index]
    if graph_params.inversion_scope == "block":
        plot_offset_maps(
            inversion.block_binning,
            inversion.o_blocks,
            dates,
            paths.offset_maps_dir,
            pol=pol,
            reference_date=reference_date,
        )
    elif graph_params.inversion_scope == "pixel":
        plot_offset_pixels(
            inversion.pixel_positions,
            inversion.o_pixels,
            dates,
            paths.offset_maps_dir,
            pol=pol,
            shape=grid.shape,
            reference_date=reference_date,
        )

    # offsets of the pairs
    fig, _ = plot_offsets(
        agg_df, title=f"{stack_name}: all pairs", show_std=False
    )
    fig.savefig(paths.offset_pairs_plot, dpi=200)
    if show:
        plt.show()
    plt.close(fig)

    # stack-level summary: per-image test, then the stack passes if all images pass
    offsets_df = add_per_image_test(inversion.offsets_df, pass_fail_params)
    offsets_df.to_csv(paths.offsets_per_image_csv, index=False)
    summary_df = summarize_stack(offsets_df, inversion.residuals_df)
    summary_df.to_csv(paths.stats_summary_csv, index=False)

    # offsets per image
    fig, _ = plot_offsets_per_image(
        offsets_df, title=f"{stack_name}: offsets per image"
    )
    fig.savefig(paths.offset_per_image_plot, dpi=200)
    if show:
        plt.show()
    plt.close(fig)

    return InversionRun(graph_params, paths, agg_df, offsets_df, summary_df)
