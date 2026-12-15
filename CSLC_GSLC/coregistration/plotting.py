"""Plots of the offsets of the pairs and of the images."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker

# Offsets are in pixels, with x along the columns and y along the rows (pointing down),
# as in the KARIOS matching points. (The KARIOS CE plot and the y offsets of its
# summary.json are north-up: the sign of y is reversed.)
X_LABEL = "x-offset (px, along columns)"
Y_LABEL = "y-offset (px, along rows, down)"


def plot_offset_maps(
    block_binning, offsets, dates, out_dir, pol, reference_date=None
):
    """
    Plot, for each image (date), the maps of the x and y offsets with respect to the
    reference image, estimated on the blocks of block_binning (drawn with imshow, in
    pixel space). One figure per date is saved in out_dir.
    The color scale is shared by all the dates (symmetric, from the 99th percentile
    of the absolute offsets), so that the dates can be compared.

    block_binning : BlockBinning
    offsets : array (N, n_blocks, 2) of x and y offsets in pixels, NaN if not estimated
    dates : list of N dates
    pol : polarization, used in the title and in the file names
    reference_date : date of the reference image, only used in the title
    """
    maps = block_binning.to_maps(offsets)  # (N, n_block_rows, n_block_cols, 2)
    vmax = np.nanpercentile(np.abs(maps), 99)
    n_rows, n_cols = block_binning.shape
    bs = block_binning.block_size
    # blocks at the edges are cut by the image: axis limits are the image extent
    extent = (0, block_binning.n_block_cols * bs, block_binning.n_block_rows * bs, 0)

    paths = []
    for k, date in enumerate(dates):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
        for ax, comp, lab in zip(axs, (0, 1), (X_LABEL, Y_LABEL)):
            im = ax.imshow(
                maps[k, :, :, comp],
                extent=extent,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                interpolation="nearest",
            )
            ax.set_xlim(0, n_cols)
            ax.set_ylim(n_rows, 0)
            ax.set_xlabel("column (px)")
            ax.set_ylabel("row (px)")
            ax.set_title(lab)
            fig.colorbar(im, ax=ax, shrink=0.8)
        suffix = " (reference)" if date == reference_date else ""
        fig.suptitle(
            f"Offsets of {date} {pol}{suffix} w.r.t. reference", fontweight="bold"
        )
        path = Path(out_dir) / f"offset_map_{pol}_{date}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_offset_pixels(
    positions, offsets, dates, out_dir, pol, shape, reference_date=None, size=4
):
    """
    Plot, for each image (date), the x and y offsets with respect to the reference
    image at the pixels where the inversion was done (pixel scope), as scatter plots in
    pixel space. One figure per date is saved in out_dir.
    The color scale is shared by all the dates (symmetric, from the 99th percentile
    of the absolute offsets), so that the dates can be compared.

    positions : array (P, 2) of (x = column, y = row) of the inverted pixels
    offsets : array (N, P, 2) of x and y offsets in pixels
    dates : list of N dates
    pol : polarization, used in the title and in the file names
    shape : (rows, cols) of the image, used as axis limits
    reference_date : date of the reference image, only used in the title
    size : marker size
    """
    vmax = np.nanpercentile(np.abs(offsets), 99)
    n_rows, n_cols = shape

    paths = []
    for k, date in enumerate(dates):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
        for ax, comp, lab in zip(axs, (0, 1), (X_LABEL, Y_LABEL)):
            sc = ax.scatter(
                positions[:, 0],
                positions[:, 1],
                c=offsets[k, :, comp],
                s=size,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
            )
            ax.set_xlim(0, n_cols)
            ax.set_ylim(n_rows, 0)
            ax.set_xlabel("column (px)")
            ax.set_ylabel("row (px)")
            ax.set_title(lab)
            fig.colorbar(sc, ax=ax, shrink=0.8)
        suffix = " (reference)" if date == reference_date else ""
        fig.suptitle(
            f"Offsets of {date} {pol}{suffix} w.r.t. reference "
            f"({len(positions)} pixels)",
            fontweight="bold",
        )
        path = Path(out_dir) / f"offset_pixels_{pol}_{date}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def add_mean_textbox(
    ax,
    df,
    pol_colors,
    loc="lower left",
    fmt="+.1e",
    mark_mean=True,
    xcol="mean_x",
    ycol="mean_y",
):
    """
    Add a text box with the mean x/y offset per polarization to `ax`.
    Each line is colored like the corresponding polarization.
    """
    lines = []
    for pol, d in df.groupby("pol"):
        mx, my = d[xcol].mean(), d[ycol].mean()
        lines.append(
            TextArea(
                rf"{pol}:  $\bar{{x}}$ = {mx:{fmt}} px   $\bar{{y}}$ = {my:{fmt}} px",
                textprops=dict(color=pol_colors[pol], fontsize=8, family="monospace"),
            )
        )
        if mark_mean:
            ax.plot(
                mx,
                my,
                marker="X",
                ms=9,
                color=pol_colors[pol],
                mec="k",
                mew=0.8,
                ls="none",
                zorder=5,
            )

    box = AnchoredOffsetbox(
        loc=loc,
        child=VPacker(children=lines, align="left", pad=0, sep=3),
        pad=0.4,
        borderpad=0.5,
        frameon=True,
    )
    box.patch.set(facecolor="white", alpha=0.85, edgecolor="0.6")
    ax.add_artist(box)


def plot_offsets(df, title=None, pol_colors=None, show_std=True, figsize=(5, 4.5)):
    """
    Scatter plot of the y pixel offsets against the x pixel offsets of the pairs,
    for a single track.

    Parameters
    ----------
    df : DataFrame with columns
         mean_x, std_x, mean_y, std_y, pol
    title : figure title
    pol_colors : dict {pol: color}; defaults to C0, C1, ... in sorted order of pol
    show_std : draw ±1 std error bars
    """
    pols = sorted(df["pol"].unique())
    if pol_colors is None:
        pol_colors = {p: f"C{k}" for k, p in enumerate(pols)}

    fig, ax_xy = plt.subplots(figsize=figsize, constrained_layout=True)

    # One symmetric limit shared by x and y
    vals = np.abs(df[["mean_x", "mean_y"]].to_numpy())
    if show_std:
        vals = vals + df[["std_x", "std_y"]].to_numpy()
    lim = 1.1 * np.nanmax(vals)

    for pol, d in df.groupby("pol"):
        ax_xy.errorbar(
            d["mean_x"],
            d["mean_y"],
            xerr=d["std_x"] if show_std else None,
            yerr=d["std_y"] if show_std else None,
            fmt=".",
            color=pol_colors[pol],
            alpha=0.6,
            elinewidth=0.6,
            label=pol,
        )

    ax_xy.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax_xy.axvline(0, color="k", lw=0.8, alpha=0.5)
    ax_xy.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xlabel=X_LABEL,
        ylabel=Y_LABEL,
    )
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(title="pol", loc="upper right", fontsize=8)

    add_mean_textbox(ax_xy, df, pol_colors)
    if title is not None:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig, ax_xy


def plot_offsets_per_image(df, title=None, pol_colors=None, figsize=(13, 4)):
    """
    Plot the offsets Ôi of each image with respect to the median offset (columns
    O_x, O_y), over time. Returns the figure and the axes.

    df : DataFrame with columns date, pol, O_x, O_y
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    pols = sorted(df["pol"].unique())
    if pol_colors is None:
        pol_colors = {p: f"C{k}" for k, p in enumerate(pols)}

    fig, (ax_x, ax_y, ax_xy) = plt.subplots(
        1,
        3,
        figsize=figsize,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.4, 1.4, 1]},
    )
    axs = (ax_x, ax_y, ax_xy)

    for ax, comp, lab in zip(axs[:2], ("O_x", "O_y"), (X_LABEL, Y_LABEL)):
        ax.axhline(0, color="k", lw=0.8, alpha=0.5)
        for pol, d in df.groupby("pol"):
            d = d.sort_values("date")
            c = pol_colors[pol]
            ax.plot(d["date"], d[comp], marker="o", ms=4, lw=0.8, color=c, label=pol)

        ax.set_ylabel(lab + " w.r.t. median")
        ax.set_xlabel("date")
        ax.grid(True, alpha=0.3)
        loc = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.legend(fontsize=7, loc="best")

    # y-offset against x-offset, with one symmetric limit shared by x and y
    lim = 1.1 * np.nanmax(np.abs(df[["O_x", "O_y"]].to_numpy()))
    for pol, d in df.groupby("pol"):
        ax_xy.plot(d["O_x"], d["O_y"], ".", color=pol_colors[pol], alpha=0.6, label=pol)
    ax_xy.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax_xy.axvline(0, color="k", lw=0.8, alpha=0.5)
    ax_xy.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xlabel=X_LABEL,
        ylabel=Y_LABEL,
    )
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(title="pol", loc="upper right", fontsize=8)
    add_mean_textbox(ax_xy, df, pol_colors, xcol="O_x", ycol="O_y")

    if title is not None:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig, axs
