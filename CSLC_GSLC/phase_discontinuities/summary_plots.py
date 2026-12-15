"""
Summary figures of the phase discontinuity analysis of all the pairs of dates (from the summary
table of the pairs and the inverted offsets of the dates). The satellite of each date
(S1A, S1B, S1C, S1D, from the product names) is shown by color and marker, as the offsets depend on it
in the Las Vegas study.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from phase_discontinuities.params import DiscontinuityParams

DPI = 220
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e4e4e4"
# categorical hues in a fixed order, by satellite (and by type of pair)
SATELLITE_COLORS = {"S1A": "#6a4ce2", "S1B": "#00b894", "S1C": "#257de0", "S1D": "#f47230"}
CROSS_COLORS = {"S1C-S1D": "#00b894", "S1D-S1C": "#ee7fac"}
SATELLITE_MARKERS = {"S1A": "o", "S1B": "o", "S1C": "o", "S1D": "s"}


def pair_type(satellites: dict[str, str], refdate: str, secdate: str) -> str:
    """E.g. "S1C-S1C" (same satellite) or "S1C-S1D" (first date S1C, second date S1D)."""
    return f"{satellites[refdate]}-{satellites[secdate]}"


def _style(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _finish(fig, path: Path, show: bool) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def _type_style(kind: str) -> tuple[str, str]:
    """Color and marker of a type of pair: color by satellite for the same satellite, distinct
    hues and triangles for the pairs between two satellites."""
    first, second = kind.split("-")
    if first == second:
        return SATELLITE_COLORS[first], SATELLITE_MARKERS[first]
    return CROSS_COLORS.get(kind, "#8a8a8a"), "^" if first < second else "v"


def plot_phi_sigma(
    summary: pd.DataFrame,
    satellites: dict[str, str],
    params: DiscontinuityParams,
    path: Path,
    show: bool = False,
) -> None:
    """
    Phase discontinuity phi_disc against sigma_c, one point per pair, with the thresholds and
    the pass region shaded. Color and marker: type of pair (satellite of the first and of the
    second date); filled markers pass, hollow ones fail.
    """
    data = summary.dropna(subset=["phi_disc_rad", "sigma_c_rad"])
    kinds = data.apply(lambda r: pair_type(satellites, r.refdate, r.secdate), axis=1)
    phi_max, sigma_max = params.discontinuity_bias_max, params.discontinuity_std_max

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    _style(ax)
    x_max = max(sigma_max * 1.15, data.sigma_c_rad.max() * 1.08)
    ax.add_patch(
        Rectangle((0, -phi_max), sigma_max, 2 * phi_max, facecolor="#e6f2e6", edgecolor="none", zorder=0)
    )
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8, zorder=1)
    for y in (-phi_max, phi_max):
        ax.axhline(y, color=INK, linewidth=1.2, linestyle=":", zorder=2)
    ax.axvline(sigma_max, color=INK, linewidth=1.2, linestyle=":", zorder=2)
    ax.text(0.02, phi_max, f"$\\varphi_{{max}}$ = {phi_max:.2f}", va="bottom", ha="left", fontsize=8, color=INK)
    ax.text(sigma_max - 0.02, np.pi, f"$\\sigma_{{c,max}}$ = {sigma_max:.2f}", va="top", ha="right", fontsize=8, color=INK)

    handles = []
    for kind in sorted(set(kinds)):
        color, marker = _type_style(kind)
        sel = (kinds == kind).to_numpy()
        passed = data.passed.eq(True).to_numpy()
        for mask, filled in ((sel & passed, True), (sel & ~passed, False)):
            ax.scatter(
                data.sigma_c_rad[mask], data.phi_disc_rad[mask], s=42, marker=marker,
                facecolor=color if filled else "white", edgecolor=color, linewidth=1.4, zorder=3,
            )
        handles.append(
            Line2D([], [], marker=marker, linestyle="", color=color, markersize=7,
                   label=f"{kind} ({int(sel.sum())})")
        )
    handles += [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=INK_SECONDARY, markeredgecolor=INK_SECONDARY, label="pass"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK_SECONDARY, label="fail"),
    ]
    ax.set_xlim(0, x_max)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xlabel("$\\sigma_c$ (rad)")
    ax.set_ylabel("$\\varphi_{disc}$ (rad)")
    ax.set_title(f"Phase discontinuity of the {len(data)} pairs of dates", fontsize=10, color=INK)
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              fontsize=8, title="satellites of dates 1-2", title_fontsize=8)
    _finish(fig, path, show)


def plot_offsets_per_date(
    offsets: pd.DataFrame,
    satellites: dict[str, str],
    path: Path,
    show: bool = False,
) -> None:
    """
    Azimuth offset of each date with respect to the reference date (inversion of the pairs):
    from the phase discontinuities (filled markers) and from KARIOS (semi-transparent diamonds, mean of the
    bursts). Color: satellite of the date. offsets: columns date, offset_m, karios_mean_m.
    """
    dates = pd.to_datetime(offsets.date)
    colors = [SATELLITE_COLORS[satellites[d]] for d in offsets.date]
    fig, ax = plt.subplots(figsize=(8, 4))
    _style(ax)
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.scatter(dates, offsets.offset_m, c=colors, s=50, zorder=3, edgecolor="white", linewidth=0.8)
    # semi-transparent white face: the phase discontinuity markers below stay visible
    ax.scatter(dates, offsets.karios_mean_m, facecolor=(1, 1, 1, 0.1), edgecolor=colors, s=50,
               marker="D", linewidth=1.6, zorder=3)
    handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=INK_SECONDARY, markeredgecolor="white",
               markersize=7, label="offset estimated from\nthe phase discontinuities"),
        Line2D([], [], marker="D", linestyle="", markerfacecolor="white", markeredgecolor=INK_SECONDARY,
               markersize=6, label="offset estimated by KARIOS\n(mean of the two bursts)"),
    ] + [
        Line2D([], [], marker="o", linestyle="", color=SATELLITE_COLORS[s], markersize=7, label=s)
        for s in sorted({satellites[d] for d in offsets.date})
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
    ax.set_ylabel("azimuth offset (m)")
    ax.set_title(
        f"Azimuth offset of each date with respect to {offsets.date.iloc[0]}", fontsize=10, color=INK
    )
    ax.set_xticks(dates)
    ax.set_xticklabels([d.strftime("%m-%d") for d in dates], rotation=60, fontsize=8)
    _finish(fig, path, show)


def plot_pair_matrix(
    summary: pd.DataFrame,
    satellites: dict[str, str],
    path: Path,
    show: bool = False,
) -> None:
    """
    Matrices of phi_disc (diverging, centered on 0) and sigma_c (sequential) of the pairs: the
    first date on the rows, the second date on the columns. Pairs that pass are outlined.
    Ticks: date and satellite.
    """
    data = summary.dropna(subset=["phi_disc_rad", "sigma_c_rad"])
    dates = sorted(set(data.refdate) | set(data.secdate))
    index = {d: k for k, d in enumerate(dates)}
    phi = np.full((len(dates) - 1, len(dates) - 1), np.nan)
    sigma = np.full_like(phi, np.nan)
    passed = np.zeros(phi.shape, bool)
    for r in data.itertuples():
        i, j = index[r.refdate], index[r.secdate] - 1
        phi[i, j], sigma[i, j], passed[i, j] = r.phi_disc_rad, r.sigma_c_rad, bool(r.passed)

    # the first date is never a second date, and the last one never a first date
    rows, cols = dates[:-1], dates[1:]
    row_labels = [f"{d[5:]} {satellites[d][-1]}" for d in rows]
    col_labels = [f"{d[5:]} {satellites[d][-1]}" for d in cols]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    panels = [
        (axes[0], phi, "RdBu_r", dict(vmin=-np.pi, vmax=np.pi), "$\\varphi_{disc}$ (rad)", "{:+.1f}"),
        (axes[1], sigma, "Purples", dict(vmin=0, vmax=np.nanmax(sigma)), "$\\sigma_c$ (rad)", "{:.2f}"),
    ]
    for ax, values, cmap, limits, label, fmt in panels:
        image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, **limits)
        for (i, j), v in np.ndenumerate(values):
            if np.isfinite(v):
                dark = (abs(v) > 0.6 * np.pi) if cmap == "RdBu_r" else (v > 0.6 * limits["vmax"])
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK)
                if passed[i, j]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2.2, zorder=5))
        ax.set_xticks(range(len(cols)), col_labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(rows)), row_labels, fontsize=7)
        ax.set_xlabel("date 2 (month-day, satellite)")
        ax.set_ylabel("date 1")
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(colors=INK_SECONDARY)
        for side in ax.spines.values():
            side.set_visible(False)
        fig.colorbar(image, ax=ax, shrink=0.75, label=label)
    fig.suptitle("Pairs of dates (outlined: pass)", fontsize=10, color=INK)
    fig.tight_layout()
    _finish(fig, path, show)
