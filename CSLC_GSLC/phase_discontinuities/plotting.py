"""Figures of the phase discontinuity metric (on the overlap grid of two bursts)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from numpy.typing import NDArray


def plot_centered_phase(
    centered: NDArray[np.floating],
    omega: NDArray[np.bool_],
    pixel_aspect: float,
    title: str,
    sigma_c: float,
    sigma_c_max: float,
    path: Path,
    show: bool = False,
) -> None:
    """
    Map (top) and histogram (bottom) of the centered phase. The map is masked outside of
    omega; pixel_aspect is the height / width of the pixels (rows towards the south).
    The histogram shows +-sigma_c and +-sigma_c_max.
    """
    fig, (ax_map, ax_hist) = plt.subplots(
        2, 1, figsize=(9, 6.5), gridspec_kw={"height_ratios": [1, 1.3]}
    )
    image = ax_map.imshow(
        np.ma.masked_where(~omega, centered),
        cmap="turbo",
        vmin=-np.pi,
        vmax=np.pi,
        aspect=pixel_aspect,
        interpolation="nearest",
    )
    fig.colorbar(image, ax=ax_map, label="centered phase (rad)", shrink=0.8)
    ax_map.set_xlabel("column of the overlap grid")
    ax_map.set_ylabel("row of the overlap grid")
    ax_map.set_title(title, fontsize=10)

    ax_hist.hist(centered[omega], bins=np.linspace(-np.pi, np.pi, 181), color="tab:blue")
    ax_hist.axvline(0, color="gray", lw=1.5)
    for sign in (-1, 1):
        ax_hist.axvline(
            sign * sigma_c, color="tab:orange", ls="--", lw=2.5,
            label=r"$\pm\sigma_c$" if sign == 1 else None,
        )
        ax_hist.axvline(
            sign * sigma_c_max, color="black", ls=":", lw=2.5,
            label=r"$\pm\sigma_{c,max}$" if sign == 1 else None,
        )
    ax_hist.set_xlim(-np.pi, np.pi)
    ax_hist.set_xlabel("centered phase (rad)")
    ax_hist.set_ylabel("pixels")
    ax_hist.legend()
    fig.tight_layout()
    _save(fig, path, show)


def plot_interferograms(
    ifgs: list[tuple[str, NDArray[np.complexfloating]]],
    coherences: list[tuple[str, NDArray[np.floating]]],
    omega: NDArray[np.bool_],
    overlap_mask: NDArray[np.bool_],
    pixel_aspect: float,
    omega_title: str,
    path: Path,
    show: bool = False,
) -> None:
    """
    Left column: phase of the three interferogram-type images (the two bursts and the double
    difference). Right column: the coherence of the first two (gray, from 0.5) and the mask omega
    (red outside). All masked outside of overlap_mask.
    """
    fig, axes = plt.subplots(
        3, 2, figsize=(14, 5.5), sharex=True, sharey=True, layout="constrained"
    )
    outside = ~overlap_mask
    for ax, (title, ifg) in zip(axes[:, 0], ifgs):
        phase_image = ax.imshow(
            np.ma.masked_where(outside, np.angle(ifg)), cmap="turbo", vmin=-np.pi, vmax=np.pi,
            aspect=pixel_aspect, interpolation="nearest",
        )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("row")
    for ax, (title, coherence) in zip(axes[:2, 1], coherences):
        coherence_image = ax.imshow(
            np.ma.masked_where(outside, coherence), cmap="gray", vmin=0.5, vmax=1,
            aspect=pixel_aspect, interpolation="nearest",
        )
        ax.set_title(title, fontsize=10)
    omega_image = axes[2, 1].imshow(
        np.ma.masked_where(outside, omega.astype(float)),
        cmap=ListedColormap(["red", "tab:blue"]), vmin=0, vmax=1,
        aspect=pixel_aspect, interpolation="nearest",
    )
    axes[2, 1].set_title(omega_title, fontsize=10)
    for ax in axes[2]:
        ax.set_xlabel("column of the overlap grid")
    fig.colorbar(phase_image, ax=axes[:, 0], label="phase (rad)", shrink=0.9, pad=0.02)
    fig.colorbar(coherence_image, ax=axes[:2, 1], label="coherence", shrink=0.9, pad=0.02)
    colorbar = fig.colorbar(
        omega_image, ax=axes[2, 1], ticks=[0.25, 0.75], label=r"in $\Omega$", shrink=0.9, pad=0.02
    )
    colorbar.ax.set_yticklabels(["no", "yes"])
    _save(fig, path, show)


def _save(fig, path: Path, show: bool) -> None:
    fig.savefig(path, dpi=220)
    if show:
        plt.show()
    plt.close(fig)
