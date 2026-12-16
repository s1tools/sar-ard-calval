"""Interferometric coherence of a pair of complex images (moving window)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage


def coherence(
    im1: NDArray[np.complexfloating],
    im2: NDArray[np.complexfloating],
    window: tuple[int, int],
    eps: float = 1e-10,
) -> NDArray[np.float32]:
    """
    Coherence |<im2 conj(im1)>| / sqrt(<|im1|^2> <|im2|^2>), where <.> is the mean of a
    uniform window (rows, cols), both odd. In [0, 1].

    Adapted from `src/eos/sar/coherence.py` of eos-sar (Copyright 2020-2026 Kayrros, Centre
    Borelli, Apache License 2.0, https://github.com/Kayrros/eos-sar; see the NOTICE file).
    Modified: the NaNs are handled differently, see below.

    NaN pixels (nodata of either image, e.g. outside of an overlap) are excluded from all the
    sums: the coherence of a valid pixel is estimated with the valid pixels of its window only
    (the number of samples cancels in the ratio, so it is not biased towards 0 near the
    nodata, but it is noisier). It is NaN where either image is NaN.
    """
    if im1.shape != im2.shape:
        raise ValueError("The images must have the same shape")
    if not all(w % 2 == 1 for w in window):
        raise ValueError("the window sizes must be odd")
    valid = np.isfinite(im1) & np.isfinite(im2)
    im1 = np.where(valid, im1, 0).astype(np.complex64)
    im2 = np.where(valid, im2, 0).astype(np.complex64)

    def mean(x: NDArray) -> NDArray:
        # constant (zero) borders; the sums are not divided by the number of valid pixels
        # since it cancels in the ratio
        if np.iscomplexobj(x):
            return ndimage.uniform_filter(x.real, window, mode="constant") + 1j * (
                ndimage.uniform_filter(x.imag, window, mode="constant")
            )
        return ndimage.uniform_filter(x, window, mode="constant")

    cross = mean(im2 * np.conj(im1))
    power1 = mean((im1.real**2 + im1.imag**2))
    power2 = mean((im2.real**2 + im2.imag**2))
    result = (np.abs(cross) / (np.sqrt(power1 * power2) + eps)).astype(np.float32)
    result[~valid] = np.nan
    return result
