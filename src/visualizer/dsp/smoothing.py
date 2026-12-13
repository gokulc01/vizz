"""Exponential moving average (EMA) smoothing and peak-hold gravity."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class SpectrumSmoother:
    """Applies frame-rate-independent attack/decay EMA and falling peak indicators."""

    def __init__(
        self,
        num_bins: int = 80,
        *,
        channels: int = 1,
        peak_decay: float = 0.85,
    ) -> None:
        self._peak_decay = peak_decay
        self._shape: tuple[int, ...] = ()
        self._smoothed: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._peaks: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self.resize(num_bins, channels=channels)

    def resize(self, num_bins: int, *, channels: int = 1) -> None:
        """Resize internal state arrays when terminal width or channel count changes."""
        num_bins = max(1, num_bins)
        shape: tuple[int, ...] = (num_bins,) if channels <= 1 else (num_bins, channels)
        if shape == self._shape:
            return
        self._shape = shape
        self._smoothed = np.zeros(shape, dtype=np.float32)
        self._peaks = np.zeros(shape, dtype=np.float32)

    def update(
        self,
        values: NDArray[np.float32],
        *,
        dt: float = 1.0 / 60.0,
        smoothing: float = 0.65,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Update smoothed bar heights and falling peak markers in-place."""
        if values.shape != self._shape:
            channels = 1 if values.ndim == 1 else values.shape[1]
            self.resize(values.shape[0], channels=channels)

        frame_scale = min(max(dt * 60.0, 0.1), 4.0)
        decay_alpha = min(0.99, max(0.01, (1.0 - smoothing) * frame_scale))
        attack_alpha = min(0.99, max(decay_alpha, 0.65 * frame_scale))

        rising = values >= self._smoothed
        alpha = np.where(rising, attack_alpha, decay_alpha).astype(np.float32)
        self._smoothed += alpha * (values - self._smoothed)
        np.clip(self._smoothed, 0.0, 1.0, out=self._smoothed)

        self._peaks *= np.float32(self._peak_decay ** frame_scale)
        np.maximum(self._peaks, self._smoothed, out=self._peaks)

        return self._smoothed, self._peaks
