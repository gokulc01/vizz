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

        self._peaks *= np.float32(self._peak_decay**frame_scale)
        np.maximum(self._peaks, self._smoothed, out=self._peaks)

        return self._smoothed, self._peaks


class AutoScaler:
    """Zero-allocation asymmetric AGC peak follower with soft tanh saturation."""

    def __init__(
        self,
        *,
        min_floor: float = 0.10,
        percentile: float = 95.0,
        attack_rate: float = 0.45,
        release_rate: float = 0.035,
        bipolar: bool = False,
    ) -> None:
        self._min_floor = max(1e-4, float(min_floor))
        self._percentile = min(100.0, max(1.0, float(percentile)))
        self._attack_rate = min(0.99, max(0.01, float(attack_rate)))
        self._release_rate = min(0.99, max(0.001, float(release_rate)))
        self._bipolar = bool(bipolar)
        self._peak_ref: float = self._min_floor
        self._abs_scratch: NDArray[np.float32] = np.zeros(0, dtype=np.float32)

    @property
    def peak_ref(self) -> float:
        """Current tracked peak reference level."""
        return self._peak_ref

    def reset(self) -> None:
        """Reset tracked peak reference back to ``min_floor``."""
        self._peak_ref = self._min_floor

    def scale_into(
        self,
        src: NDArray[np.float32],
        out: NDArray[np.float32],
        *,
        dt: float = 1.0 / 60.0,
        gain: float = 1.0,
    ) -> NDArray[np.float32]:
        """Normalize ``src`` by tracked peak into ``out`` with soft headroom saturation."""
        if src.size == 0:
            return out

        if self._percentile >= 100.0:
            frame_peak = max(abs(float(np.min(src))), abs(float(np.max(src))))
        else:
            if self._abs_scratch.shape != src.shape:
                self._abs_scratch = np.zeros(src.shape, dtype=np.float32)
            np.abs(src, out=self._abs_scratch)
            frame_peak = float(np.percentile(self._abs_scratch, self._percentile))

        if not np.isfinite(frame_peak):
            frame_peak = self._min_floor

        frame_scale = min(max(dt * 60.0, 0.1), 4.0)
        rate = self._attack_rate if frame_peak > self._peak_ref else self._release_rate
        alpha = min(0.99, rate * frame_scale)
        self._peak_ref = max(
            self._min_floor,
            self._peak_ref + alpha * (frame_peak - self._peak_ref),
        )

        scale = np.float32((1.4 * max(0.0, float(gain))) / self._peak_ref)
        np.multiply(src, scale, out=out)
        np.tanh(out, out=out)
        if self._bipolar:
            np.clip(out, np.float32(-1.0), np.float32(1.0), out=out)
        else:
            np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
        return out
