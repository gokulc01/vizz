"""Pre-allocated Hann-windowed rFFT and logarithmic frequency binning (mono & stereo)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class FFTProcessor:
    """Computes normalized [0.0, 1.0] logarithmic spectrum bins for mono or stereo PCM."""

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        fft_size: int = 2048,
        num_bins: int = 80,
        min_freq_hz: float = 20.0,
        max_freq_hz: float = 16_000.0,
        min_db: float = -65.0,
        max_db: float = 0.0,
    ) -> None:
        self._sample_rate = sample_rate
        self._fft_size = fft_size
        self._min_freq_hz = min_freq_hz
        self._max_freq_hz = min(max_freq_hz, sample_rate * 0.5)
        self._min_db = min_db
        self._max_db = max_db
        self._db_span = max(1e-6, max_db - min_db)

        self._window: NDArray[np.float32] = np.hanning(fft_size).astype(np.float32)
        self._window_sum = float(np.sum(self._window)) or 1.0
        self._scale = np.float32(2.0 / self._window_sum)
        self._mono_buf: NDArray[np.float32] = np.zeros(fft_size, dtype=np.float32)
        self._windowed: NDArray[np.float32] = np.zeros(fft_size, dtype=np.float32)
        self._freqs: NDArray[np.float64] = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
        self._mags_buf: NDArray[np.float32] = np.zeros(len(self._freqs), dtype=np.float32)
        self._norm_buf: NDArray[np.float32] = np.zeros(len(self._freqs), dtype=np.float32)

        self._num_bins = 0
        self._bin_starts: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._bin_ends: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._bins_out: NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._stereo_out: NDArray[np.float32] = np.zeros((0, 2), dtype=np.float32)
        self.resize(num_bins)

    @property
    def fft_size(self) -> int:
        return self._fft_size

    @property
    def num_bins(self) -> int:
        return self._num_bins

    @property
    def last_mags(self) -> NDArray[np.float32]:
        """Return the most recently computed single-sided rFFT magnitudes."""
        return self._mags_buf

    def resize(self, num_bins: int) -> None:
        """Recompute logarithmic bin boundaries for a new display width."""
        num_bins = max(1, num_bins)
        if num_bins == self._num_bins:
            return
        self._num_bins = num_bins

        edges = np.geomspace(self._min_freq_hz, self._max_freq_hz, num_bins + 1)
        max_fft_idx = len(self._freqs) - 1
        starts = np.searchsorted(self._freqs, edges[:-1], side="left")
        ends = np.searchsorted(self._freqs, edges[1:], side="right")

        starts = np.clip(starts, 1, max_fft_idx)
        ends = np.clip(np.maximum(ends, starts + 1), 2, max_fft_idx + 1)

        self._bin_starts = starts
        self._bin_ends = ends
        self._bins_out = np.zeros(num_bins, dtype=np.float32)
        self._stereo_out = np.zeros((num_bins, 2), dtype=np.float32)

    def bin_center_frequencies(self) -> NDArray[np.float64]:
        """Return approximate center frequency (Hz) for each output bin."""
        edges = np.geomspace(self._min_freq_hz, self._max_freq_hz, self._num_bins + 1)
        return np.sqrt(edges[:-1] * edges[1:])

    def _compute_channel(
        self,
        channel: NDArray[np.float32],
        gain: float,
        out: NDArray[np.float32],
    ) -> None:
        np.multiply(channel, self._window, out=self._windowed)
        if gain != 1.0:
            np.multiply(self._windowed, gain, out=self._windowed)

        spectrum = np.fft.rfft(self._windowed)
        np.abs(spectrum, out=self._mags_buf)
        np.multiply(self._mags_buf, self._scale, out=self._mags_buf)
        np.maximum(self._mags_buf, 1e-10, out=self._norm_buf)
        np.log10(self._norm_buf, out=self._norm_buf)
        np.multiply(self._norm_buf, 20.0, out=self._norm_buf)
        np.subtract(self._norm_buf, self._min_db, out=self._norm_buf)
        np.divide(self._norm_buf, self._db_span, out=self._norm_buf)
        np.clip(self._norm_buf, 0.0, 1.0, out=self._norm_buf)

        norm = self._norm_buf
        starts = self._bin_starts
        ends = self._bin_ends
        for i in range(self._num_bins):
            out[i] = norm[starts[i] : ends[i]].max()

    def process(self, samples: NDArray[np.float32], gain: float = 1.0) -> NDArray[np.float32]:
        """Compute mono (or L+R mixed) normalized spectrum bins of shape ``(num_bins,)``."""
        if samples.shape[0] != self._fft_size:
            raise ValueError(f"Expected {self._fft_size} frames, got {samples.shape[0]}")

        if samples.ndim == 2:
            if samples.shape[1] == 1:
                mono = samples[:, 0]
            else:
                np.add(samples[:, 0], samples[:, 1], out=self._mono_buf)
                np.multiply(self._mono_buf, 0.5, out=self._mono_buf)
                mono = self._mono_buf
        else:
            mono = samples

        self._compute_channel(mono, gain, self._bins_out)
        return self._bins_out

    def process_stereo(
        self,
        samples: NDArray[np.float32],
        gain: float = 1.0,
    ) -> NDArray[np.float32]:
        """Compute separate Left/Right normalized spectrum bins of shape ``(num_bins, 2)``."""
        if samples.shape[0] != self._fft_size:
            raise ValueError(f"Expected {self._fft_size} frames, got {samples.shape[0]}")

        if samples.ndim == 1 or samples.shape[1] == 1:
            mono = samples if samples.ndim == 1 else samples[:, 0]
            self._compute_channel(mono, gain, self._stereo_out[:, 0])
            np.copyto(self._stereo_out[:, 1], self._stereo_out[:, 0])
            return self._stereo_out

        self._compute_channel(samples[:, 0], gain, self._stereo_out[:, 0])
        self._compute_channel(samples[:, 1], gain, self._stereo_out[:, 1])
        return self._stereo_out
