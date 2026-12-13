"""AudioMetrics pipeline: 3-band envelopes, spectral flux beats, and chromagram."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class AudioMetrics:
    """Normalized DSP features extracted per frame for reactive visualizations."""

    bass: float
    mid: float
    treble: float
    spectral_flux: float
    beat_triggered: bool
    beat_intensity: float
    chroma: NDArray[np.float32]


class AudioMetricsProcessor:
    """Pure NumPy feature extractor with precomputed band masks and chroma matrix."""

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        fft_size: int = 2048,
        flux_history_len: int = 30,
        beat_cooldown_frames: int = 10,
        beat_threshold_mult: float = 2.2,
        min_beat_flux: float = 0.8,
    ) -> None:
        self._sample_rate = sample_rate
        self._fft_size = fft_size
        self._beat_cooldown_len = beat_cooldown_frames
        self._beat_threshold_mult = beat_threshold_mult
        self._min_beat_flux = min_beat_flux

        self._window: NDArray[np.float32] = np.hanning(fft_size).astype(np.float32)
        self._window_sum = float(np.sum(self._window)) or 1.0
        self._scale = np.float32(2.0 / self._window_sum)
        self._mono_buf: NDArray[np.float32] = np.zeros(fft_size, dtype=np.float32)
        self._windowed: NDArray[np.float32] = np.zeros(fft_size, dtype=np.float32)

        freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
        n_rfft = len(freqs)

        # 3-band masks: bass (20-150 Hz), mid (150-2000 Hz), treble (2-16 kHz)
        self._bass_mask: NDArray[np.bool_] = (freqs >= 20.0) & (freqs < 150.0)
        self._mid_mask: NDArray[np.bool_] = (freqs >= 150.0) & (freqs < 2000.0)
        self._treble_mask: NDArray[np.bool_] = (freqs >= 2000.0) & (
            freqs <= min(16_000.0, sample_rate * 0.5)
        )

        # Precomputed (12, N_rfft) pitch-class weight matrix for C..B
        chroma_mat = np.zeros((12, n_rfft), dtype=np.float32)
        for k in range(1, n_rfft):
            f = float(freqs[k])
            if 27.5 <= f <= 8000.0:
                midi = 69.0 + 12.0 * np.log2(f / 440.0)
                nearest = int(round(midi))
                dist = abs(midi - nearest)
                if dist <= 0.5:
                    pc = nearest % 12
                    chroma_mat[pc, k] = np.float32(np.exp(-4.0 * dist * dist))
        self._chroma_matrix: NDArray[np.float32] = chroma_mat

        # State buffers
        self._prev_mags: NDArray[np.float32] = np.zeros(n_rfft, dtype=np.float32)
        self._flux_diff: NDArray[np.float32] = np.zeros(n_rfft, dtype=np.float32)
        self._raw_chroma: NDArray[np.float32] = np.zeros(12, dtype=np.float32)
        self._flux_history: NDArray[np.float32] = np.zeros(flux_history_len, dtype=np.float32)
        self._flux_idx = 0
        self._flux_count = 0
        self._cooldown = 0

        self._bass = 0.0
        self._mid = 0.0
        self._treble = 0.0
        self._beat_intensity = 0.0
        self._chroma: NDArray[np.float32] = np.zeros(12, dtype=np.float32)

    @property
    def chroma_matrix_shape(self) -> tuple[int, int]:
        """Return shape of the cached (12, N_rfft) chromagram weight matrix."""
        return self._chroma_matrix.shape

    def process(
        self,
        samples: NDArray[np.float32],
        *,
        gain: float = 1.0,
        smoothing: float = 0.65,
        dt: float = 1.0 / 60.0,
        mags: NDArray[np.float32] | None = None,
    ) -> AudioMetrics:
        """Compute 3-band energies, beat trigger/intensity, and 12-tone chroma."""
        if mags is None:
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

            np.multiply(mono, self._window, out=self._windowed)
            if gain != 1.0:
                np.multiply(self._windowed, gain, out=self._windowed)

            mags = (np.abs(np.fft.rfft(self._windowed)) * self._scale).astype(np.float32)

        # 3-band normalized energies with fast attack / slow release
        frame_scale = min(max(dt * 60.0, 0.1), 4.0)
        attack = min(0.99, 0.78 * frame_scale)
        release = min(0.99, max(0.03, (1.0 - smoothing) * 0.45 * frame_scale))

        raw_bass = (
            float(np.clip(np.max(mags[self._bass_mask]), 0.0, 1.0))
            if np.any(self._bass_mask)
            else 0.0
        )
        raw_mid = (
            float(np.clip(np.max(mags[self._mid_mask]), 0.0, 1.0))
            if np.any(self._mid_mask)
            else 0.0
        )
        raw_treble = (
            float(np.clip(np.max(mags[self._treble_mask]), 0.0, 1.0))
            if np.any(self._treble_mask)
            else 0.0
        )

        self._bass += (attack if raw_bass >= self._bass else release) * (raw_bass - self._bass)
        self._mid += (attack if raw_mid >= self._mid else release) * (raw_mid - self._mid)
        self._treble += (attack if raw_treble >= self._treble else release) * (
            raw_treble - self._treble
        )

        # Half-wave rectified spectral flux & adaptive rolling-median beat trigger
        np.subtract(mags, self._prev_mags, out=self._flux_diff)
        np.maximum(0.0, self._flux_diff, out=self._flux_diff)
        flux = float(np.sum(self._flux_diff))
        np.copyto(self._prev_mags, mags)

        hist_len = len(self._flux_history)
        if self._flux_count > 0:
            median_flux = float(np.median(self._flux_history[: self._flux_count]))
        else:
            median_flux = 0.0

        self._flux_history[self._flux_idx] = flux
        self._flux_idx = (self._flux_idx + 1) % hist_len
        self._flux_count = min(hist_len, self._flux_count + 1)

        threshold = max(self._min_beat_flux, median_flux * self._beat_threshold_mult)
        beat_triggered = False
        if self._cooldown > 0:
            self._cooldown -= 1
        elif flux > threshold:
            beat_triggered = True
            self._cooldown = self._beat_cooldown_len
            self._beat_intensity = 1.0

        if not beat_triggered:
            self._beat_intensity *= float(0.84**frame_scale)

        # 12-tone chromagram via cached (12, N_rfft) matrix multiply
        np.matmul(self._chroma_matrix, mags, out=self._raw_chroma)
        peak_c = float(np.max(self._raw_chroma))
        if peak_c > 1e-5:
            self._raw_chroma /= np.float32(peak_c)
        else:
            self._raw_chroma.fill(0.0)
        self._chroma += np.float32(attack) * (self._raw_chroma - self._chroma)
        np.clip(self._chroma, 0.0, 1.0, out=self._chroma)

        return AudioMetrics(
            bass=self._bass,
            mid=self._mid,
            treble=self._treble,
            spectral_flux=flux,
            beat_triggered=beat_triggered,
            beat_intensity=self._beat_intensity,
            chroma=self._chroma.copy(),
        )
