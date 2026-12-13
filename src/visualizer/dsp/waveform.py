"""Zero-crossing trigger stabilization and stereo vectorscope processing."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class WaveformProcessor:
    """Stabilizes periodic waveforms on a rising-edge zero crossing."""

    def __init__(self, width: int = 80) -> None:
        self._width = max(1, width)
        self._out: NDArray[np.float32] = np.zeros(self._width, dtype=np.float32)
        self._mono_buf: NDArray[np.float32] = np.zeros(0, dtype=np.float32)

    def resize(self, width: int) -> None:
        """Resize pre-allocated output array."""
        width = max(1, width)
        if width != self._width:
            self._width = width
            self._out = np.zeros(width, dtype=np.float32)

    def process(self, samples: NDArray[np.float32], gain: float = 1.0) -> NDArray[np.float32]:
        """Find rising zero-crossing and downsample to ``width`` samples in [-1.0, 1.0]."""
        n = int(samples.shape[0])
        if n == 0:
            self._out.fill(0.0)
            return self._out

        if samples.ndim == 2:
            if samples.shape[1] == 1:
                mono = samples[:, 0]
            else:
                if self._mono_buf.shape[0] != n:
                    self._mono_buf = np.zeros(n, dtype=np.float32)
                np.add(samples[:, 0], samples[:, 1], out=self._mono_buf)
                np.multiply(self._mono_buf, 0.5, out=self._mono_buf)
                mono = self._mono_buf
        else:
            mono = samples

        search_end = max(2, n // 2)
        head = mono[:search_end]
        crossings = np.flatnonzero((head[:-1] <= 0.0) & (head[1:] > 0.0))
        start = int(crossings[0]) + 1 if crossings.size > 0 else 0

        window_len = min(n - start, max(self._width, n // 2))
        segment = mono[start : start + window_len]

        if segment.shape[0] == self._width:
            np.copyto(self._out, segment)
        else:
            indices = np.linspace(0, segment.shape[0] - 1, self._width, dtype=np.intp)
            self._out[:] = segment[indices]

        if gain != 1.0:
            np.multiply(self._out, gain, out=self._out)
        np.clip(self._out, -1.0, 1.0, out=self._out)
        return self._out


class VectorscopeProcessor:
    """Prepares clamped stereo (L, R) sample pairs in [-1.0, 1.0] for Lissajous plotting."""

    def __init__(self, max_points: int = 1024) -> None:
        self._max_points = max(16, max_points)
        self._out: NDArray[np.float32] = np.zeros((self._max_points, 2), dtype=np.float32)

    def process(self, samples: NDArray[np.float32], gain: float = 1.0) -> NDArray[np.float32]:
        """Return ``(K, 2)`` stereo (L, R) points scaled by ``gain`` and clamped to [-1, 1]."""
        n = int(samples.shape[0])
        if n == 0:
            self._out.fill(0.0)
            return self._out

        if n > self._max_points:
            tail = samples[-self._max_points :]
        else:
            tail = samples

        k = int(tail.shape[0])
        target = self._out[:k]
        if tail.ndim == 1 or tail.shape[1] == 1:
            mono = tail if tail.ndim == 1 else tail[:, 0]
            np.copyto(target[:, 0], mono)
            np.copyto(target[:, 1], mono)
        else:
            np.copyto(target, tail[:, :2])

        if gain != 1.0:
            np.multiply(target, gain, out=target)
        np.clip(target, -1.0, 1.0, out=target)
        return target
