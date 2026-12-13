"""Lock-free Single-Producer Single-Consumer (SPSC) stereo NumPy ring buffer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class SPSCRingBuffer:
    """Pre-allocated stereo ring buffer safe for one producer and one consumer thread.

    Stores ``(capacity, channels)`` ``float32`` PCM frames without locks on hot paths.
    """

    def __init__(self, capacity: int = 16_384, channels: int = 2) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        self._capacity = capacity
        self._channels = channels
        self._data: NDArray[np.float32] = np.zeros((capacity, channels), dtype=np.float32)
        self._write_pos: int = 0

    @property
    def capacity(self) -> int:
        """Return the fixed buffer capacity in frames."""
        return self._capacity

    @property
    def channels(self) -> int:
        """Return the number of audio channels."""
        return self._channels

    @property
    def total_written(self) -> int:
        """Return the total number of frames written since creation."""
        return self._write_pos

    def write(self, samples: NDArray[np.float32]) -> None:
        """Append ``(N, channels)`` or 1-D ``(N,)`` float32 frames (producer only)."""
        if samples.ndim == 1:
            if samples.shape[0] == 0:
                return
            if self._channels == 1:
                frames = samples.reshape(-1, 1)
            else:
                frames = np.broadcast_to(samples[:, None], (samples.shape[0], self._channels))
        else:
            frames = samples

        n = int(frames.shape[0])
        if n == 0:
            return
        if frames.shape[1] != self._channels:
            raise ValueError(
                f"Expected {self._channels} channels, got {frames.shape[1]}"
            )

        if n >= self._capacity:
            tail = frames[-self._capacity :]
            pos = (self._write_pos + n - self._capacity) % self._capacity
            first = min(self._capacity, self._capacity - pos)
            self._data[pos : pos + first] = tail[:first]
            remaining = self._capacity - first
            if remaining > 0:
                self._data[:remaining] = tail[first:]
            self._write_pos += n
            return

        pos = self._write_pos % self._capacity
        first = min(n, self._capacity - pos)
        self._data[pos : pos + first] = frames[:first]
        remaining = n - first
        if remaining > 0:
            self._data[:remaining] = frames[first:]
        self._write_pos += n

    def read_latest(
        self,
        num_samples: int,
        out: NDArray[np.float32] | None = None,
    ) -> NDArray[np.float32]:
        """Copy the latest ``num_samples`` frames into ``out`` without blocking.

        Returns an array of shape ``(num_samples, channels)``. If fewer than
        ``num_samples`` have been written, leading frames are zero-padded.
        """
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if num_samples > self._capacity:
            raise ValueError(
                f"num_samples ({num_samples}) exceeds buffer capacity ({self._capacity})"
            )

        if out is None:
            out = np.zeros((num_samples, self._channels), dtype=np.float32)
        elif out.shape != (num_samples, self._channels):
            raise ValueError(
                f"out shape {out.shape} must match ({num_samples}, {self._channels})"
            )

        write_pos = self._write_pos
        available = min(write_pos, self._capacity)

        if available < num_samples:
            pad = num_samples - available
            out[:pad] = 0.0
            if available == 0:
                return out
            target = out[pad:]
            count = available
        else:
            target = out
            count = num_samples

        start = (write_pos - count) % self._capacity
        first = min(count, self._capacity - start)
        target[:first] = self._data[start : start + first]
        remaining = count - first
        if remaining > 0:
            target[first:] = self._data[:remaining]
        return out
