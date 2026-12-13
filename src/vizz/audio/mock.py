"""Deterministic synthetic stereo audio source for tests and --demo mode."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from numpy.typing import NDArray

SignalKind = Literal["sine", "multi", "sweep", "noise", "stereo_phase"]


class MockAudioSource:
    """Generates deterministic stereo float32 PCM signals without audio hardware."""

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        channels: int = 2,
        signal: SignalKind = "multi",
        frequency_hz: float = 440.0,
        right_frequency_hz: float | None = None,
        phase_offset_rad: float = np.pi * 0.5,
        amplitude: float = 0.7,
        realtime: bool = False,
        seed: int = 42,
        **_kwargs: object,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._signal: SignalKind = signal
        self._frequency_hz = frequency_hz
        self._right_frequency_hz = right_frequency_hz
        self._phase_offset_rad = phase_offset_rad
        self._amplitude = amplitude
        self._realtime = realtime
        self._rng = np.random.default_rng(seed)
        self._sample_index = 0
        self._started = False

    @property
    def name(self) -> str:
        return f"mock:{self._signal}"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    def start(self) -> None:
        self._started = True

    def read(self, num_samples: int) -> NDArray[np.float32]:
        if not self._started:
            self.start()

        t = (
            np.arange(self._sample_index, self._sample_index + num_samples, dtype=np.float64)
            / self._sample_rate
        )
        self._sample_index += num_samples

        if self._signal == "sine":
            left = np.sin(2.0 * np.pi * self._frequency_hz * t)
            right = left
        elif self._signal == "stereo_phase":
            r_freq = self._right_frequency_hz or self._frequency_hz
            left = np.sin(2.0 * np.pi * self._frequency_hz * t)
            right = np.sin(2.0 * np.pi * r_freq * t + self._phase_offset_rad)
        elif self._signal == "sweep":
            phase = 2.0 * np.pi * (60.0 + 1970.0 * (1.0 - np.cos(2.0 * np.pi * 0.25 * t))) * t
            left = np.sin(phase)
            right = np.sin(phase + 0.35)
        elif self._signal == "noise":
            left = self._rng.uniform(-1.0, 1.0, size=num_samples)
            right = self._rng.uniform(-1.0, 1.0, size=num_samples)
        else:
            # Rich musical stereo multi-tone with subtle L/R stereo spread for demo mode
            env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 1.5 * t)
            left = env * (
                0.45 * np.sin(2.0 * np.pi * 80.0 * t)
                + 0.32 * np.sin(2.0 * np.pi * 440.0 * t)
                + 0.18 * np.sin(2.0 * np.pi * 1760.0 * t)
                + 0.12 * np.sin(2.0 * np.pi * 5200.0 * t)
            )
            right = env * (
                0.45 * np.sin(2.0 * np.pi * 80.0 * t + 0.25)
                + 0.28 * np.sin(2.0 * np.pi * 554.37 * t + 0.7)
                + 0.22 * np.sin(2.0 * np.pi * 1318.5 * t + 0.4)
                + 0.14 * np.sin(2.0 * np.pi * 6400.0 * t)
            )

        if self._channels == 1:
            out = (0.5 * (left + right) * self._amplitude).astype(np.float32).reshape(-1, 1)
        else:
            out = np.empty((num_samples, self._channels), dtype=np.float32)
            out[:, 0] = (left * self._amplitude).astype(np.float32)
            out[:, 1] = (right * self._amplitude).astype(np.float32)
            for c in range(2, self._channels):
                out[:, c] = out[:, 0]

        if self._realtime:
            time.sleep(num_samples / self._sample_rate)
        return out

    def stop(self) -> None:
        self._started = False
