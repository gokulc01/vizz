"""AudioSource protocol and error types."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


class AudioBackendError(RuntimeError):
    """Raised when no audio backend is available or the capture stream fails."""


@runtime_checkable
class AudioSource(Protocol):
    """Protocol implemented by all Linux audio capture backends."""

    @property
    def name(self) -> str:
        """Human-readable backend name."""
        ...

    @property
    def sample_rate(self) -> int:
        """Sample rate in Hz."""
        ...

    @property
    def channels(self) -> int:
        """Number of interleaved channels (2 for stereo)."""
        ...

    def start(self) -> None:
        """Open the audio stream or initialize the generator."""
        ...

    def read(self, num_samples: int) -> NDArray[np.float32]:
        """Read up to ``num_samples`` float32 frames with shape ``(N, channels)`` in [-1.0, 1.0]."""
        ...

    def stop(self) -> None:
        """Close the stream and release resources."""
        ...
