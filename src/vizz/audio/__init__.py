"""Layer 1: Audio capture backends (Producer)."""

from __future__ import annotations

from vizz.audio.base import AudioBackendError, AudioSource
from vizz.audio.mock import MockAudioSource
from vizz.audio.pipewire import (
    PipeWireSource,
    PulseAudioSource,
    detect_audio_backend,
)

__all__ = [
    "AudioBackendError",
    "AudioSource",
    "MockAudioSource",
    "PipeWireSource",
    "PulseAudioSource",
    "detect_audio_backend",
]
