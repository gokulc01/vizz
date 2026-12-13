"""Layer 1: Audio capture backends (Producer)."""

from __future__ import annotations

from visualizer.audio.base import AudioBackendError, AudioSource
from visualizer.audio.mock import MockAudioSource
from visualizer.audio.pipewire import (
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
