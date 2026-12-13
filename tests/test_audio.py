"""Tests for stereo mock audio source and modular Linux backend detection."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from vizz.audio import (
    AudioBackendError,
    MockAudioSource,
    PipeWireSource,
    PulseAudioSource,
    detect_audio_backend,
)


def test_mock_audio_source_is_deterministic_stereo() -> None:
    a = MockAudioSource(signal="stereo_phase", frequency_hz=440.0, channels=2, amplitude=0.5)
    b = MockAudioSource(signal="stereo_phase", frequency_hz=440.0, channels=2, amplitude=0.5)
    sa = a.read(512)
    sb = b.read(512)
    assert sa.dtype == np.float32
    assert sa.shape == (512, 2)
    np.testing.assert_array_equal(sa, sb)


def test_backend_detection_prefers_pipewire_then_pulseaudio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        shutil, "which", lambda name: f"/usr/bin/{name}" if name == "pw-record" else None
    )
    src_pw = detect_audio_backend("auto")
    assert isinstance(src_pw, PipeWireSource)
    assert src_pw.channels == 2

    monkeypatch.setattr(
        shutil, "which", lambda name: f"/usr/bin/{name}" if name == "parec" else None
    )
    src_pa = detect_audio_backend("auto")
    assert isinstance(src_pa, PulseAudioSource)
    assert src_pa.channels == 2


def test_backend_detection_errors_cleanly_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(AudioBackendError):
        detect_audio_backend("auto")
    with pytest.raises(AudioBackendError):
        detect_audio_backend("pipewire")
