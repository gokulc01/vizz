"""Deterministic unit tests for AudioMetricsProcessor (bands, beats, chromagram)."""

from __future__ import annotations

import numpy as np

from vizz.dsp import AudioMetricsProcessor


def _sine_stereo(
    freq_hz: float, *, sample_rate: int = 48_000, n: int = 4096, amp: float = 0.8
) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sample_rate
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return np.column_stack([wave, wave])


def test_band_isolation_bass_mid_treble() -> None:
    sr = 48_000
    n = 4096

    # 60 Hz -> bass
    proc_bass = AudioMetricsProcessor(sample_rate=sr, fft_size=n)
    m_bass = proc_bass.process(_sine_stereo(60.0, sample_rate=sr, n=n))
    assert m_bass.bass > 0.3
    assert m_bass.bass > m_bass.mid * 5.0
    assert m_bass.bass > m_bass.treble * 5.0

    # 800 Hz -> mid
    proc_mid = AudioMetricsProcessor(sample_rate=sr, fft_size=n)
    m_mid = proc_mid.process(_sine_stereo(800.0, sample_rate=sr, n=n))
    assert m_mid.mid > 0.3
    assert m_mid.mid > m_mid.bass * 5.0
    assert m_mid.mid > m_mid.treble * 5.0

    # 8000 Hz -> treble
    proc_treble = AudioMetricsProcessor(sample_rate=sr, fft_size=n)
    m_treble = proc_treble.process(_sine_stereo(8000.0, sample_rate=sr, n=n))
    assert m_treble.treble > 0.3
    assert m_treble.treble > m_treble.bass * 5.0
    assert m_treble.treble > m_treble.mid * 5.0


def test_beat_trigger_fires_once_on_transient_and_respects_cooldown() -> None:
    sr = 48_000
    n = 2048
    proc = AudioMetricsProcessor(
        sample_rate=sr,
        fft_size=n,
        beat_cooldown_frames=6,
        min_beat_flux=0.5,
    )

    silence = np.zeros((n, 2), dtype=np.float32)
    for _ in range(10):
        m = proc.process(silence)
        assert not m.beat_triggered

    # Broadband transient (deterministic impulse/noise burst)
    rng = np.random.default_rng(7)
    transient = rng.uniform(-0.9, 0.9, size=(n, 2)).astype(np.float32)
    m_hit = proc.process(transient)
    assert m_hit.beat_triggered
    assert m_hit.beat_intensity == 1.0

    # Subsequent frames during cooldown must not re-trigger
    for _ in range(5):
        m_cool = proc.process(transient)
        assert not m_cool.beat_triggered
        assert m_cool.beat_intensity < 1.0


def test_chromagram_440hz_is_A_and_261_63hz_is_C() -> None:
    sr = 48_000
    n = 4096

    proc_a = AudioMetricsProcessor(sample_rate=sr, fft_size=n)
    m_a = proc_a.process(_sine_stereo(440.0, sample_rate=sr, n=n))
    assert m_a.chroma.shape == (12,)
    assert int(np.argmax(m_a.chroma)) == 9  # A

    proc_c = AudioMetricsProcessor(sample_rate=sr, fft_size=n)
    m_c = proc_c.process(_sine_stereo(261.63, sample_rate=sr, n=n))
    assert int(np.argmax(m_c.chroma)) == 0  # C
