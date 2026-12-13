"""Deterministic tests for mono/stereo DSP modules using synthetic NumPy signals."""

from __future__ import annotations

import numpy as np

from visualizer.audio.mock import MockAudioSource
from visualizer.dsp import FFTProcessor, SpectrumSmoother, VectorscopeProcessor, WaveformProcessor


def test_fft_440hz_sine_peaks_at_440hz_bin() -> None:
    sample_rate = 48_000
    fft_size = 4096
    num_bins = 64
    src = MockAudioSource(
        sample_rate=sample_rate,
        channels=2,
        signal="sine",
        frequency_hz=440.0,
        amplitude=0.9,
    )
    samples = src.read(fft_size)

    fft = FFTProcessor(sample_rate=sample_rate, fft_size=fft_size, num_bins=num_bins)
    bins = fft.process(samples)
    peak_idx = int(np.argmax(bins))
    centers = fft.bin_center_frequencies()

    assert bins[peak_idx] > 0.7
    assert abs(centers[peak_idx] - 440.0) / 440.0 < 0.15


def test_fft_stereo_lr_separation() -> None:
    sample_rate = 48_000
    fft_size = 4096
    num_bins = 64
    # Left = 220 Hz, Right = 3520 Hz
    src = MockAudioSource(
        sample_rate=sample_rate,
        channels=2,
        signal="stereo_phase",
        frequency_hz=220.0,
        right_frequency_hz=3520.0,
        amplitude=0.9,
    )
    samples = src.read(fft_size)

    fft = FFTProcessor(sample_rate=sample_rate, fft_size=fft_size, num_bins=num_bins)
    stereo_bins = fft.process_stereo(samples)
    assert stereo_bins.shape == (num_bins, 2)

    centers = fft.bin_center_frequencies()
    left_peak = int(np.argmax(stereo_bins[:, 0]))
    right_peak = int(np.argmax(stereo_bins[:, 1]))

    assert abs(centers[left_peak] - 220.0) / 220.0 < 0.15
    assert abs(centers[right_peak] - 3520.0) / 3520.0 < 0.15
    assert left_peak < right_peak


def test_spectrum_smoother_converges_monotonically_and_decays_peaks() -> None:
    smoother = SpectrumSmoother(num_bins=8, channels=2, peak_decay=0.8)
    target = np.full((8, 2), 0.8, dtype=np.float32)

    prev = 0.0
    for _ in range(10):
        smoothed, peaks = smoother.update(target, dt=1.0 / 60.0, smoothing=0.65)
        assert float(smoothed[0, 0]) >= prev
        assert float(smoothed[0, 0]) <= 0.8 + 1e-5
        assert float(peaks[0, 0]) >= float(smoothed[0, 0]) - 1e-5
        prev = float(smoothed[0, 0])

    zeros = np.zeros((8, 2), dtype=np.float32)
    _, peak_before = smoother.update(zeros, dt=1.0 / 60.0, smoothing=0.65)
    p0 = float(peak_before[0, 1])
    _, peak_after = smoother.update(zeros, dt=1.0 / 60.0, smoothing=0.65)
    assert float(peak_after[0, 1]) < p0


def test_waveform_processor_rising_zero_crossing_stabilization() -> None:
    src = MockAudioSource(sample_rate=48_000, channels=2, signal="sine", frequency_hz=200.0)
    samples = src.read(2048)

    shifted = np.roll(samples, 37, axis=0)
    proc = WaveformProcessor(width=60)
    out = proc.process(shifted, gain=1.0)

    assert out.shape == (60,)
    assert out[0] > 0.0
    assert abs(float(out[0])) < 0.15
    assert np.all((out >= -1.0) & (out <= 1.0))


def test_vectorscope_processor_clamps_stereo_pairs() -> None:
    src = MockAudioSource(sample_rate=48_000, channels=2, signal="stereo_phase", amplitude=0.9)
    samples = src.read(512)
    proc = VectorscopeProcessor(max_points=256)
    pts = proc.process(samples, gain=2.0)
    assert pts.shape == (256, 2)
    assert np.all((pts >= -1.0) & (pts <= 1.0))
