"""Deterministic unit tests for AutoScaler (AGC) and opted-in signal views."""

from __future__ import annotations

import io

import numpy as np

from vizz.audio.mock import MockAudioSource
from vizz.config import RuntimeState, VisualMode
from vizz.dsp import (
    AudioMetricsProcessor,
    AutoScaler,
    FFTProcessor,
    SpectrumSmoother,
    VectorscopeProcessor,
    WaveformProcessor,
)
from vizz.main import _apply_actions, render_mode_frame
from vizz.ui.input import KEY_MAP, Action
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import ThemeLUT, get_theme
from vizz.ui.views import ViewRegistry


def test_autoscaler_quiet_to_loud_adaptation_and_bounds() -> None:
    """Quiet 0.05 signal is lifted above raw; 1.0 burst triggers fast attack within bounds."""
    scaler = AutoScaler(min_floor=0.10, percentile=95.0, bipolar=False)
    quiet = np.full(64, 0.05, dtype=np.float32)
    out = np.zeros(64, dtype=np.float32)

    scaler.scale_into(quiet, out, dt=1.0 / 60.0, gain=1.0)
    assert np.all(np.isfinite(out))
    assert float(np.max(out)) > 0.25
    assert np.all((out >= 0.0) & (out <= 1.0))

    loud = np.ones(64, dtype=np.float32)
    prev_ref = scaler.peak_ref
    for _ in range(15):
        scaler.scale_into(loud, out, dt=1.0 / 60.0, gain=1.0)
        assert np.all(np.isfinite(out))
        assert np.all((out >= 0.0) & (out <= 1.0))

    assert scaler.peak_ref > prev_ref
    assert scaler.peak_ref > 0.85


def test_autoscaler_bipolar_silence_floor_guard() -> None:
    """Near-zero noise (1e-5) is not amplified to full scale due to min_floor."""
    scaler = AutoScaler(min_floor=0.10, percentile=100.0, bipolar=True)
    noise = np.linspace(-1e-5, 1e-5, 128, dtype=np.float32)
    out = np.zeros(128, dtype=np.float32)

    for _ in range(30):
        scaler.scale_into(noise, out, dt=1.0 / 60.0, gain=1.0)
        assert np.all(np.isfinite(out))
        assert np.all((out >= -1.0) & (out <= 1.0))

    assert scaler.peak_ref >= 0.10
    assert float(np.max(np.abs(out))) < 0.01


def test_agc_toggle_reset_and_view_smoke_120x40() -> None:
    """Verify 'g' toggles AGC, mode switch resets scalers, and views render at 120x40."""
    assert KEY_MAP["g"] is Action.TOGGLE_AGC
    assert KEY_MAP["G"] is Action.TOGGLE_AGC

    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=39)
    grid = CellGrid(120, 40)
    renderer = FrameRenderer(stream=io.BytesIO())
    views = ViewRegistry(width=120, height=39)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=120)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono = SpectrumSmoother(num_bins=120, channels=1)
    stereo = SpectrumSmoother(num_bins=120, channels=2)
    wave = WaveformProcessor(width=240)
    vec = VectorscopeProcessor(max_points=1024)
    fft_scaler = AutoScaler(min_floor=0.10, percentile=95.0, bipolar=False)
    wave_scaler = AutoScaler(min_floor=0.10, percentile=100.0, bipolar=True)

    # Quiet synthetic signal (0.05 amplitude).
    window = MockAudioSource(sample_rate=48_000, channels=2, signal="multi").read(2048) * 0.05
    state = RuntimeState(auto_scale=True)

    for agc_enabled in (True, False):
        if state.auto_scale != agc_enabled:
            _apply_actions(
                [Action.TOGGLE_AGC],
                state,
                lut,
                39,
                renderer,
                fft_scaler=fft_scaler,
                wave_scaler=wave_scaler,
            )
        assert state.auto_scale is agc_enabled

        for mode in (VisualMode.SPECTRUM, VisualMode.WAVEFORM, VisualMode.RADIAL):
            renderer.invalidate()
            render_mode_frame(
                mode,
                grid=grid,
                sample_window=window,
                fft_proc=fft_proc,
                metrics_proc=metrics_proc,
                mono_smoother=mono,
                stereo_smoother=stereo,
                wave_proc=wave,
                vector_proc=vec,
                views=views,
                lut=lut,
                state=state,
                backend_name="mock",
                dt=1.0 / 60.0,
                fft_scaler=fft_scaler,
                wave_scaler=wave_scaler,
            )
            payload = renderer.render(grid, lut)
            assert len(payload) > 0

    # Simulate elevated peak_ref and verify mode switch resets scalers cleanly.
    fft_scaler._peak_ref = 0.9
    wave_scaler._peak_ref = 0.9
    _apply_actions(
        [Action.CYCLE_MODE_NEXT],
        state,
        lut,
        39,
        renderer,
        fft_scaler=fft_scaler,
        wave_scaler=wave_scaler,
    )
    assert fft_scaler.peak_ref == 0.10
    assert wave_scaler.peak_ref == 0.10
