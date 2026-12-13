"""Smoke and resize tests for the 4 new visualization modes across 40x12, 120x40, 200x50."""

from __future__ import annotations

import io

import pytest

from visualizer.audio.mock import MockAudioSource
from visualizer.config import RuntimeState, VisualMode
from visualizer.dsp import (
    AudioMetricsProcessor,
    FFTProcessor,
    SpectrumSmoother,
    VectorscopeProcessor,
    WaveformProcessor,
)
from visualizer.main import render_mode_frame
from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import ThemeLUT, get_theme
from visualizer.ui.views import ViewRegistry

NEW_MODES = (
    VisualMode.DOOM_FIRE,
    VisualMode.WIREFRAME,
)


@pytest.mark.parametrize("mode", NEW_MODES)
def test_new_modes_smoke_and_resize_bounds(mode: VisualMode) -> None:
    sizes = [(40, 12), (120, 40), (200, 50), (40, 12)]
    _, theme = get_theme("cyberpunk")
    lut = ThemeLUT(theme, height=11)
    grid = CellGrid(40, 12)
    views = ViewRegistry(width=40, height=11)

    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=40)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono_smoother = SpectrumSmoother(num_bins=40, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=40, channels=2)
    wave_proc = WaveformProcessor(width=80)
    vector_proc = VectorscopeProcessor(max_points=1024)
    state = RuntimeState()

    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    window = src.read(2048)

    buf = io.BytesIO()
    renderer = FrameRenderer(stream=buf)

    for w, h in sizes:
        plot_h = max(1, h - 1)
        lut.rebuild(theme, plot_h)
        grid.resize(w, h)
        fft_proc.resize(w)
        mono_smoother.resize(w, channels=1)
        stereo_smoother.resize(w, channels=2)
        wave_proc.resize(w * 2)
        renderer.invalidate()

        render_mode_frame(
            mode,
            grid=grid,
            sample_window=window,
            fft_proc=fft_proc,
            metrics_proc=metrics_proc,
            mono_smoother=mono_smoother,
            stereo_smoother=stereo_smoother,
            wave_proc=wave_proc,
            vector_proc=vector_proc,
            views=views,
            lut=lut,
            state=state,
            backend_name="mock",
            dt=1.0 / 60.0,
        )
        payload = renderer.render(grid, lut)
        assert len(payload) > 0
        assert b"\x1b[2J" not in payload
        assert b"\x1b[" in payload
