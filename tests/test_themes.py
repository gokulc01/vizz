"""Deterministic unit tests for curated Truecolor themes, 256-entry LUTs, and cycling."""

from __future__ import annotations

import io

import numpy as np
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
from visualizer.main import parse_args, render_mode_frame
from visualizer.ui.renderer import CellGrid, FrameRenderer
from visualizer.ui.themes import THEMES, ThemeLUT, build_theme_lut_256, get_theme
from visualizer.ui.views import ViewRegistry


def test_all_themes_have_unique_names_and_valid_256_luts() -> None:
    names = [t.name for t in THEMES]
    assert len(names) == len(set(names))
    assert len(THEMES) == 15

    for theme in THEMES:
        lut_256 = build_theme_lut_256(theme)
        assert lut_256.shape == (256, 3)
        assert lut_256.dtype == np.uint8
        assert float(np.std(lut_256)) > 10.0

        for rgb in (*theme.stops, theme.peak_rgb, theme.header_rgb):
            assert len(rgb) == 3
            assert all(0 <= c <= 255 for c in rgb)

        tlut = ThemeLUT(theme, height=39)
        assert tlut.lut_256 is lut_256


def test_theme_cycling_lookup_and_cli_validation() -> None:
    total = len(THEMES)
    for idx, theme in enumerate(THEMES):
        resolved_idx, resolved_theme = get_theme(theme.name.upper())
        assert resolved_idx == idx
        assert resolved_theme == theme

        next_idx, _ = get_theme(idx + 1)
        prev_idx, _ = get_theme(idx - 1)
        assert next_idx == (idx + 1) % total
        assert prev_idx == (idx - 1) % total

    # Unknown name falls back cleanly to index 0
    fb_idx, fb_theme = get_theme("nonexistent_theme")
    assert fb_idx == 0
    assert fb_theme == THEMES[0]

    # CLI validation accepts case-insensitive names and rejects unknown ones
    args = parse_args(["--theme", "TOKYO_NIGHT"])
    assert args.theme == "tokyo_night"
    with pytest.raises(SystemExit):
        parse_args(["--theme", "unknown_palette"])


def test_all_themes_render_across_braille_and_halfblock_modes_120x40() -> None:
    w, h = 120, 40
    grid = CellGrid(w, h)
    views = ViewRegistry(width=w, height=h - 1)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=w)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono_smoother = SpectrumSmoother(num_bins=w, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=w, channels=2)
    wave_proc = WaveformProcessor(width=w * 2)
    vector_proc = VectorscopeProcessor(max_points=1024)

    src = MockAudioSource(sample_rate=48_000, channels=2, signal="multi")
    window = src.read(2048)
    renderer = FrameRenderer(stream=io.BytesIO())
    lut = ThemeLUT(THEMES[0], height=h - 1)

    for idx, theme in enumerate(THEMES):
        lut.rebuild(theme, h - 1)
        state = RuntimeState(theme_index=idx)
        for mode in (VisualMode.RADIAL, VisualMode.DOOM_FIRE):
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
            assert b"\x1b[38;2;" in payload
