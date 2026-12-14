"""Deterministic unit tests for curated Truecolor themes, 256-entry LUTs, and cycling."""

from __future__ import annotations

import io

import numpy as np
import pytest

from vizz.audio.mock import MockAudioSource
from vizz.config import RuntimeState, VisualMode
from vizz.dsp import (
    AudioMetricsProcessor,
    FFTProcessor,
    SpectrumSmoother,
    VectorscopeProcessor,
    WaveformProcessor,
)
from vizz.main import parse_args, render_mode_frame
from vizz.ui.renderer import CellGrid, FrameRenderer
from vizz.ui.themes import THEMES, ThemeLUT, build_theme_lut_256, get_theme
from vizz.ui.views import ViewRegistry


def test_all_themes_have_unique_names_and_valid_256_luts() -> None:
    names = [t.name for t in THEMES]
    assert len(names) == len(set(names))
    assert len(THEMES) == 16

    for theme in THEMES:
        lut_256 = build_theme_lut_256(theme)
        assert lut_256.shape == (256, 3)
        assert lut_256.dtype == np.uint8
        assert float(np.std(lut_256)) > 10.0

        for rgb in (*theme.stops, theme.peak_rgb, theme.header_rgb):
            assert len(rgb) == 3
            assert all(0 <= c <= 255 for c in rgb)

        tlut = ThemeLUT(theme, height=39)
        if theme.name == "rgb_loop":
            assert tlut.lut_256.shape == (256, 3)
            assert tlut.lut_256.dtype == np.uint8
            assert tuple(int(c) for c in tlut.lut_256[0]) == (0, 0, 0)
        else:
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


def test_rgb_loop_dynamic_hue_rotation_and_static_noop() -> None:
    """Verify rgb_loop rotates smoothly across 360 degrees and static themes are no-ops."""
    _, static_theme = get_theme("cyberpunk")
    static_lut = ThemeLUT(static_theme, height=39)
    static_before = static_lut.lut_256.copy()
    assert static_lut.update(1.0 / 60.0) is False
    assert np.array_equal(static_lut.lut_256, static_before)

    idx, rgb_theme = get_theme("rgb_loop")
    assert rgb_theme.name == "rgb_loop"
    lut = ThemeLUT(rgb_theme, height=39)
    start_lut = lut.lut_256.copy()
    assert tuple(int(c) for c in start_lut[0]) == (0, 0, 0)

    # Quarter-cycle advance produces a distinct rotated palette while keeping index 0 black.
    quarter_sec = 0.25 / lut._rgb_speed
    assert lut.update(quarter_sec) is True
    mid_lut = lut.lut_256.copy()
    assert tuple(int(c) for c in mid_lut[0]) == (0, 0, 0)
    assert not np.array_equal(start_lut[1:], mid_lut[1:])

    # Completing the full 360-degree cycle wraps back to the starting palette.
    assert lut.update(0.75 / lut._rgb_speed) is True
    assert np.allclose(lut.lut_256.astype(np.int32), start_lut.astype(np.int32), atol=4)

    # Switching away to static theme must not mutate static LUTs.
    lut.rebuild(static_theme, 39)
    assert lut.update(0.5) is False
    assert np.array_equal(lut.lut_256, static_before)

    # Smoke-render Braille (radial) and half-block (kaleidoscope) across rgb_loop ticks at 120x40.
    w, h = 120, 40
    lut.rebuild(rgb_theme, h - 1)
    grid = CellGrid(w, h)
    views = ViewRegistry(width=w, height=h - 1)
    fft_proc = FFTProcessor(sample_rate=48_000, fft_size=2048, num_bins=w)
    metrics_proc = AudioMetricsProcessor(sample_rate=48_000, fft_size=2048)
    mono_smoother = SpectrumSmoother(num_bins=w, channels=1)
    stereo_smoother = SpectrumSmoother(num_bins=w, channels=2)
    wave_proc = WaveformProcessor(width=w * 2)
    vector_proc = VectorscopeProcessor(max_points=1024)
    window = MockAudioSource(sample_rate=48_000, channels=2, signal="multi").read(2048)
    renderer = FrameRenderer(stream=io.BytesIO())
    state = RuntimeState(theme_index=idx)

    for mode in (VisualMode.RADIAL, VisualMode.KALEIDOSCOPE):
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
        first = renderer.render(grid, lut)
        assert b"\x1b[38;2;" in first

        # Advance palette without changing grid contents; renderer must emit updated colors.
        assert lut.update(0.25) is True
        second = renderer.render(grid, lut)
        assert b"\x1b[38;2;" in second


def test_rgb_loop_substep_dt_unchanged_palette_version() -> None:
    _, theme = get_theme("rgb_loop")
    lut = ThemeLUT(theme, height=16)
    # Initial update sets _last_rgb_shift
    lut.update(0.05)
    v0 = lut.palette_version
    # Tiny dt (< 1/256th of a cycle at 0.11 cycles/s) keeps quantized shift unchanged
    changed = lut.update(0.0001)
    assert changed is True
    assert lut.palette_version == v0
